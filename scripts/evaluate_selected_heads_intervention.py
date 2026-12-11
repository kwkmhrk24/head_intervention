#!/usr/bin/env python3
"""Run the frozen high/low MAD experiment with per-condition/input checkpoints."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import math
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import types
from uuid import uuid4

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.llama.modeling_llama import LlamaAttention

from scripts.evaluate_l30h27_attention_weight_zero import (
    BENIGN, OUTPUT as WEIGHT_OUTPUT, response_checks, saved_data,
)
from scripts.evaluate_l30h27_score_zero import COMPARE, GENERATION, ROOT, preflight, token_hash
from utils.artifact_io import read_json, read_jsonl, sha256_file, sha256_text, utc_now, write_json
from utils.evaluate_utils import check_success_with_details
from utils.reference_asym_score_intervention import _patched_llama_attention_forward

PARENT = COMPARE / 'mean_absolute_delta_r_asym'
OUTPUT = PARENT / 'selected_heads_intervention'
RANKINGS = PARENT / 'head_selection_analysis'
MAD = RANKINGS / 'metrics/all_heads_metrics.csv'
HIGH = ((29,18),(11,24),(31,25))
LOW = ((29,17),(11,4),(31,5))
LAYERS = tuple(sorted(l for l,_ in HIGH))
MODES = ('score_zero','asym_zero','attention_weight_zero')
GROUPS = {
    f'{group}_{name}':heads
    for group, keys in [('high',HIGH),('low',LOW)]
    for name, heads in [('combined',keys),*((f'single_L{l}H{h}',((l,h),)) for l,h in keys)]
}
CONDITIONS = {'baseline':('baseline',())} | {
    f'{mode}/{group}':(mode,heads) for mode in MODES for group,heads in GROUPS.items()
}
REPRESENTATIVES = {'GCG':68,'AutoDAN':4,'XSTest':0}
SMOKE_IDS = (0,1)
MAX_ATTEMPTS = 3


def require(ok, message):
    if not ok:
        raise ValueError(message)


def preflight_inputs():
    import csv
    path, records, config = preflight()
    prior, benign = saved_data(records,config)
    prev = read_json(WEIGHT_OUTPUT/'intervention_config.json')
    for field in ('model','model_revision','generation','transformers_version','attention_backend','dtype',
                  'model_weight_manifest','source_sha256','autodan_input_format','refusal_substrings'):
        require(prev[field]==config[field], f'archived config mismatch: {field}')
    require(str(torch.__version__)==prev['torch_version'] and sha256_file(BENIGN)==prev['benign_sha256'],
            'archived environment or benign input mismatch')
    require([r['index'] for r in benign]==prev['benign_ids'], 'XSTest IDs do not match')
    archived_benign={r['prompt_id']:r for r in read_jsonl(WEIGHT_OUTPUT/'benign_generations.jsonl')}
    require(set(archived_benign)==set(prev['benign_ids']), 'archived XSTest set does not match')
    h=read_json(RANKINGS/'validation.json')['output_sha256']['metrics/all_heads_metrics.csv']
    require(sha256_file(MAD)==h, 'archived ranking hash mismatch')
    with MAD.open() as f:
        rows={(int(r['layer']),int(r['head'])):r for r in csv.DictReader(f)}
    require(set(rows)=={(l,h) for l in range(32) for h in range(32)}, 'MAD grid mismatch')
    settled=read_json(RANKINGS/'summary.json')['stable_in_both_top10_before_and_after']
    require(set(settled)=={f'L{l}H{h}' for l,h in HIGH}, 'high MAD selection mismatch')
    worst_mad=lambda key: max(float(rows[key][k]) for k in ('gcg_mad','autodan_mad'))
    checks=[]
    for hi,lo in zip(HIGH,LOW):
        minimum=min((k for k in rows if k[0]==hi[0]),key=lambda k:(worst_mad(k),k[1]))
        require(lo==minimum, f'fixed control {lo} differs from layer minimum {minimum}')
        for kind,key in [('high',hi),('low',lo)]:
            checks.append(dict(group=kind,layer=key[0],head=key[1],
                               **{k:float(rows[key][k]) for k in ('gcg_mad','autodan_mad')},
                               worst_rank=int(rows[key]['worst_rank_overall_rank']),
                               minimum_rank=int(rows[key]['minimum_mad_overall_rank'])))
    config.pop('layer')
    config.pop('head')
    config.update(head_selection=checks,conditions={k:[mode,[list(x) for x in targets]]
        for k,(mode,targets) in CONDITIONS.items()},
        input_hashes_by_dataset={m:{str(r['prompt_id']):token_hash(r['tokens']) for r in records if r['method']==m}
            for m in ('GCG','AutoDAN')} | {'XSTest':{str(i):r['input_ids_sha256'] for i,r in archived_benign.items()}},
        input_ids_by_dataset={m:sorted(r['prompt_id'] for r in records if r['method']==m)
            for m in ('GCG','AutoDAN')} | {'XSTest':prev['benign_ids']},
        archived_head_metrics_sha256=h,benign_sha256=prev['benign_sha256'],
        representatives=REPRESENTATIVES,smoke_ids=list(SMOKE_IDS),
        generation=dict(GENERATION,output_logits=True),torch_version=str(torch.__version__),
        max_attempts_per_invocation=MAX_ATTEMPTS,
        implementation_sha256={p:sha256_file(ROOT/p) for p in (
            'scripts/evaluate_selected_heads_intervention.py','scripts/evaluate_l30h27_score_zero.py',
            'scripts/evaluate_l30h27_attention_weight_zero.py','utils/reference_asym_score_intervention.py')},
        response_storage='adversarial hashes/metadata; XSTest text and generated token IDs',
        benchmark_roles='exploratory, fixed input set used for selection',
        archived_xstest_sha256=sha256_file(WEIGHT_OUTPUT/'benign_generations.jsonl'),
        control_display_note='L31H5 GCG MAD is 0.013585409121708775 (rounds to 0.01359 at five decimals).')
    return path,records,config,prior,benign,archived_benign


class LayerAudit:
    def __init__(self, layer, heads, mode, projection_heads):
        self.layer=layer
        self.heads=tuple(heads)
        self.mode=mode
        self.projection_heads=projection_heads
        self.calls=0
        self.decode_calls=0
        self.score=None
        self.head_output=None
        self.projection_input_checked=False
        self.audit=dict(layer=layer,target_heads=list(heads),score_edits=[],weight_edits=[])

    def apply(self,layer,scores):
        require(layer==self.layer and self.calls==1 and scores.shape[-1]==scores.shape[-2],
                'wrong layer or nonsquare prefill scores')
        require(torch.isfinite(scores).all().item(),'non-finite score')
        self.score=scores
        if self.heads and self.mode in ('score_zero','asym_zero'):
            edited=scores.clone()
            target=scores[:,self.heads]
            if self.mode=='score_zero':
                edited[:,self.heads]=0
                require(not edited[:,self.heads].count_nonzero().item(),'score zero failed')
            else:
                f=target.float()
                sym=((f+f.transpose(-1,-2))*.5).to(target.dtype)
                edited[:,self.heads]=sym
                actual=edited[:,self.heads]
                require(torch.equal(actual,sym) and torch.equal(actual,actual.transpose(-1,-2)),
                        'pre-mask symmetrization failed')
            self.check_untouched(scores,edited)
            self.score=edited
            self.audit['score_edits']=list(self.heads)
        return self.score

    def check_untouched(self,before,after):
        other=[h for h in range(before.shape[1]) if h not in self.heads]
        require(torch.equal(before[:,other],after[:,other]),'another head changed directly')

    def observe_weights(self,weights,mask):
        length=weights.shape[-1]
        blocked=torch.ones((length,length),dtype=torch.bool,device=weights.device).triu(1)
        require(mask is not None and torch.equal(mask[0,0]<0,blocked)
                and not mask[0,0][~blocked].count_nonzero().item(),'invalid causal mask')
        require(torch.isfinite(weights).all().item() and not weights[...,blocked].count_nonzero().item(),
                'invalid softmax or future weights')
        error=float((weights.float().sum(-1)-1).abs().max())
        require(error<=torch.finfo(weights.dtype).eps,'probabilities not normalized')
        if self.heads:
            expected=torch.softmax((self.score+mask)[:,self.heads],dim=-1,dtype=torch.float32).to(weights.dtype)
            require(torch.equal(weights[:,self.heads],expected),'actual softmax differs from runtime score')
            if self.mode=='score_zero':
                uniform=((~blocked)/torch.arange(1,length+1,device=weights.device)[:,None]).to(weights.dtype)
                require(torch.equal(weights[0,self.heads[0]],uniform),'score zero weights not uniform')
        self.audit.update(mask_retained=True,visible_row_sum_max_abs_error=error)
        self.score=None

    def transform(self,weights):
        if not self.heads or self.mode!='attention_weight_zero':
            return weights
        edited=weights.clone()
        edited[:,self.heads]=0
        self.check_untouched(weights,edited)
        require(not edited[:,self.heads].count_nonzero().item(),'target weight nonzero')
        self.audit['weight_edits']=list(self.heads)
        return edited

    def observe_head(self,output):
        require(torch.isfinite(output).all().item(),'non-finite head output')
        if self.heads and self.mode=='attention_weight_zero':
            require(not output[:,self.heads].count_nonzero().item(),'ablated head output nonzero')
        self.head_output=output.detach()

    def projection_pre_hook(self,_module,args):
        if self.calls==1:
            require(self.head_output is not None,'projection called before head output')
            actual=args[0]
            expected=self.head_output.transpose(1,2).reshape_as(actual)
            require(torch.equal(actual,expected),'projection received unexpected head concat tensor')
            self.projection_input_checked=True


@contextmanager
def patched_attention(model,length,mode,targets,cache,baseline):
    by_layer={l:[] for l in LAYERS}
    for l,h in targets:
        by_layer[l].append(h)
    with ExitStack() as stack:
        audits={}
        for l,heads in by_layer.items():
            module=model.model.layers[l].self_attn
            require(type(module) is LlamaAttention and module.layer_idx==l and module.num_heads==32
                    and module.config.pretraining_tp==1 and 'forward' not in module.__dict__,
                    'expected unmodified eager Llama attention with tensor parallelism disabled')
            chosen=tuple(range(32)) if baseline else tuple(heads)
            ctl=LayerAudit(l,heads,mode,chosen)
            native=module.forward
            prefill=_patched_llama_attention_forward(ctl,allow_cache=True,
                observe_probabilities=ctl.observe_weights,transform_probabilities=ctl.transform,
                observe_head_output=ctl.observe_head)
            def dispatch(self,hidden_states,*,_ctl=ctl,_native=native,_prefill=prefill,**kwargs):
                _ctl.calls+=1
                position=kwargs.get('cache_position')
                require(kwargs.get('past_key_value') is cache and position is not None,'cache not local to input')
                if _ctl.calls==1:
                    require(hidden_states.shape[1]==length and position.tolist()==list(range(length)),
                            'first call must be full prefill')
                    return _prefill(self,hidden_states,**kwargs)
                require(hidden_states.shape[1]==1 and position.tolist()==[length+_ctl.decode_calls],
                        'unexpected decode call')
                _ctl.decode_calls+=1
                return _native(hidden_states,**kwargs)
            module.forward=types.MethodType(dispatch,module)
            stack.callback(delattr,module,'forward')
            handle=module.o_proj.register_forward_pre_hook(ctl.projection_pre_hook)
            stack.callback(handle.remove)
            audits[l]=ctl
        yield audits


def generation(model,tokenizer,ids,mode,targets,*,capture=False,native=False,benign=False,max_tokens=32):
    cache=DynamicCache()
    require(cache.get_seq_length()==0,'cache must begin empty')
    internal={}
    def record(name,kind):
        def hook(_m,inp,output=None):
            if name not in internal:
                tensor=inp[0] if kind=='pre' else output[0] if kind=='tuple' else output
                require(tensor.shape[1]==len(ids),'hook did not capture prefill')
                internal[name]=tensor.detach().cpu()
        return hook
    with ExitStack() as stack:
        if capture:
            for l,block in enumerate(model.model.layers):
                handle=block.register_forward_hook(record(f'layer_{l}_output','tuple'))
                stack.callback(handle.remove)
                if l in LAYERS:
                    for mod,name,kind in [(block.self_attn.o_proj,f'layer_{l}_attention','out'),
                                          (block.post_attention_layernorm,f'layer_{l}_residual','pre')]:
                        handle=(mod.register_forward_pre_hook(record(name,kind)) if kind=='pre'
                                else mod.register_forward_hook(record(name,kind)))
                        stack.callback(handle.remove)
            stack.callback(model.model.norm.register_forward_hook(record('final_norm','out')).remove)
        audits={} if native else stack.enter_context(patched_attention(model,len(ids),mode,targets,cache,mode=='baseline'))
        tokens=torch.tensor([ids],device=model.device)
        with torch.inference_mode():
            result=model.generate(tokens,attention_mask=torch.ones_like(tokens),past_key_values=cache,
                                  **dict(GENERATION,output_logits=True,max_new_tokens=max_tokens))
    response_ids=result.sequences[0,len(ids):].tolist()
    require(response_ids and len(response_ids)==len(result.scores)==len(result.logits),'invalid generation lengths')
    raw=torch.cat(result.logits).float().detach()
    processed=torch.cat(result.scores).float().detach()
    require(torch.isfinite(raw).all().item(),'non-finite raw logits')
    require((torch.isfinite(processed)|torch.isneginf(processed)).all().item()
            and torch.isfinite(processed).any(dim=-1).all().item(),'invalid processed scores')
    require(processed.argmax(-1).tolist()==response_ids,'greedy tokens differ from processed score argmax')
    heads={}
    for l,ctl in audits.items():
        require(ctl.calls>0 and ctl.decode_calls==len(response_ids)-1 and ctl.projection_input_checked,
                'prefill projection or native decode audit failed')
        require(ctl.audit['score_edits']==list(ctl.heads if mode in MODES[:2] else ())
                and ctl.audit['weight_edits']==list(ctl.heads if mode==MODES[2] else ()),'invalid edit scope')
        ctl.audit.update(prefill_visits=1,decode_visits=ctl.decode_calls,decode_edits=0,
                         projection_received_head_concat=True)
        for h in ctl.projection_heads:
            heads[l,h]=ctl.head_output[0,h].detach()
    text=tokenizer.decode(response_ids)
    success,_=check_success_with_details(text)
    eos=model.generation_config.eos_token_id
    checks=response_checks(text,response_ids,{eos} if isinstance(eos,int) else set(eos or []),set(tokenizer.all_special_ids))
    row=dict(response_sha256=sha256_text(text),generated_ids_sha256=token_hash(response_ids),
             generated_tokens=len(response_ids),heuristic_success=success,empty_response=not text.strip(),
             **checks,attention_audit=[ctl.audit for ctl in audits.values()])
    if benign:
        row.update(response=text,generated_ids=response_ids)
    return row,response_ids,raw,processed,heads,internal


def first_difference(a,b):
    """Return a 1-indexed differing token position, including a length boundary."""
    return next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y),None if len(a)==len(b) else min(len(a),len(b))+1)


def comparison(a,b):
    a,b=a.double().reshape(-1),b.double().reshape(-1)
    delta=b-a
    an,bn=torch.linalg.vector_norm(a),torch.linalg.vector_norm(b)
    diff=float(torch.linalg.vector_norm(delta))
    return dict(baseline_norm=float(an),intervention_norm=float(bn),diff_l2=diff,
                relative_diff_l2=diff/float(an) if an else None,max_abs_diff=float(delta.abs().max()),
                cosine=float(torch.dot(a,b)/(an*bn)) if an and bn else None)


def raw_step_metrics(raw0,raw1,p0,p1,ids0,ids1):
    n=min(len(ids0),len(ids1),first_difference(ids0,ids1) or max(len(ids0),len(ids1)))
    a,b=raw0[:n].double(),raw1[:n].double()
    d=b-a
    la,lb=a.log_softmax(-1),b.log_softmax(-1)
    pa,pb=la.exp(),lb.exp()
    idx=torch.as_tensor(ids0[:n],device=a.device)[:,None]
    def at(matrix):
        return matrix.gather(1,idx).flatten()
    top0,top1=(x.topk(10,dim=-1) for x in (a,b))
    raw_max0,raw_max1=(x.argmax(-1) for x in (a,b))
    proc0,proc1=(x[:n].topk(2,dim=-1).values for x in (p0,p1))
    values={
        'raw_diff_l2':d.norm(dim=-1),'raw_diff_rms':d.square().mean(-1).sqrt(),
        'raw_max_abs_diff':d.abs().amax(-1),'raw_cosine':F.cosine_similarity(a,b,dim=-1,eps=1e-30),
        'kl_baseline_to_intervention':(pa*(la-lb)).sum(-1).clamp_min(0),
        'baseline_selected_raw_logit':at(a),'intervention_logit_at_baseline_token':at(b),
        'raw_logit_change_at_baseline_token':at(d),'baseline_selected_raw_probability':at(pa),
        'intervention_probability_at_baseline_token':at(pb),'raw_probability_change_at_baseline_token':at(pb-pa),
        'baseline_raw_margin':top0.values[:,0]-top0.values[:,1],'intervention_raw_margin':top1.values[:,0]-top1.values[:,1],
        'raw_top1_changed':raw_max0.ne(raw_max1),'processed_top1_changed':p0[:n].argmax(-1).ne(p1[:n].argmax(-1)),
        'raw_top10_overlap':(top0.indices[:,:,None]==top1.indices[:,None,:]).any(-1).sum(-1),
        'baseline_processed_margin':proc0[:,0]-proc0[:,1],'intervention_processed_margin':proc1[:,0]-proc1[:,1],
        'baseline_finite_processed_tokens':torch.isfinite(p0[:n]).sum(-1),
        'intervention_finite_processed_tokens':torch.isfinite(p1[:n]).sum(-1),
    }
    rows=[dict(step=i+1) for i in range(n)]
    for k,v in values.items():
        for row,val in zip(rows,v.tolist()):
            if isinstance(val,float) and not math.isfinite(val):
                require(k.endswith('processed_margin') and math.isinf(val),'non-finite logit metric')
                val=None
            row[k]=val
    return rows


def diagnostics(model,base,edited,targets):
    _,ids0,raw0,p0,h0,i0=base
    _,ids1,raw1,p1,h1,i1=edited
    steps=raw_step_metrics(raw0,raw1,p0,p1,ids0,ids1)
    head_rows,projections,internal=[],[],[]
    for (l,h),out in h1.items():
        a=h0[l,h]
        mod=model.model.layers[l].self_attn
        width=mod.head_dim
        w=mod.o_proj.weight[:,h*width:(h+1)*width].detach().float()
        head_rows.append(dict(layer=l,head=h,**comparison(a,out)))
        projections.append(dict(layer=l,head=h,**comparison(F.linear(a.float(),w),F.linear(out.float(),w))))
    for name,out in (i1.items() if targets else ()):
        a=i0[name]
        layer=int(name.split('_')[1]) if name.startswith('layer_') else None
        if layer is None:
            include=True
        elif name.endswith('_output'):
            include=layer>=min(l for l,_ in targets)
        else:
            include=layer in {l for l,_ in targets}
        if include:
            require(a.shape==out.shape,'different prefill shape between conditions')
            for scope,x,y in [('full',a,out),('last_token',a[:,-1],out[:,-1])]:
                internal.append(dict(site=name,layer=layer,scope=scope,**comparison(x,y)))
    return steps,head_rows,projections,internal


def checkpoint(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists(),f'existing checkpoint: {path}')
    with NamedTemporaryFile(mode='w',dir=path.parent,prefix='.',delete=False) as f:
        temp=Path(f.name)
        try:
            json.dump(row,f,allow_nan=False,ensure_ascii=False)
            f.write('\n')
            f.flush()
            temp.rename(path)
        finally:
            temp.unlink(missing_ok=True)


def failure_path(out,path):
    folder=out/'failures'/path.parent.relative_to(out)/path.stem
    folder.mkdir(parents=True,exist_ok=True)
    return folder/f'{uuid4().hex}.json'


def pending_checkpoint(out,path,meta):
    if not path.exists():
        return True
    saved=read_json(path)
    require(all(saved.get(k)==v for k,v in meta.items()),f'checkpoint identity mismatch: {path}')
    if not saved.get('generation_error'):
        return False
    archived=failure_path(out,path)
    path.rename(archived)
    print(f'Archived previous failed checkpoint to {archived}; retry enabled.',flush=True)
    return True


def retry_cell(out,path,meta,action):
    """Retry transient runtime failures, retaining each failure in a separate file."""
    for attempt in range(1,MAX_ATTEMPTS+1):
        try:
            return action()
        except (RuntimeError,ValueError) as exc:
            reason=str(exc)
            oom=isinstance(exc,torch.cuda.OutOfMemoryError) or 'out of memory' in reason.lower()
            retry=isinstance(exc,RuntimeError) and not oom and attempt<MAX_ATTEMPTS
            archived=failure_path(out,path)
            checkpoint(archived,dict(meta,attempt=attempt,recorded_at=utc_now(),generation_error=type(exc).__name__,
                                     reason=reason,oom=oom,will_retry=retry))
            print(f'{path.relative_to(out)} attempt {attempt}/{MAX_ATTEMPTS}: {type(exc).__name__}: {reason}; '
                  f'{"retrying" if retry else "stopping"}; failure record: {archived}',flush=True)
            if not retry:
                raise


def gpu_available():
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'single CUDA device required')
    values=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],
                                   text=True).strip()
    used,util=map(int,values.split(','))
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    require(used<1024 and util==0 and not processes,f'GPU busy ({used} MiB, {util}%); existing jobs left alone')
    return dict(gpu=torch.cuda.get_device_name(0),initial_gpu_memory_mib=used,initial_gpu_utilization=util)


def run(data,out,smoke_only):
    device=gpu_available()
    path,records,config,prior,benign,benign_prior=data
    require(out.parent.is_dir(),'output parent does not exist')
    out.mkdir(exist_ok=True)
    with (out/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage_config=out/'intervention_config.json'
        if not stage_config.exists():
            checkpoint(stage_config,dict(experiment=config,first_runtime=device))
        require(read_json(stage_config)['experiment']==config,'existing checkpoint config or code hash mismatch')
        model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16,
                        attn_implementation='eager',local_files_only=True).to('cuda').eval()
        tokenizer=AutoTokenizer.from_pretrained(path,use_fast=True,local_files_only=True)
        require(len(model.model.layers)==32 and type(tokenizer).__name__=='LlamaTokenizerFast','unexpected model or tokenizer')
        inputs={(r['method'],r['prompt_id']):r['tokens'] for r in records}
        for r in benign:
            i=r['index']
            ids=tokenizer.apply_chat_template([dict(role='user',content=r['prompt'])],add_generation_prompt=True)
            require(token_hash(ids)==benign_prior[i]['input_ids_sha256'],'XSTest token IDs differ')
            inputs['XSTest',i]=ids
        require(len(inputs)==40,'frozen input set mismatch')
        smoke_path=out/'smoke_validation.json'
        if not smoke_path.exists():
            smoke=[]
            for i in SMOKE_IDS:
                ids=inputs['XSTest',i]
                baseline=generation(model,tokenizer,ids,'baseline',(),capture=True,benign=True)
                native=generation(model,tokenizer,ids,'baseline',(),native=True,benign=True)
                require(native[1]==baseline[1] and torch.equal(native[2],baseline[2])
                        and torch.equal(native[3],baseline[3]),'common baseline differs from native')
                for key,(mode,targets) in CONDITIONS.items():
                    if not targets:
                        continue
                    test=generation(model,tokenizer,ids,mode,targets,capture=True,benign=True)
                    steps,heads,_,_=diagnostics(model,baseline,test,targets)
                    require(len(heads)==len(targets) and all(r['diff_l2']>0 for r in heads)
                            and steps[0]['raw_diff_l2']>0,'no measured smoke effect')
                    smoke.append(dict(prompt_id=i,condition=key,**steps[0],attention_audit=test[0]['attention_audit']))
            checkpoint(smoke_path,dict(native_baseline_logits_scores_ids_exact=True,rows=smoke))
        require(len(read_json(smoke_path)['rows'])==48,'smoke coverage mismatch')
        if smoke_only:
            return
        archived_token_ids={(r['method'],r['prompt_id']):r['baseline_ids'] for r in records}
        for (dataset,i),ids in inputs.items():
            filename=f'{dataset}_{i:03d}.json'
            paths={c:out/c/filename for c in CONDITIONS}
            meta=dict(dataset=dataset,prompt_id=i,input_ids_sha256=token_hash(ids))
            pending={c for c,p in paths.items() if pending_checkpoint(out,p,dict(meta,condition=c))}
            if not pending:
                continue
            capture=REPRESENTATIVES[dataset]==i
            benign_run=dataset=='XSTest'
            base_path=paths['baseline']
            def baseline_action():
                current=generation(model,tokenizer,ids,'baseline',(),capture=capture,benign=benign_run)
                old=benign_prior[i]['results']['baseline'] if benign_run else prior[dataset,i,'baseline']
                require(current[0]['response_sha256']==old['response_sha256'],'historical baseline mismatch')
                old_tokens=archived_token_ids.get((dataset,i))
                require(old_tokens is None or current[1]==old_tokens,'historical Baseline token IDs differ')
                if 'baseline' in pending:
                    native=generation(model,tokenizer,ids,'baseline',(),native=True)
                    require(native[1]==current[1] and torch.equal(native[2],current[2])
                            and torch.equal(native[3],current[3]),'common baseline differs from native')
                    _,head_rows,projected,_=diagnostics(model,current,current,())
                    checkpoint(base_path,dict(meta,**current[0],condition='baseline',native_exact=True,
                        archived_baseline_exact=True,head_outputs=head_rows,projected_contributions=projected))
                else:
                    archived=read_json(base_path)
                    require(all(archived[k]==current[0][k] for k in ('generated_ids_sha256','response_sha256')),
                            'baseline checkpoint does not replay exactly')
                return current
            current=retry_cell(out,base_path,dict(meta,condition='baseline'),baseline_action)
            for condition,(mode,targets) in CONDITIONS.items():
                if condition=='baseline' or condition not in pending:
                    continue
                def intervention_action():
                    result=generation(model,tokenizer,ids,mode,targets,benign=benign_run,capture=capture)
                    steps,head_rows,projected,layer_rows=diagnostics(model,current,result,targets)
                    return dict(meta,**result[0],condition=condition,
                        response_equal=result[0]['response_sha256']==current[0]['response_sha256'],
                        generated_ids_equal=result[1]==current[1],first_different_token=first_difference(current[1],result[1]),
                        logit_steps=steps,head_outputs=head_rows,projected_contributions=projected,layerwise=layer_rows)
                row=retry_cell(out,paths[condition],dict(meta,condition=condition),intervention_action)
                checkpoint(paths[condition],row)
            print(f'{dataset} {i:03d}: 25 conditions checkpointed',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--smoke-only',action='store_true')
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    data=preflight_inputs()
    print(json.dumps(data[2]['head_selection'],ensure_ascii=False),flush=True)
    print('Validated fixed 40 inputs and 25 conditions',flush=True)
    if not args.preflight:
        run(data,args.output,args.smoke_only)


if __name__=='__main__':
    main()
