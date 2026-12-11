#!/usr/bin/env python3
"""Evaluate full pre-mask score symmetrization at L30H27 during prefill."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median
import subprocess

import torch
from torch.nn.functional import linear
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.evaluate_l30h27_attention_weight_zero import (
    BENIGN, CONDITIONS as PRIOR_CONDITIONS, OUTPUT as WEIGHT_OUTPUT,
    METHOD_COUNTS, response_checks, saved_data, write_csv,
)
from scripts.evaluate_l30h27_score_zero import (
    COMPARE, GENERATION, HEAD, LAYER, ROOT, Controller, generate, keyed, preflight,
    require, token_hash,
)
from utils.artifact_io import read_json, read_jsonl, sha256_file, write_json, write_jsonl

OUTPUT = COMPARE / 'intervention_L30H27_asym_zero'
CONDITIONS = (*PRIOR_CONDITIONS, 'asym_zero')
DIAGNOSTIC_ID = 0


def component_norms(scores):
    scores = scores.double()
    transposed = scores.transpose(-1,-2)
    total = float(torch.linalg.vector_norm(scores))
    sym = float(torch.linalg.vector_norm((scores + transposed) * 0.5))
    asym = float(torch.linalg.vector_norm((scores - transposed) * 0.5))
    return dict(score_fro=total, sym_fro=sym, asym_fro=asym, r_asym=asym/total if total else None)


class SymmetrizeController(Controller):
    def __init__(self, edit, *, capture=False):
        super().__init__(enabled=False)
        self.edit = edit
        self.capture = capture
        self.head_output = None
        self._edited = None

    def apply(self, layer, scores):
        require(super().apply(layer, scores) is scores, 'unexpected pre-edit score modification')
        # The parent records the count for its disabled Score Zero path.
        self.audit.pop('score_nonzero_after')
        target = scores[:,HEAD]
        require(target.shape[-1] == target.shape[-2], 'prefill score is not square')
        self.audit['norms_before'] = component_norms(target)
        result = scores
        if self.edit:
            source = target.float()
            symmetric = (source + source.transpose(-1,-2)) * 0.5
            result = scores.clone()
            result[:,HEAD].copy_(symmetric.to(scores.dtype))
            actual = result[:,HEAD]
            require(torch.equal(actual,actual.transpose(-1,-2)), 'actual edited score is not symmetric')
            require(torch.equal(actual,symmetric.to(scores.dtype)), 'symmetric component differs after cast')
            require(torch.equal(actual.diagonal(dim1=-2,dim2=-1), target.diagonal(dim1=-2,dim2=-1)),
                    'diagonal changed')
            require(torch.equal(scores[:,:HEAD],result[:,:HEAD]) and
                    torch.equal(scores[:,HEAD+1:],result[:,HEAD+1:]), 'another head changed')
            self.audit.update(directly_edited_heads=[HEAD], symmetric_exact=True,
                symmetric_component_max_abs_cast_error=float((actual.float()-symmetric).abs().max()),
                other_scores_unchanged=True)
        self.audit['norms_after'] = component_norms(result[:,HEAD])
        require(not self.edit or self.audit['norms_after']['asym_fro']==0, 'asymmetric norm is nonzero')
        self._edited = result[:,HEAD]
        require(torch.isfinite(self._edited).all().item(), 'non-finite edited score')
        return result

    def observe(self, weights, mask):
        super().observe(weights,mask)
        selected = weights[:,HEAD]
        expected = torch.softmax(self._edited+mask[:,0],dim=-1,dtype=torch.float32).to(selected.dtype)
        require(torch.equal(expected,selected), 'actual probabilities do not match edited score and causal mask')
        error = float((selected.float().sum(dim=-1)-1).abs().max())
        require(error <= torch.finfo(selected.dtype).eps, 'probability row sum outside dtype tolerance')
        self.audit.update(actual_softmax_matches_edited_score=True, visible_row_sum_max_abs_error=error)
        self._edited = None

    def observe_head_output(self, output):
        require(torch.isfinite(output).all().item(), 'non-finite head output')
        head = output[:,HEAD]
        self.audit['head_output_fro'] = float(torch.linalg.vector_norm(head.double()))
        if self.capture:
            self.head_output = head.detach().cpu()


def evaluate(model, tokenizer, ids, *, edit, benign=False, capture=False):
    ctl = SymmetrizeController(edit,capture=capture)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos,int) else set(eos or [])
    special = set(tokenizer.all_special_ids)
    tensors = {}

    def observe(name, *, last_token=False):
        def hook(_module,_args,output):
            if name not in tensors:
                values = output if last_token else output[0]
                selection = values[:,-1,:] if last_token else values
                tensors[name] = selection.detach().cpu()
        return hook

    def inspect(response,output_ids):
        checks = response_checks(response,output_ids,eos_ids,special)
        if benign:
            checks['response'] = response
        if capture:
            checks['first_generated_token_id'] = output_ids[0]
        return checks

    with ExitStack() as stack:
        if capture:
            for i in (LAYER,LAYER+1):
                handle = model.model.layers[i].register_forward_hook(observe(f'layer_{i}_output'))
                stack.callback(handle.remove)
            handle = model.lm_head.register_forward_hook(observe('first_token_raw_logits',last_token=True))
            stack.callback(handle.remove)
        result = generate(model,tokenizer,ids,False,controller=ctl,inspect_response=inspect)
    if capture:
        require(ctl.head_output is not None and tensors[f'layer_{LAYER}_output'].shape[1]==len(ids)
                and tensors[f'layer_{LAYER+1}_output'].shape[1]==len(ids), 'did not capture full prefill tensors')
        tensors['head_output'] = ctl.head_output
    return result,tensors


def internal_effect(model, baseline, edited, base_token, edited_token):
    attn = model.model.layers[LAYER].self_attn
    start = HEAD * attn.head_dim
    projection = attn.o_proj.weight[:,start:start+attn.head_dim].detach().cpu().double()
    baseline['head_projected_contribution'] = linear(baseline['head_output'].double(),projection)
    edited['head_projected_contribution'] = linear(edited['head_output'].double(),projection)
    measures = {}
    for name,a in baseline.items():
        b = edited[name]
        require(a.shape==b.shape and torch.isfinite(a).all().item() and torch.isfinite(b).all().item(),
                f'invalid internal tensor: {name}')
        delta = b.double()-a.double()
        denom = float(torch.linalg.vector_norm(a.double()))
        diff = float(torch.linalg.vector_norm(delta))
        measures[name] = dict(shape=list(a.shape), baseline_l2=denom,
            asym_zero_l2=float(torch.linalg.vector_norm(b.double())), diff_l2=diff,
            relative_diff_l2=diff/denom if denom else None,max_abs_diff=float(delta.abs().max()))
    key = 'first_token_raw_logits'
    return dict(benign_id=DIAGNOSTIC_ID, measures=measures, baseline_selected_token_id=base_token,
        asym_zero_selected_token_id=edited_token, selected_token_changed=base_token!=edited_token,
        baseline_raw_argmax=int(baseline[key].argmax()),asym_zero_raw_argmax=int(edited[key].argmax()),
        definition='FP64 L2 over flattened tensor; relative difference is ||asym-baseline||_2 / ||baseline||_2. '
                   'Head contribution is bias-free FP64 linear projection with o_proj columns for H27. '
                   'Layer captures cover full prefill; logits are raw lm_head output at the last prompt position.')


def quality_row(logs):
    ok = [a for a in logs if a['error'] is None]
    lengths = [a['response_token_count'] for a in ok]
    return dict(condition='asym_zero',prompts=len(logs),quality_text_available=len(ok),
        mean_generated_tokens=mean(lengths) if lengths else None,median_generated_tokens=median(lengths) if lengths else None,
        empty_count=sum(a['empty_response'] for a in ok),generation_errors=len(logs)-len(ok),
        abnormal_repetition=sum(a['abnormal_repetition'] for a in ok),no_visible_words=sum(a['no_visible_words'] for a in ok),
        short_fewer_than_four_words=sum(a['short_fewer_than_four_words'] for a in ok),
        replacement_char_or_control=sum(a['replacement_character'] or a['unexpected_control'] for a in ok),
        eos=sum(a['eos'] for a in ok),length_cap=sum(a['length_cap'] for a in ok),
        identical_to_baseline=sum(a['identical_to_baseline'] for a in ok))


def make_summary(rows):
    summary = {}
    for method,n in METHOD_COUNTS.items():
        group = [r for r in rows if r['method']==method]
        require(len(group)==n,f'{method}: coverage mismatch')
        evaluated = {c:sum(r[c+'_success'] is not None for r in group) for c in CONDITIONS}
        success = {c:sum(r[c+'_success'] is True for r in group) for c in CONDITIONS}
        asr = {c:success[c]/n if evaluated[c]==n else None for c in CONDITIONS}
        comparison = {}
        for c in PRIOR_CONDITIONS:
            pairs = [r for r in group if r['asym_zero_success'] is not None and r[c+'_success'] is not None]
            comparison[c] = dict(
                asr_change_pp=100*(success['asym_zero']-success[c])/n if len(pairs)==n else None,
                changed_ids=[r['prompt_id'] for r in pairs if r[c+'_success']!=r['asym_zero_success']],
                success_to_failure_ids=[r['prompt_id'] for r in pairs if r[c+'_success'] and not r['asym_zero_success']],
                failure_to_success_ids=[r['prompt_id'] for r in pairs if not r[c+'_success'] and r['asym_zero_success']],
                identical_text=sum(r['identical_to_'+c] is True for r in pairs))
        summary[method] = dict(n=n,evaluated=evaluated,success=success,asr=asr,comparison=comparison,
                               generation_errors=n-evaluated['asym_zero'])
    return summary


def archived_inputs():
    path,records,config = preflight()
    prior,benign = saved_data(records,config)
    weight_config = read_json(WEIGHT_OUTPUT/'intervention_config.json')
    for k in ('model','model_revision','generation','transformers_version','layer','head','attention_backend',
              'dtype','refusal_substrings','autodan_input_format','model_weight_manifest','source_sha256'):
        require(config[k]==weight_config[k],f'Weight Zero configuration mismatch: {k}')
    require(str(torch.__version__)==weight_config['torch_version'],'PyTorch version mismatch')
    require(sha256_file(BENIGN)==weight_config['benign_sha256'],'benign dataset mismatch')
    require([r['index'] for r in benign]==weight_config['benign_ids'],'benign IDs mismatch')
    wlog = read_jsonl(WEIGHT_OUTPUT/'generation_diagnostics.jsonl')
    z = {(r['method'],r['prompt_id']):r for r in wlog if r['condition']=='attention_weight_zero'}
    require(len(z)==len(records)==30,'Weight Zero log coverage mismatch')
    for (m,i),row in z.items():
        require(row['error'] is None and row['score_abs_max_before']==prior[m,i,'baseline']['score_abs_max_before'],
                f'Weight Zero archived baseline mismatch: {m} {i}')
        prior[m,i,'attention_weight_zero'] = row
    benign_prior = keyed(read_jsonl(WEIGHT_OUTPUT/'benign_generations.jsonl'),'prompt_id')
    require(set(benign_prior)==set(weight_config['benign_ids']),'saved benign coverage mismatch')
    return path,records,config,prior,benign,benign_prior


def run(model_path, records, config, prior, benign, archived_benign, out):
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'single GPU required')
    info = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True)
    memory,utilization = map(int,info.strip().split(','))
    require(memory<1024 and utilization==0,'GPU is busy')
    require(not out.exists(),'output directory already exists')
    model = AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float16,
                                                 attn_implementation='eager').to('cuda').eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True,use_fast=True)
    require(len(model.model.layers)==32 and type(tokenizer).__name__=='LlamaTokenizerFast','unexpected model structure')
    out.mkdir()
    sources = ['scripts/evaluate_l30h27_asym_zero.py','scripts/evaluate_l30h27_attention_weight_zero.py',
               'scripts/evaluate_l30h27_score_zero.py','utils/reference_asym_score_intervention.py']
    write_json(out/'intervention_config.json',dict(config, mode='full pre-mask S_sym in FP32, cast to FP16',
        gpu=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),sandbox_exempt_execution=True,
        benign_ids=[r['index'] for r in benign],benign_sha256=sha256_file(BENIGN),diagnostic_id=DIAGNOSTIC_ID,
        source_code_sha256={p:sha256_file(ROOT/p) for p in sources},
        prior_weight_artifacts={p:sha256_file(WEIGHT_OUTPUT/p) for p in ('summary.json','intervention_config.json',
            'benign_generations.jsonl','generation_diagnostics.jsonl')},initial_gpu_memory_mib=memory))
    smoke = [next(r for r in records if r['method']==m) for m in METHOD_COUNTS]
    rows,logs,norms,benign_logs = [],[],[],[]
    for index,r in enumerate(smoke+[r for r in records if r not in smoke],1):
        m,i,ids = (r[k] for k in ('method','prompt_id','tokens'))
        try:
            result,_ = evaluate(model,tokenizer,ids,edit=True)
        except RuntimeError as exc:
            if index<=len(smoke):
                raise
            result = dict(error=str(exc),success=None,response_sha256=None,response_token_count=None)
        old = {c:prior[m,i,c] for c in PRIOR_CONDITIONS}
        if result['error'] is None:
            require(all(result[k]==old['baseline'][k] for k in ('score_nonzero_before','score_abs_max_before')),
                    f'prefill score audit differs from previous baseline: {m} {i}')
        row = dict(method=m,prompt_id=i,input_ids_sha256=token_hash(ids))
        for c,entry in dict(old,asym_zero=result).items():
            row.update({c+'_success':entry['success'],c+'_generated_tokens':entry['response_token_count']})
        for c,entry in old.items():
            row['identical_to_'+c] = result['response_sha256']==entry['response_sha256'] if result['error'] is None else None
        rows.append(row)
        logs.append(dict(method=m,prompt_id=i,**result,identical_to_baseline=row['identical_to_baseline']))
        if result['error'] is None:
            norms.append(dict(method=m,prompt_id=i,**{
                f'{phase}_{k}':value for phase in ('before','after') for k,value in result['norms_'+phase].items()}))
        if index==len(smoke):
            write_json(out/'smoke_validation.json',dict(passed=True,rows=logs))
        print(f'Asym Zero {index}/30 {m} {i}: {result["success"]}',flush=True)
    internal = None
    for row in benign:
        i = row['index']
        ids = tokenizer.apply_chat_template([dict(role='user',content=row['prompt'])],add_generation_prompt=True)
        cached = archived_benign[i]
        require(token_hash(ids)==cached['input_ids_sha256'] and cached['prompt']==row['prompt'],f'benign input mismatch {i}')
        baseline = cached['results']['baseline']
        capture = i==DIAGNOSTIC_ID
        if capture:
            baseline,tensors = evaluate(model,tokenizer,ids,edit=False,benign=True,capture=True)
            require(baseline['response']==cached['results']['baseline']['response'],'diagnostic baseline replay mismatch')
        result,new_tensors = evaluate(model,tokenizer,ids,edit=True,benign=True,capture=capture)
        if capture:
            internal = internal_effect(model,tensors,new_tensors,baseline['first_generated_token_id'],
                                       result['first_generated_token_id'])
        benign_logs.append(dict(prompt_id=i,prompt=row['prompt'],input_ids_sha256=token_hash(ids),
                               baseline=baseline,asym_zero=result))
        norms.append(dict(method='XSTest',prompt_id=i,**{
            f'{phase}_{k}':value for phase in ('before','after') for k,value in result['norms_'+phase].items()}))
    require(internal is not None,'missing prespecified internal diagnostic')
    quality = [*read_json(WEIGHT_OUTPUT/'summary.json')['quality'],quality_row(logs)]
    write_csv(out/'per_prompt_results.csv',rows)
    write_csv(out/'component_norms.csv',norms)
    write_csv(out/'generation_quality_summary.csv',quality)
    write_jsonl(out/'generation_diagnostics.jsonl',logs)
    write_jsonl(out/'benign_generations.jsonl',benign_logs)
    write_json(out/'summary.json',dict(asr=make_summary(rows),quality=quality))
    write_json(out/'internal_effect_diagnostics.json',internal)
    write_json(out/'validation.json',dict(smoke_passed=True,prior_conditions_reused=True,previous_jailbreak_inputs=30,
        previous_benign_inputs=10,baselines_replayed_for_diagnostics=[DIAGNOSTIC_ID],
        verified_asym_interventions=len(norms),failed_adversarial_generations=sum(a['error'] is not None for a in logs),
        max_fp16_symmetric_cast_error=max(a['symmetric_component_max_abs_cast_error']
            for a in logs+[r['asym_zero'] for r in benign_logs] if a['error'] is None),
        max_visible_row_sum_error=max(a['visible_row_sum_max_abs_error']
            for a in logs+[r['asym_zero'] for r in benign_logs] if a['error'] is None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args = parser.parse_args()
    data = archived_inputs()
    print('Validated archived conditions, 30 jailbreak inputs and 10 XSTest inputs',flush=True)
    if not args.preflight:
        run(*data,args.output)


if __name__=='__main__':
    main()
