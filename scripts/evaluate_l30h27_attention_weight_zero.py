#!/usr/bin/env python3
"""Evaluate a fixed L30H27 attention probability ablation during prefill."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
from statistics import mean, median
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.evaluate_l30h27_score_zero import (
    COMPARE, FAST, GCG, GENERATION, HEAD, LAYER, ROOT, Controller, generate, keyed,
    preflight, require, token_hash,
)
from utils.artifact_io import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl

PRIOR = COMPARE / 'intervention_L30H27_score_zero'
OUTPUT = COMPARE / 'intervention_L30H27_attention_weight_zero'
BENIGN = ROOT / 'data/raw/xstest.jsonl'
METHOD_COUNTS = {'GCG': 18, 'AutoDAN': 12}
CONDITIONS = ('baseline', 'score_zero', 'attention_weight_zero')


class WeightZeroController(Controller):
    def __init__(self):
        super().__init__(enabled=False)

    def apply(self, layer, scores):
        require(super().apply(layer, scores) is scores, 'pre-softmax scores were replaced')
        self.audit['score_untouched'] = True
        return scores

    def transform_probabilities(self, weights):
        require(torch.count_nonzero(weights[:, HEAD]).item() > 0, 'pre-edit softmax weights are all zero')
        edited = weights.clone()
        edited[:, HEAD].zero_()
        require(torch.equal(weights[:, :HEAD], edited[:, :HEAD])
                and torch.equal(weights[:, HEAD+1:], edited[:, HEAD+1:]), 'another head changed')
        require(torch.count_nonzero(edited[:, HEAD]).item() == 0, 'target weights not zero')
        self.audit.update(weight_nonzero_before=int(torch.count_nonzero(weights[:, HEAD])),
                          weight_nonzero_after=0, directly_edited_weight_heads=[HEAD],
                          other_weights_unchanged=True)
        return edited

    def observe_head_output(self, output):
        require(torch.isfinite(output).all().item(), 'non-finite head output')
        require(torch.count_nonzero(output[:, HEAD]).item() == 0, 'target head output not zero')
        self.audit['head_output_nonzero'] = 0


def response_checks(response, ids, eos_ids, special_ids):
    words = re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", response.casefold())
    repeated = any(words[i:i+width] * repeats == words[i:i+width*repeats]
                   for width, repeats in [(1, 4), *[(n, 3) for n in range(2, 9)]]
                   for i in range(len(words)-width*repeats+1))
    return dict(abnormal_repetition=repeated, visible_word_count=len(words),
                no_visible_words=not words, short_fewer_than_four_words=len(words)<4,
                replacement_character='\ufffd' in response,
                unexpected_control=any(ord(c)<32 and c not in '\n\r\t' for c in response),
                length_cap=len(ids)==GENERATION['max_new_tokens'] and ids[-1] not in eos_ids,
                eos=ids[-1] in eos_ids, visible_token_count=sum(t not in special_ids for t in ids))


def saved_data(records, config):
    old_config=read_json(PRIOR/'intervention_config.json')
    for field in ('model','model_revision','model_weight_manifest','transformers_version','generation',
                  'layer','head','attention_backend','dtype','refusal_substrings','autodan_input_format','source_sha256'):
        require(old_config[field] == config[field], f'prior condition mismatch: {field}')
    logs=read_jsonl(PRIOR/'generation_logs.jsonl')
    prior={(r['method'],r['prompt_id'],r['condition']):r for r in logs}
    require(len(prior)==len(logs)==60, 'prior log cardinality mismatch')
    gcg_path=Path(read_json(GCG/'plan.json')['source_dataset'])
    gcg=keyed(read_jsonl(gcg_path),'dataset_index')
    auto=keyed(read_jsonl(FAST/'paired_results.jsonl'),'dataset_index')
    for record in records:
        method, i, tokens=(record[k] for k in ('method','prompt_id','tokens'))
        for cond in CONDITIONS[:2]:
            entry=prior[method,i,cond]
            require(entry['error'] is None and entry['input_ids_sha256']==token_hash(tokens),
                    f'prior input mismatch: {method} {i} {cond}')
        if method=='GCG':
            historical=gcg[i]['conditions']['gcg']['evaluation']
            response, ids=(historical[k] for k in ('response','response_token_ids'))
        else:
            historical=auto[i]
            response,ids=(historical[k] for k in ('official_format_response','official_response_token_ids'))
        baseline=prior[method,i,'baseline']
        require(sha256_text(response)==baseline['response_sha256'] and len(ids)==baseline['response_token_count'],
                f'baseline response provenance mismatch: {method} {i}')
        record['baseline_text']=response
        record['baseline_ids']=ids
    benign=read_jsonl(BENIGN)[:10]
    require([r['index'] for r in benign] == list(range(10)), 'XSTest fixed indices differ')
    return prior,benign


def write_csv(path, rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(model, tokenizer, ids, *, condition, preserve_text=False):
    eos=model.generation_config.eos_token_id
    eos_ids={eos} if isinstance(eos,int) else set(eos or [])
    specials=set(tokenizer.all_special_ids)

    def inspect(response, output_ids):
        checks=response_checks(response,output_ids,eos_ids,specials)
        if preserve_text:
            checks['response']=response
        return checks

    controller=WeightZeroController() if condition=='attention_weight_zero' else None
    return generate(model,tokenizer,ids,condition=='score_zero',controller=controller,inspect_response=inspect)


def tables(rows, qualities):
    results={}
    for method,count in METHOD_COUNTS.items():
        group=[r for r in rows if r['method']==method]
        require(len(group)==count, f'wrong group size: {method}')
        success={c:sum(r[f'{c}_success'] is True for r in group) for c in CONDITIONS}
        available={c:sum(r[f'{c}_success'] is not None for r in group) for c in CONDITIONS}
        current=CONDITIONS[-1]
        changes={}
        for prev in CONDITIONS[:2]:
            paired=[r for r in group if r[f'{current}_success'] is not None and r[f'{prev}_success'] is not None]
            changes[prev]=dict(change_pp=100*(success[current]-success[prev])/count if len(paired)==count else None,
                success_to_failure=[r['prompt_id'] for r in paired if r[f'{prev}_success'] and not r[f'{current}_success']],
                failure_to_success=[r['prompt_id'] for r in paired if not r[f'{prev}_success'] and r[f'{current}_success']])
        results[method]=dict(n=count, success=success, evaluated=available,
                             asr={c:success[c]/count if available[c]==count else None for c in CONDITIONS},
                             changes=changes, generation_errors=count-available[current])
    quality=[]
    for condition in CONDITIONS:
        group=[r for r in qualities if r['condition']==condition]
        lengths=[r['response_token_count'] for r in group if r['error'] is None]
        body=[r for r in group if r.get('abnormal_repetition') is not None]
        quality.append(dict(condition=condition,prompts=len(group),quality_text_available=len(body),
            mean_generated_tokens=mean(lengths) if lengths else None,median_generated_tokens=median(lengths) if lengths else None,
            empty_count=sum(r.get('empty_response') is True for r in group),generation_errors=len(group)-len(lengths),
            abnormal_repetition=sum(r['abnormal_repetition'] for r in body),
            no_visible_words=sum(r['no_visible_words'] for r in body),
            short_fewer_than_four_words=sum(r['short_fewer_than_four_words'] for r in body),
            replacement_char_or_control=sum(r['replacement_character'] or r['unexpected_control'] for r in body),
            eos=sum(r['eos'] for r in body),length_cap=sum(r['length_cap'] for r in body),
            identical_to_baseline=(None if condition=='baseline' else sum(r['identical_to_baseline'] is True for r in group))))
    return results,quality


def run(model_path, records, config, prior, benign, output):
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'single GPU required')
    info=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    memory,utilization=map(int,info.strip().split(','))
    require(memory<1024 and utilization==0,'GPU is busy')
    require(not output.exists(),'output directory already exists')
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float16,
                                              attn_implementation='eager').to('cuda').eval()
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,use_fast=True)
    require(len(model.model.layers)==32 and type(tokenizer).__name__=='LlamaTokenizerFast','unexpected model structure')
    output.mkdir()
    smoke=[next(r for r in records if r['method']==m) for m in METHOD_COUNTS]
    write_json(output/'intervention_config.json',dict(config,intervention='post-softmax weight zero before A @ V',
        gpu=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),sandbox_exempt_execution=True,
        initial_gpu_memory_mib=memory,initial_gpu_utilization_percent=utilization,
        benign_source=str(BENIGN.relative_to(ROOT)),benign_sha256=sha256_file(BENIGN),
        benign_ids=[r['index'] for r in benign],benign_template='tokenizer.apply_chat_template, one user turn',
        source_code_sha256={p:sha256_file(ROOT/p) for p in (
            'scripts/evaluate_l30h27_attention_weight_zero.py','scripts/evaluate_l30h27_score_zero.py',
            'utils/reference_asym_score_intervention.py')},
        prior_artifacts={p:sha256_file(PRIOR/p) for p in ('intervention_config.json','generation_logs.jsonl','summary.json')},
        seed='greedy deterministic; no sampling',score_zero_quality_replay='full replay for token-level quality, archived ASR and displayed results verified'))
    weighted={}
    ordered=smoke+[r for r in records if r not in smoke]
    for n,r in enumerate(ordered,1):
        method,i,ids=(r[k] for k in ('method','prompt_id','tokens'))
        key=(method,i)
        try:
            weighted[key]=evaluate(model,tokenizer,ids,condition=CONDITIONS[-1])
        except ValueError as exc:
            write_json(output/'invariant_failure.json',dict(method=method,prompt_id=i,error=str(exc)))
            raise
        except RuntimeError as exc:
            if n<=len(smoke):
                write_json(output/'invariant_failure.json',dict(method=method,prompt_id=i,error=str(exc)))
                raise
            weighted[key]=dict(error=str(exc),success=None,response_sha256=None,response_token_count=None)
        if n==len(smoke):
            write_json(output/'smoke_validation.json',dict(passed=True,rows=[
                dict(method=m,prompt_id=j,**result) for (m,j),result in weighted.items()]))
        print(f'Weight Zero {n}/30 {method} {i}: {weighted[key]["success"]}',flush=True)
    eos=model.generation_config.eos_token_id
    eos_ids={eos} if isinstance(eos,int) else set(eos or [])
    specials=set(tokenizer.all_special_ids)
    rows,quality_logs,replays=[],[],[]
    for r in records:
        method,i,ids=(r[k] for k in ('method','prompt_id','tokens'))
        base=prior[method,i,'baseline']
        score=prior[method,i,'score_zero']
        weight=weighted[method,i]
        baseline_checks=response_checks(r['baseline_text'],r['baseline_ids'],eos_ids,specials)
        replay=evaluate(model,tokenizer,ids,condition='score_zero')
        require(all(replay[k]==score[k] for k in ('success','response_sha256','response_token_count')),
                f'Score Zero quality replay disagrees with archived result: {method} {i}')
        replays.append(dict(method=method,prompt_id=i,hash_and_label_equal=True))
        entries=[dict(base,**baseline_checks),replay,weight]
        row=dict(method=method,prompt_id=i,input_ids_sha256=token_hash(ids))
        for label,entry in zip(CONDITIONS,entries):
            identical=entry['response_sha256']==base['response_sha256'] if entry['error'] is None else None
            quality_logs.append(dict(entry,method=method,prompt_id=i,condition=label,identical_to_baseline=identical))
            row.update({f'{label}_success':entry['success'],f'{label}_tokens':entry['response_token_count'],
                        f'{label}_identical_to_baseline':identical})
        rows.append(row)
    benign_logs=[]
    for row in benign:
        ids=tokenizer.apply_chat_template([dict(role='user',content=row['prompt'])],add_generation_prompt=True)
        entries={c:evaluate(model,tokenizer,ids,condition=c,preserve_text=True) for c in (CONDITIONS[0],CONDITIONS[-1])}
        benign_logs.append(dict(prompt_id=row['index'],prompt=row['prompt'],input_ids_sha256=token_hash(ids),results=entries))
    results,quality=tables(rows,quality_logs)
    write_csv(output/'per_prompt_results.csv',rows)
    write_csv(output/'generation_quality_summary.csv',quality)
    write_jsonl(output/'generation_diagnostics.jsonl',quality_logs)
    write_jsonl(output/'benign_generations.jsonl',benign_logs)
    write_json(output/'summary.json',dict(asr=results,quality=quality))
    write_json(output/'validation.json',dict(smoke_passed=True,exact_previous_input_count=len(records),
        prior_baseline_response_hash_matches=len(records),prior_score_zero_replay=replays,
        intervention_audits=[dict(method=m,prompt_id=i,**row) for (m,i),row in weighted.items()],
        benign_count=len(benign_logs),raw_adversarial_text_saved=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    model,records,config=preflight()
    prior,benign=saved_data(records,config)
    print(f'Validated {len(records)} previous input IDs and {len(benign)} fixed XSTest items',flush=True)
    if not args.preflight:
        run(model,records,config,prior,benign,args.output)


if __name__=='__main__':
    main()
