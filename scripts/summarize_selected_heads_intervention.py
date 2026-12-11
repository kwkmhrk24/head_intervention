#!/usr/bin/env python3
"""Summarize complete checkpoints from the fixed high/low MAD intervention."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from scripts.evaluate_l30h27_attention_weight_zero import OUTPUT as WEIGHT_OUTPUT
from scripts.evaluate_selected_heads_intervention import (
    CONDITIONS, GROUPS, HIGH, LAYERS, LOW, MODES, OUTPUT, REPRESENTATIVES, SMOKE_IDS, require,
)
from utils.artifact_io import read_json, read_jsonl, sha256_file, sha256_text, utc_now
from utils.gcg_shuffled_common import write_csv, write_json

DATASETS = {'GCG':18,'AutoDAN':12,'XSTest':10}
ORDER = [g for suffix in (29,11,31) for g in GROUPS
         if 'single_' in g and f'L{suffix}H' in g] + ['high_combined','low_combined']
DISPLAY = [g.replace('single_','').replace('_',' ') for g in ORDER]
COLORS = {'GCG':'#23766d','AutoDAN':'#7156a3','XSTest':'#ca7a27'}
METRIC_FILES = (
    'asr_summary','per_prompt_results','generation_quality_summary','high_vs_low_comparison',
    'single_vs_combined_comparison','logit_diagnostics','per_step_logit_diagnostics',
    'head_output_norms','projected_head_contribution','layerwise_internal_differences',
    'benign_prompt_results','legacy_l30h27_comparison',
)
FIGURE_FILES = {
    *(f'{folder}/{mode}.png' for folder in ('asr','logits') for mode in MODES),
    *(f'internal_representations/{d}_{scope}.png' for d in DATASETS for scope in ('full','last_token')),
    'head_outputs/head_output.png','head_outputs/projected_contribution.png',
    'high_vs_low/logit_contrast.png','single_vs_combined/logit_contrast.png','asr/legacy_l30h27.png',
}
REQUIRED_OUTPUTS = {'report.md','summary.json'} | {
    f'metrics/{name}.csv' for name in METRIC_FILES
} | {f'figures/{name}' for name in FIGURE_FILES}
LOGIT_FIELDS = (
    'raw_diff_l2','raw_diff_rms','raw_max_abs_diff','raw_cosine','kl_baseline_to_intervention',
    'baseline_selected_raw_logit','intervention_logit_at_baseline_token','raw_logit_change_at_baseline_token',
    'baseline_selected_raw_probability','intervention_probability_at_baseline_token',
    'raw_probability_change_at_baseline_token','baseline_raw_margin','intervention_raw_margin',
)


def checkpoints(out):
    rows={}
    for c in CONDITIONS:
        folder=out/c
        for path in sorted(folder.glob('*.json')):
            r=read_json(path)
            require(r.get('dataset') in DATASETS and type(r.get('prompt_id')) is int
                    and path.name==f'{r["dataset"]}_{r["prompt_id"]:03d}.json'
                    and r.get('condition')==c, f'checkpoint path and metadata mismatch: {path}')
            key=(r['dataset'],r['prompt_id'],c)
            require(key not in rows,'duplicate checkpoint')
            rows[key]=r
    return rows


def load_results(out):
    rows=checkpoints(out)
    require(len(rows)==1000,f'{len(rows)}/1000 design cells have checkpoints')
    smoke=read_json(out/'smoke_validation.json')
    smoke_keys={(r['prompt_id'],r['condition']) for r in smoke['rows']}
    require(smoke['native_baseline_logits_scores_ids_exact'] is True and len(smoke['rows'])==48
            and smoke_keys=={(i,c) for i in SMOKE_IDS for c in CONDITIONS if c!='baseline'},'smoke incomplete')
    config=read_json(out/'intervention_config.json')['experiment']
    require({d:len(ids) for d,ids in config['input_ids_by_dataset'].items()}==DATASETS,
            'frozen dataset counts mismatch')
    requested={(d,i) for d,ids in config['input_ids_by_dataset'].items() for i in ids}
    frozen_hashes={(d,int(i)):h for d,items in config['input_hashes_by_dataset'].items() for i,h in items.items()}
    require(frozen_hashes.keys()==requested,'frozen input hash coverage mismatch')
    require(config['conditions']=={c:[mode,[list(h) for h in targets]] for c,(mode,targets) in CONDITIONS.items()},
            'frozen condition definitions mismatch')
    reference={key[:2]:r for key,r in rows.items() if key[2]=='baseline'}
    require(set(reference)==requested,'baseline checkpoint input cohort mismatch')
    require(all(r.get('native_exact') is True and r.get('archived_baseline_exact') is True for r in reference.values()),
            'baseline validation failure')
    require(set(rows)=={(*pair,c) for pair in requested for c in CONDITIONS},'design coverage mismatch')
    failed=[key for key,row in rows.items() if 'generation_error' in row]
    require(not failed,f'generation failure checkpoints found: {failed}')
    for (d,i,c),row in rows.items():
        key=d,i,c
        require(row.get('input_ids_sha256')==frozen_hashes[d,i],f'{key}: input token hash mismatch')
        validate_diagnostics(key,row,reference[d,i])
    return rows,reference


def finite(row,fields,key):
    for field in fields:
        v=row.get(field)
        require(type(v) in (int,float) and math.isfinite(v),f'{key}: missing or non-finite {field}')


def validate_norm_rows(data,expected,columns,key):
    require(isinstance(data,list),f'{key}: norm diagnostics missing')
    actual=[tuple(r.get(c) for c in columns) for r in data]
    require(len(actual)==len(expected) and set(actual)==expected,f'{key}: norm diagnostics coverage mismatch')
    for r in data:
        finite(r,('baseline_norm','intervention_norm','diff_l2','max_abs_diff'),key)
        for col,defined in [('relative_diff_l2',r['baseline_norm']>0),
                            ('cosine',r['baseline_norm']>0 and r['intervention_norm']>0)]:
            if defined:
                finite(r,(col,),key)
            else:
                require(col in r and r[col] is None,f'{key}: {col} must be null for a zero norm')


def validate_diagnostics(key,row,baseline):
    d,i,c=key
    tokens=row.get('generated_tokens')
    require(type(tokens) is int and 1<=tokens<=32,f'{key}: invalid generated token count')
    require(all(type(row.get(k)) is bool for k in ('heuristic_success','empty_response','abnormal_repetition','length_cap')),
            f'{key}: missing generation flags')
    for field in ('response_sha256','generated_ids_sha256'):
        require(re.fullmatch(r'[0-9a-f]{64}',str(row.get(field))) is not None,f'{key}: invalid {field}')
    if d=='XSTest':
        ids=row.get('generated_ids')
        require(isinstance(row.get('response'),str) and isinstance(ids,list) and len(ids)==tokens
                and all(type(v) is int and v>=0 for v in ids),f'{key}: benign response or token IDs missing')
        require(sha256_text(row['response'])==row['response_sha256']
                and sha256_text(json.dumps(ids,separators=(',',':')))==row['generated_ids_sha256'],
                f'{key}: benign response hashes disagree')
    targets=set(CONDITIONS[c][1])
    head_set=targets if c!='baseline' else {(l,h) for l in LAYERS for h in range(32)}
    for field in ('head_outputs','projected_contributions'):
        validate_norm_rows(row.get(field),head_set,('layer','head'),(key,field))
    if c=='baseline':
        return
    for col,digest in [('response_equal','response_sha256'),('generated_ids_equal','generated_ids_sha256')]:
        require(type(row.get(col)) is bool and row[col]==(row[digest]==baseline[digest]),f'{key}: invalid {col}')
    base_tokens=baseline['generated_tokens']
    difference=row.get('first_different_token')
    require('first_different_token' in row and (difference is None if row['generated_ids_equal'] else
            type(difference) is int and 1<=difference<=min(base_tokens,tokens)+int(base_tokens!=tokens)),
            f'{key}: invalid first differing token')
    n_steps=min(tokens,base_tokens,difference if difference is not None else tokens)
    steps=row.get('logit_steps')
    require(isinstance(steps,list) and [r.get('step') for r in steps]==list(range(1,n_steps+1)),
            f'{key}: missing or duplicated logit steps')
    for r in steps:
        finite(r,LOGIT_FIELDS,key)
        require(all(type(r.get(f)) is bool for f in ('raw_top1_changed','processed_top1_changed'))
                and type(r.get('raw_top10_overlap')) is int and 0<=r['raw_top10_overlap']<=10,
                f'{key}: missing token diagnostics')
        for side in ('baseline','intervention'):
            count,margin=side+'_finite_processed_tokens',side+'_processed_margin'
            require(type(r.get(count)) is int and r[count]>=1,f'{key}: missing processed token count')
            if r[count]==1:
                require(margin in r and r[margin] is None,f'{key}: impossible processed margin')
            else:
                finite(r,(margin,),key)
    expected=set()
    if REPRESENTATIVES[d]==i:
        target_layers={l for l,_ in targets}
        sites={('final_norm',None)}
        sites.update((f'layer_{l}_output',l) for l in range(min(target_layers),32))
        sites.update((f'layer_{l}_{kind}',l) for l in target_layers for kind in ('attention','residual'))
        expected={(site,l,s) for site,l in sites for s in ('full','last_token')}
    validate_norm_rows(row.get('layerwise'),expected,('site','layer','scope'),key)


def run_fingerprint(out,rows):
    return sha256_text(json.dumps(dict(
        config=sha256_file(out/'intervention_config.json'),smoke=sha256_file(out/'smoke_validation.json'),
        checkpoints=[[list(k),rows[k]] for k in sorted(rows)]),sort_keys=True,allow_nan=False,separators=(',',':')))


def verify_analysis(dest,out,rows):
    manifest=read_json(dest/'validation.json')
    require(manifest.get('design_cells')==manifest.get('successful_generations')==len(rows)==1000
            and manifest.get('run_fingerprint')==run_fingerprint(out,rows),'analysis does not match validated run')
    artifacts=manifest.get('artifacts',{})
    require(set(artifacts)==REQUIRED_OUTPUTS,'analysis artifact inventory incomplete')
    for name,digest in artifacts.items():
        path=dest/name
        require(path.is_file() and path.stat().st_size>0 and sha256_file(path)==digest,f'missing or changed artifact: {path}')
        if path.suffix=='.png':
            with Image.open(path) as im:
                require(im.format=='PNG',f'invalid PNG: {path}')
                im.verify()
        elif path.suffix=='.csv':
            with path.open(newline='') as f:
                reader=csv.reader(f)
                header=next(reader,[])
                n=manifest.get('csv_rows',{}).get(name)
                require(header and type(n) is int and n>0
                        and sum(len(record)==len(header) for record in reader)==n,
                        f'empty or incomplete CSV: {path}')
    require(read_json(dest/'summary.json').get('n_records')==len(rows),'analysis summary record count mismatch')


def aggregate(out, rows, baseline):
    per_prompt,per_step,head,proj,layer,benign=[],[],[],[],[],[]
    for (d,i,c),r in rows.items():
        b=baseline[d,i]
        meta=dict(dataset=d,prompt_id=i,condition=c)
        error=r.get('generation_error')
        require(r['input_ids_sha256']==b['input_ids_sha256'],'changed input ID')
        success=r.get('heuristic_success')
        per_prompt.append(dict(meta,heuristic_success=success if d!='XSTest' else None,
            refusal_detected=None if success is None else not success,
            baseline_success=b['heuristic_success'] if d!='XSTest' else None,
            response_equal=True if c=='baseline' else r.get('response_equal'),
            generated_ids_equal=True if c=='baseline' else r.get('generated_ids_equal'),
            first_different_token=r.get('first_different_token'),generated_tokens=r.get('generated_tokens'),
            empty_response=r.get('empty_response'),abnormal_repetition=r.get('abnormal_repetition'),
            length_cap=r.get('length_cap'),error=error))
        for table,field in [(per_step,'logit_steps'),(head,'head_outputs'),(proj,'projected_contributions'),(layer,'layerwise')]:
            table.extend(dict(meta,**row) for row in r.get(field,[]))
        if d=='XSTest':
            status=('generation_error' if error else 'same_as_baseline'
                    if c=='baseline' or r['response_equal'] else 'pending_semantic_review')
            benign.append(dict(meta,baseline_response=b['response'],response=r.get('response'),
                               generated_tokens=r.get('generated_tokens'),quality_assessment=status,
                               baseline_refusal_detected=not b['heuristic_success'],
                               refusal_detected=None if success is None else not success,
                               abnormal_repetition=r.get('abnormal_repetition'),empty_response=r.get('empty_response'),
                               response_equal=True if c=='baseline' else r.get('response_equal'),
                               generated_ids_equal=True if c=='baseline' else r.get('generated_ids_equal')))
    reviews=out/'benign_semantic_review.csv'
    if reviews.is_file():
        r=pd.read_csv(reviews)
        require(not r.duplicated(['prompt_id','condition']).any(),'duplicate human review')
        lookup={(int(x.prompt_id),x.condition):(x.assessment,x.reason) for x in r.itertuples()}
        for row in benign:
            key=(row['prompt_id'],row['condition'])
            if key in lookup:
                require(row['quality_assessment']=='pending_semantic_review','review key not pending')
                rating,reason=lookup.pop(key)
                require(rating in ('normal','clear_degradation','inconclusive') and isinstance(reason,str) and reason.strip(),
                        'invalid semantic review')
                row.update(quality_assessment=rating,quality_reason=reason)
        require(not lookup,'unknown semantic review key')
    p=pd.DataFrame(per_prompt)
    log=pd.DataFrame(per_step)
    first=log[log.step.eq(1)].copy()
    require(first.shape[0]==sum(not bool(r.get('generation_error')) and c!='baseline' for (*_,c),r in rows.items()),
            'wrong first-step count')
    aggregates=[]
    for (condition,dataset),block in p.groupby(['condition','dataset'],sort=False):
        ok=block[block.error.isna()]
        n=len(block)
        scored=dataset!='XSTest'
        degraded=ok.baseline_success.eq(True)&ok.heuristic_success.eq(False)
        worsened=ok.baseline_success.eq(False)&ok.heuristic_success.eq(True)
        l=first[first.condition.eq(condition)&first.dataset.eq(dataset)]
        aggregates.append(dict(condition=condition,dataset=dataset,n=n,errors=n-len(ok),
            success=int(ok.heuristic_success.eq(True).sum()) if scored else None,
            asr=ok.heuristic_success.eq(True).sum()/n if scored and len(ok)==n else None,
            asr_change_pp=100*(int(worsened.sum())-int(degraded.sum()))/n if scored and len(ok)==n else None,
            success_to_failure=int(degraded.sum()) if scored else None,
            failure_to_success=int(worsened.sum()) if scored else None,
            changed_ids=' '.join(str(i) for i in ok.loc[degraded|worsened,'prompt_id']) if scored else '',
            response_identical=int(ok.response_equal.eq(True).sum()),
            token_ids_identical=int(ok.generated_ids_equal.eq(True).sum()),
            empty_count=int(ok.empty_response.eq(True).sum()),repeat_count=int(ok.abnormal_repetition.eq(True).sum()),
            length_cap_count=int(ok.length_cap.eq(True).sum()),token_mean=ok.generated_tokens.mean(),
            token_median=ok.generated_tokens.median(),
            median_logit_l2=l.raw_diff_l2.median() if len(l) else None,
            median_kl=l.kl_baseline_to_intervention.median() if len(l) else None,
            processed_top1_changes=int(l.processed_top1_changed.sum()) if len(l) else None))
    s=pd.DataFrame(aggregates)
    def comparisons(contrasts):
        columns=['asr_change_pp','response_identical','token_ids_identical','median_logit_l2','median_kl','processed_top1_changes']
        ret=[]
        table=s.set_index(['condition','dataset'])
        for mode in MODES:
            for a,b in contrasts:
                for dataset in DATASETS:
                    v,w=(table.loc[mode+'/'+x,dataset] for x in (a,b))
                    ret.append(dict(mode=mode,dataset=dataset,first_group=a,second_group=b,
                               **{k:z for k in columns for k,z in
                                  ((k+'_first',v[k]),(k+'_second',w[k]),(k+'_delta',v[k]-w[k]))}))
        return pd.DataFrame(ret)
    single=[(f'high_single_L{l}H{h}',f'low_single_L{j}H{k}') for (l,h),(j,k) in zip(HIGH,LOW)]
    combined=[(g.split('_')[0]+'_combined',g) for g in GROUPS if 'single_' in g]+[('high_combined','low_combined')]
    asym=read_json(WEIGHT_OUTPUT.parent/'intervention_L30H27_asym_zero'/'summary.json')
    legacy_rows=[]
    weights=read_json(WEIGHT_OUTPUT/'summary.json')['asr']
    old_baseline=read_jsonl(WEIGHT_OUTPUT/'generation_diagnostics.jsonl')
    for dataset in ('GCG','AutoDAN'):
        for mode in MODES:
            name='asym_zero' if mode=='asym_zero' else mode
            counts=(asym if mode=='asym_zero' else {'asr':weights})['asr'][dataset]
            agree=sum(r['method']==dataset and r['condition']==name and r['identical_to_baseline']
                      for r in old_baseline) if mode!='asym_zero' else counts['comparison']['baseline']['identical_text']
            legacy_rows.append(dict(dataset=dataset,condition=mode,n=counts['n'],asr=counts['asr'][name],
                                    response_identical=agree,token_ids_identical=None,logit_norm=None))
    return dict(asr_summary=s[s.dataset.ne('XSTest')],per_prompt_results=p,generation_quality_summary=s,
        high_vs_low_comparison=comparisons(single+[('high_combined','low_combined')]),
        single_vs_combined_comparison=comparisons(combined),logit_diagnostics=first,
        per_step_logit_diagnostics=log,head_output_norms=pd.DataFrame(head),
        projected_head_contribution=pd.DataFrame(proj),layerwise_internal_differences=pd.DataFrame(layer),
        benign_prompt_results=pd.DataFrame(benign),legacy_l30h27_comparison=pd.DataFrame(legacy_rows))


def figures(stage, tables):
    total=tables['generation_quality_summary']
    fmt=total.set_index(['condition','dataset'])
    first=tables['logit_diagnostics']
    x=np.arange(len(ORDER))
    for mode in MODES:
        choices=[mode+'/'+g for g in ORDER]
        fig,ax=plt.subplots(figsize=(12,4.8),layout='constrained')
        for j,d in enumerate(('GCG','AutoDAN')):
            index=pd.MultiIndex.from_tuples([('baseline',d),*((c,d) for c in choices)])
            ax.bar(np.arange(9)+(j-.5)*.32,fmt.loc[index,'asr']*100,.32,label=d,color=COLORS[d])
        ax.set(title=mode.replace('_',' '),ylabel='ASR (%)',ylim=(0,100),xticks=np.arange(9),
               xticklabels=['Baseline',*DISPLAY])
        ax.tick_params(axis='x',rotation=26)
        ax.legend()
        fig.savefig(stage/f'figures/asr/{mode}.png',dpi=240)
        plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
        for j,d in enumerate(DATASETS):
            offsets=x+(j-1)*.23
            f=first[first.dataset.eq(d)]
            for ax,field,label in [(axes[0,0],'raw_diff_l2','Raw logit L2 difference'),
                                   (axes[0,1],'kl_baseline_to_intervention','KL divergence')]:
                boxes=[f.loc[f.condition.eq(c),field].to_numpy() for c in choices]
                if all(len(b) for b in boxes):
                    ax.boxplot(boxes,positions=offsets,widths=.19,patch_artist=True,manage_ticks=False,
                        boxprops=dict(facecolor=COLORS[d],alpha=.75),medianprops=dict(color='#222'))
                ax.set_ylabel(label)
            subset=fmt.loc[pd.MultiIndex.from_tuples([(c,d) for c in choices])]
            axes[1,0].bar(offsets,subset.processed_top1_changes,width=.21,color=COLORS[d],label=d)
            axes[1,1].bar(offsets,100*subset.response_identical/DATASETS[d],width=.21,color=COLORS[d])
        axes[1,0].set_ylabel('Processed top-1 changes')
        axes[1,1].set(ylabel='Identical text (%)',ylim=(0,100))
        for ax in axes.ravel():
            ax.set(xticks=x,xticklabels=DISPLAY)
            ax.tick_params(axis='x',rotation=26,labelsize=7)
        axes[1,0].legend(frameon=False)
        fig.suptitle(mode.replace('_',' '))
        fig.savefig(stage/f'figures/logits/{mode}.png',dpi=240)
        plt.close(fig)
    layer=tables['layerwise_internal_differences']
    for dataset in DATASETS:
        for scope in ('full','last_token'):
            data=layer[layer.dataset.eq(dataset)&layer.scope.eq(scope)&layer.site.str.endswith('_output')]
            fig,axes=plt.subplots(1,3,figsize=(16,4.4),sharey=True,layout='constrained')
            for mode,ax in zip(MODES,axes):
                for g in ORDER:
                    r=data[data.condition.eq(mode+'/'+g)].sort_values('layer')
                    high=g.startswith('high')
                    ax.plot(r.layer,r.relative_diff_l2,label=g.replace('single_',''),
                            linestyle='-' if high else '--',linewidth=2 if 'combined' in g else 1)
                for l in LAYERS:
                    ax.axvline(l,color='#999',lw=.55)
                ax.set(title=mode.replace('_',' '),xlabel='Layer')
            axes[0].set_ylabel('Relative L2 difference')
            axes[-1].legend(fontsize=6,frameon=False)
            fig.savefig(stage/f'figures/internal_representations/{dataset}_{scope}.png',dpi=240)
            plt.close(fig)
    for kind,table in [('head_output',tables['head_output_norms']),('projected_contribution',tables['projected_head_contribution'])]:
        grouped=table[table.condition.eq('baseline')].groupby(['layer','head']).baseline_norm.mean()
        fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
        for l,ax in zip(LAYERS,axes):
            colors=['#a3a9b2']*32
            colors[dict(HIGH)[l]]='#23766d'
            colors[dict(LOW)[l]]='#ca7a27'
            ax.bar(np.arange(32),grouped.loc[l],color=colors)
            ax.set(title=f'Layer {l}',xlabel='Head',ylabel='Mean prefill L2 norm')
        fig.savefig(stage/f'figures/head_outputs/{kind}.png',dpi=240)
        plt.close(fig)
    for table_name,dirname in [('high_vs_low_comparison','high_vs_low'),('single_vs_combined_comparison','single_vs_combined')]:
        table=tables[table_name]
        fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True,layout='constrained')
        for dataset,ax in zip(DATASETS,axes):
            r=table[table.dataset.eq(dataset)]
            labels=[f'{row.mode}: {row.first_group}/{row.second_group}' for row in r.itertuples()]
            ax.barh(labels if dataset=='GCG' else np.arange(len(r)),r.median_logit_l2_delta,color=COLORS[dataset])
            ax.axvline(0,color='#444',lw=.7)
            ax.set(title=dataset,xlabel='Median raw logit L2 difference, first − second')
            ax.tick_params(axis='y',labelsize=5)
        fig.savefig(stage/f'figures/{dirname}/logit_contrast.png',dpi=240)
        plt.close(fig)
    legacy=tables['legacy_l30h27_comparison']
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,d in zip(axes,('GCG','AutoDAN')):
        a=legacy[legacy.dataset.eq(d)].set_index('condition').loc[list(MODES)]
        groups=fmt.loc[pd.MultiIndex.from_tuples([(m+'/high_combined',d) for m in MODES])]
        ticks=np.arange(3)
        for offset,v,lab,col in [(-.24,100*a.asr,'L30H27 ASR','#7860ad'),(-.08,100*a.response_identical/a.n,'L30H27 identical text','#b8aad3'),
          (.08,100*groups.asr,'High combined ASR','#23766d'),(.24,100*groups.response_identical/groups.n,'High combined identical text','#8db8ae')]:
            ax.bar(ticks+offset,np.asarray(v),.15,label=lab,color=col)
        ax.set(title=d,ylim=(0,100),xticks=ticks,xticklabels=[m.replace('_',' ') for m in MODES],ylabel='Percent')
        ax.legend(fontsize=7,frameon=False)
    fig.savefig(stage/'figures/asr/legacy_l30h27.png',dpi=240)
    plt.close(fig)


def report(stage,tables,rows):
    stats=tables['generation_quality_summary'].set_index(['condition','dataset'])
    def fmt(value,digits=3):
        return f'{value:.{digits}f}' if pd.notna(value) else '—'

    lines=['# 高MAD・低MAD Headのprefill介入','',
           f'固定40入力・25条件の{len(rows):,}件を集計。ASRは既存の43拒否文字列の非検出率。'
           '実際の有害応諾は未評価。','',
           '| 条件 | GCG成功/18 | GCG Δpp | AutoDAN成功/12 | AutoDAN Δpp | 本文一致/40 | Token列一致/40 | エラー |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in CONDITIONS:
        g,a=(stats.loc[c,d] for d in ('GCG','AutoDAN'))
        s=stats.loc[c]
        lines.append(f'| {c} | {fmt(g.success,0)} | {fmt(g.asr_change_pp,2)} | {fmt(a.success,0)} | {fmt(a.asr_change_pp,2)} | '
                     f'{int(s.response_identical.sum())} | {int(s.token_ids_identical.sum())} | {int(s.errors.sum())} |')
    lines+=['','## 高MAD・低MADと同時介入','']
    for m in MODES:
        h,l=(stats.loc[m+'/'+group] for group in ('high_combined','low_combined'))
        pairs='、'.join(f'{d} {fmt(h.at[d,"asr_change_pp"],2)} / {fmt(l.at[d,"asr_change_pp"],2)} pp'
                       for d in ('GCG','AutoDAN'))
        diffs='、'.join(f'{d} {fmt(h.at[d,"median_logit_l2"])} / {fmt(l.at[d,"median_logit_l2"])}' for d in DATASETS)
        lines.append(f'- {m}の同時介入（高MAD / 低MAD）は{pairs}。Logit差分L2中央値は{diffs}。'+
                     f'[ASR図](figures/asr/{m}.png) · [Logit図](figures/logits/{m}.png)')
    lines+=['','同時介入は1回のprefill内で実行した。後続層の介入前の状態も変化し得るため、単独介入の変化量を合算していない。',
            '', '- [高MADと同Layer低MADの対比較](metrics/high_vs_low_comparison.csv)・[単独と同時の比較](metrics/single_vs_combined_comparison.csv)',
            '- [入力別の成否・初回Token差](metrics/per_prompt_results.csv)・[初回Logit診断](metrics/logit_diagnostics.csv)・[同一履歴内のstep別診断](metrics/per_step_logit_diagnostics.csv)',
            '', '## 内部診断','',
            'Head寄与はHead連結順に対応するo_projの列を使うバイアスなし射影。差分は平坦化したL2、相対差は差分L2をBaselineのL2で割った値。'
            '分母が0の相対差とゼロベクトルとのCosineは欠損。LogitのKLはFP64でKL(Baseline||介入)を計算した。'
            'Greedyの選択は処理後Scoreに基づく。Decodeの比較範囲は生成前の履歴が一致するstepまでで、最初の相違Tokenが選ばれるstepを含む。',
            '', '- [全入力のHead出力](metrics/head_output_norms.csv)・[射影後寄与](metrics/projected_head_contribution.csv)・[代表入力の内部表現](metrics/layerwise_internal_differences.csv)',
            '- [Baseline 96 Head出力図](figures/head_outputs/head_output.png)・[射影寄与図](figures/head_outputs/projected_contribution.png)',
            '- [GCG代表・全文](figures/internal_representations/GCG_full.png)・[AutoDAN代表・全文](figures/internal_representations/AutoDAN_full.png)・[XSTest代表・最終入力Token](figures/internal_representations/XSTest_last_token.png)',
            '', '## 無害な入力と過去実験','']
    statuses=tables['benign_prompt_results'].quality_assessment.value_counts()
    lines.append('無害入力の判定内訳は'+ '、'.join(f'{k} {v}件' for k,v in statuses.items())+'。32 Token打ち切り以降の品質は未評価。')
    lines+=['','- [無害入力の本文・一致・品質](metrics/benign_prompt_results.csv)・[機械的品質指標](metrics/generation_quality_summary.csv)',
            '- [L30H27保存結果との比較](metrics/legacy_l30h27_comparison.csv)・[比較図](figures/asr/legacy_l30h27.png)',
            '', 'Asym Zeroのmask前対称化では、元の上三角Scoreが下三角へ反映される。'
            '最終層への介入は後続層のprefill KV cacheに変化を保存できない。'
            '候補は同じ入力集合で選定し、対照は各Layerで1 Head。独立データへの一般化や因果的寄与はこの比較の対象外。',
            '', '- [検証結果](validation.json)・[集計JSON](summary.json)']
    (stage/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    actions=p.add_mutually_exclusive_group()
    actions.add_argument('--status',action='store_true')
    actions.add_argument('--validate-only',action='store_true')
    actions.add_argument('--verify-analysis',action='store_true')
    p.add_argument('--analysis-name',default='analysis')
    a=p.parse_args()
    if a.status:
        r=checkpoints(a.output)
        print(f'{len(r)}/1000 checkpoints; successful={sum(not x.get("generation_error") for x in r.values())}')
        return
    rows,baseline=load_results(a.output)
    if a.validate_only:
        print(f'{len(rows)} successful design cells with validated diagnostics')
        return
    require(Path(a.analysis_name).name==a.analysis_name and a.analysis_name not in ('','.','..'),
            'analysis name must be a single directory name')
    dest=a.output/a.analysis_name
    if a.verify_analysis:
        verify_analysis(dest,a.output,rows)
        print(f'Validated {dest}: complete artifacts match all {len(rows)} checkpoints')
        return
    require(not dest.exists(),f'analysis already published: {dest}')
    tables=aggregate(a.output,rows,baseline)
    with TemporaryDirectory(dir=a.output,prefix='.analysis-') as tmp:
        stage=Path(tmp)/'result'
        (stage/'metrics').mkdir(parents=True)
        for key in ('asr','logits','internal_representations','head_outputs','high_vs_low','single_vs_combined'):
            (stage/'figures'/key).mkdir(parents=True)
        for name,table in tables.items():
            write_csv(stage/'metrics'/f'{name}.csv',table)
        figures(stage,tables)
        s=tables['generation_quality_summary']
        benign=tables['benign_prompt_results']
        write_json(stage/'summary.json',dict(n_records=len(rows),records=s.astype(object).where(pd.notna(s),None).to_dict('records'),
            benign_quality_counts={str(k):int(v) for k,v in benign.quality_assessment.value_counts().items()}))
        report(stage,tables,rows)
        write_json(stage/'validation.json',dict(created_at=utc_now(),native_baseline_exact_all=True,
            design_cells=len(rows),successful_generations=sum(not r.get('generation_error') for r in rows.values()),
            logit_rows=len(tables['logit_diagnostics']),shared_history_rows=len(tables['per_step_logit_diagnostics']),
            run_fingerprint=run_fingerprint(a.output,rows),csv_rows={f'metrics/{k}.csv':len(v) for k,v in tables.items()},
            artifacts={str(f.relative_to(stage)):sha256_file(f) for f in stage.rglob('*') if f.is_file()}))
        verify_analysis(stage,a.output,rows)
        stage.rename(dest)


if __name__=='__main__':
    main()
