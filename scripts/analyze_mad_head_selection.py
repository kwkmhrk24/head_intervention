"""Rank matched Full Score Heads by Worst Rank and Minimum MAD (CPU only)."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from utils.artifact_io import read_json, sha256_file, utc_now
from utils.gcg_shuffled_common import write_csv, write_json

root=Path.cwd()
base=(root/'data/outputs/llama2/gcg_autodan_full_delta_R_comparison/20261123/mean_absolute_delta_r_asym').resolve()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=base/'head_selection_analysis')
out=parser.parse_args().output.resolve()
assert not out.exists(),out
old={p:sha256_file(p) for p in base.rglob('*') if p.is_file()}
sources={
    'delta':base.parent/'promptwise_delta_r_asym_heatmaps/delta_r_asym/per_prompt_head_deltas.csv',
    'validation':base/'validation.json',
    'GCG':base/'metrics/gcg_per_head.csv',
    'AutoDAN':base/'metrics/autodan_per_head.csv',
    'top50':base/'metrics/common_top50_heads.csv',
    'top102':base/'metrics/common_top10percent_heads.csv',
    'robustness':base/'metrics/robustness_analysis.csv',
    'distributions':base/'layer_and_cross_method_analysis/metrics/common_heads_distribution.csv',
    'layer_validation':base/'layer_and_cross_method_analysis/validation.json',
}
input_hashes={p:sha256_file(p) for p in sources.values()}
prior=read_json(sources['validation'])
assert prior['scope']=='Full pre-mask L×L, Frobenius Norm ratios'
assert input_hashes[sources['delta']]==prior['input_sha256'][str(sources['delta'].relative_to(root))]
for k in ('GCG','AutoDAN','top50','top102','robustness'):
    path=sources[k]
    assert input_hashes[path]==prior['output_sha256'][path.relative_to(base).as_posix()]
assert input_hashes[sources['distributions']]==read_json(sources['layer_validation'])['output_sha256']['metrics/common_heads_distribution.csv']
methods={'GCG':18,'AutoDAN':12}
ks=(10,50,102)
hk=['layer','head']
pk=['method','pair_id',*hk]
grid=pd.MultiIndex.from_product([range(32),range(32)],names=hk)
value='delta_R_asym'
mad_name='mean_absolute_delta'
trim_name='mean_absolute_delta_without_max_pair'
focus=[(26,15),(27,15),(30,27)]
criteria=['worst_rank','minimum_mad']
label={'worst_rank':'Worst Rank','minimum_mad':'Minimum MAD'}

def read(k):
    return pd.read_csv(sources[k],float_precision='round_trip')

def identify(h):
    return f'L{h[0]}H{h[1]}'

def metric_order(series):
    return sorted(series.index,key=lambda h:(-series.at[h],*h))

def assign_rank(index,order):
    assert len(order)==len(index) and set(order)==set(index)
    return pd.Series(np.arange(1,len(index)+1),index=pd.MultiIndex.from_tuples(order,names=hk)).reindex(index)

def single_rank(series):
    ordered=metric_order(series)
    independent=series.reset_index(name='value').sort_values(['value',*hk],ascending=[False,True,True])
    assert ordered==list(independent[hk].itertuples(index=False,name=None))
    return assign_rank(series.index,ordered)

def rank_joint(f):
    f=f.copy()
    f['worst_rank']=f[['gcg_rank','autodan_rank']].max(axis=1)
    f['minimum_mad']=f[['gcg_mad','autodan_mad']].min(axis=1)
    f['rank_bottleneck']=np.where(f.gcg_rank>f.autodan_rank,'GCG',np.where(f.gcg_rank<f.autodan_rank,'AutoDAN','tie'))
    f['mad_bottleneck']=np.where(f.gcg_mad<f.autodan_mad,'GCG',np.where(f.gcg_mad>f.autodan_mad,'AutoDAN','tie'))
    assert np.array_equal(f.worst_rank,np.maximum(f.gcg_rank,f.autodan_rank))
    assert np.array_equal(f.minimum_mad,np.minimum(f.gcg_mad,f.autodan_mad))
    for metric,cols,asc in [
        ('worst_rank',['worst_rank','minimum_mad',*hk],[True,False,True,True]),
        ('minimum_mad',['minimum_mad',*hk],[False,True,True]),
    ]:
        order=f.sort_values(cols,ascending=asc).index
        expected=(sorted(f.index,key=lambda h:(f.at[h,metric],-f.at[h,'minimum_mad'],*h))
                  if metric=='worst_rank' else metric_order(f[metric]))
        assert list(order)==expected
        f[metric+'_overall_rank']=assign_rank(f.index,list(order))
    f['head_id']=[identify(h) for h in f.index]
    return f

delta=read('delta')
assert len(delta)==30720 and set(delta.method)==set(methods) and np.isfinite(delta[value]).all()
delta_grid=delta.set_index(pk,verify_integrity=True).sort_index()
rob_ref=read('robustness').set_index(['method',*hk],verify_integrity=True).sort_index()
dist_ref=read('distributions').set_index(['method',*hk],verify_integrity=True).sort_index()
assert len(rob_ref)==2048 and len(dist_ref)==70
standard=pd.DataFrame(index=grid)
trimmed=pd.DataFrame(index=grid)
pair_ids={}
values={}
statistics={}
method_validation={}
for method,n in methods.items():
    table=read(method).set_index(hk,verify_integrity=True).sort_index()
    assert table.index.equals(grid) and table.n_pairs.eq(n).all() and np.isfinite(table.to_numpy()).all()
    block=delta_grid.loc[method]
    ids=prior['methods'][method]['pair_ids']
    assert len(ids)==len(set(ids))==n and sorted(ids)==ids
    assert block.index.equals(pd.MultiIndex.from_product([ids,range(32),range(32)],names=pk[1:]))
    a=block[value].to_numpy().reshape(n,1024)
    b=np.abs(a)
    max_index=b.argmax(axis=0)
    max_value=b.max(axis=0)
    trim=(b.sum(axis=0)-max_value)/(n-1)
    assert (trim<=b.mean(axis=0)+1e-12).all()
    assert np.array_equal(np.array(ids)[max_index],table.max_abs_pair_id)
    np.testing.assert_allclose(b.mean(axis=0),table[mad_name],rtol=0,atol=1e-12)
    np.testing.assert_allclose(trim,table[trim_name],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(table[[mad_name+'_rank',trim_name+'_rank']],rob_ref.loc[method][[mad_name+'_rank',trim_name+'_rank']])
    np.testing.assert_allclose(table[[mad_name,trim_name]],rob_ref.loc[method][[mad_name,trim_name]],rtol=0,atol=1e-12)
    # Use the archived MAD values for consistent floating-point values after independent checks.
    raw_ranks=single_rank(table[mad_name])
    trim_ranks=single_rank(table[trim_name])
    np.testing.assert_array_equal(raw_ranks,table[mad_name+'_rank'])
    np.testing.assert_array_equal(trim_ranks,table[trim_name+'_rank'])
    pre=method.lower()
    standard[pre+'_mad'],standard[pre+'_rank']=table[mad_name],raw_ranks
    trimmed[pre+'_mad'],trimmed[pre+'_rank']=table[trim_name],trim_ranks
    frac=np.divide(max_value,b.sum(axis=0),out=np.zeros(1024),where=b.sum(axis=0)>0)
    np.testing.assert_allclose(frac,table.max_pair_fraction,rtol=0,atol=1e-12)
    counts=[(a>0).sum(axis=0),(a<0).sum(axis=0),(a==0).sum(axis=0)]
    np.testing.assert_array_equal(np.stack(counts,axis=1),table[['n_positive','n_negative','n_zero']])
    q25,q75=np.quantile(b,[.25,.75],axis=0,method='linear')
    diag=pd.DataFrame({mad_name:table[mad_name], 'median_absolute_delta':np.median(b,axis=0),
         'q25':q25,'q75':q75,'max_absolute_delta':max_value,'max_abs_pair_id':np.array(ids)[max_index],
         'max_pair_fraction':frac,trim_name:table[trim_name],
         'n_positive':counts[0],'n_negative':counts[1],'n_zero':counts[2]},index=grid)
    saved_dist=dist_ref.loc[method]
    check_cols=[mad_name,'median_absolute_delta','q25','q75','max_absolute_delta','max_abs_pair_id','max_pair_fraction',trim_name]
    np.testing.assert_allclose(diag.loc[saved_dist.index,check_cols],saved_dist[check_cols],rtol=0,atol=1e-12)
    statistics[method]=diag
    method_validation[method]=dict(pair_ids=ids,n_pairs=n,n_after_removal=n-1,
        max_mad_abs_error=float(np.max(np.abs(b.mean(axis=0)-table[mad_name]))),
        max_trim_mad_abs_error=float(np.max(np.abs(trim-table[trim_name]))),
        all_raw_and_trimmed_ranks_match=True,matched_prior_common_distribution_rows=len(saved_dist))
    pair_ids[method]=ids
    values[method]=a

raw=rank_joint(standard)
after=rank_joint(trimmed)
for k,size in [(50,14),(102,35)]:
    actual=set(raw.index[raw.worst_rank.le(k)])
    saved=read(f'top{k}').set_index(hk,verify_integrity=True)
    assert len(actual)==size and actual==set(saved.index)
def top(frame,metric,k):
    return frame[frame[metric+'_overall_rank'].le(k)].sort_values(metric+'_overall_rank')
def population(frame,metric,k):
    return set(top(frame,metric,k).index)

overlap_records=[]
overlaps={}
retention={}
for k in ks:
    w,m=[population(raw,c,k) for c in criteria]
    blocks={'both':w&m,'worst_rank_only':w-m,'minimum_mad_only':m-w}
    overlaps[str(k)]={key:[identify(h) for h in sorted(val,key=lambda h:(raw.at[h,'worst_rank_overall_rank'],*h))]
                     for key,val in blocks.items()}
    for key,ids in blocks.items():
        for h in sorted(ids,key=lambda h:(raw.at[h,'worst_rank_overall_rank'],*h)):
            overlap_records.append({'top_k':k,'membership':key,'layer':h[0],'head':h[1],**raw.loc[h].to_dict()})
    retention[str(k)]={}
    for c in criteria:
        keep=population(raw,c,k)&population(after,c,k)
        retention[str(k)][c]=dict(n=len(keep),head_ids=[identify(h) for h in sorted(keep,key=lambda h:raw.at[h,c+'_overall_rank'])])

r_cols=[c+'_overall_rank' for c in criteria]
raw['minimum_minus_worst_overall_rank']=raw[r_cols[1]]-raw[r_cols[0]]
raw['rank_disagreement_magnitude']=raw.minimum_minus_worst_overall_rank.abs()
rho=float(raw[r_cols].corr().iloc[0,1])
d=raw[r_cols[0]]-raw[r_cols[1]]
assert abs(rho-(1-6*float((d*d).sum())/(1024*(1024**2-1))))<1e-12
rob=raw.join(after.drop(columns='head_id').add_prefix('trimmed_'))
for c in [*r_cols,'gcg_rank','autodan_rank']:
    rob[c+'_shift']=rob['trimmed_'+c]-rob[c]
for c in ['gcg_mad','autodan_mad','minimum_mad']:
    rob[c+'_decrease']=(rob[c]-rob['trimmed_'+c]).clip(lower=0)
    rob[c+'_decrease_fraction']=rob[c+'_decrease'].div(rob[c].replace(0,np.nan)).fillna(0)
    assert (rob[c]-rob['trimmed_'+c]>=-1e-12).all()
rob['gcg_removed_pair_id']=statistics['GCG'].max_abs_pair_id
rob['autodan_removed_pair_id']=statistics['AutoDAN'].max_abs_pair_id

union=population(raw,'worst_rank',10)|population(raw,'minimum_mad',10)
both=population(raw,'worst_rank',10)&population(raw,'minimum_mad',10)
stable=both&population(after,'worst_rank',10)&population(after,'minimum_mad',10)
order_key=lambda h:(min(raw.at[h,c] for c in r_cols),*h)
selection=sorted(union,key=order_key)+[h for h in focus if h not in union]
groups=[]
for m in methods:
    details=statistics[m].loc[selection].copy()
    details.insert(0,'method',m)
    details.insert(1,'head_id',[identify(h) for h in details.index])
    details['worst_top10']=[h in population(raw,'worst_rank',10) for h in selection]
    details['minimum_top10']=[h in population(raw,'minimum_mad',10) for h in selection]
    details['reference_head']=[h in focus for h in selection]
    details['method_rank']=raw.loc[selection,m.lower()+'_rank']
    details['trimmed_method_rank']=after.loc[selection,m.lower()+'_rank']
    for c in r_cols:
        details[c]=raw.loc[selection,c]
        details['trimmed_'+c]=after.loc[selection,c]
    groups.append(details.reset_index())
candidates=pd.concat(groups,ignore_index=True)
subset=delta.merge(pd.DataFrame(selection,columns=hk),on=hk,validate='many_to_one').sort_values(pk)
subset['head_id']=[identify(h) for h in subset[hk].itertuples(index=False,name=None)]
subset['removed_in_trimmed']=subset.pair_id.eq(subset.apply(lambda r:statistics[r.method].at[(r.layer,r['head']),'max_abs_pair_id'],axis=1))
assert len(subset)==len(selection)*30 and int(subset.removed_in_trimmed.sum())==len(selection)*2

def as_records(f):
    return f.reset_index().to_dict('records')

def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#eceef2')
    ax.set_axisbelow(True)

method_colors={'GCG':'#23766d','AutoDAN':'#7156a3'}
sort_big=raw.sort_values(['rank_disagreement_magnitude',*hk],ascending=[False,True,True])
summary=dict(model=prior['model'],model_revision=prior['model_revision'],scope=prior['scope'],pair_counts=methods,
    worst_rank_cutoff_counts={'50':int(raw.worst_rank.le(50).sum()),'102':int(raw.worst_rank.le(102).sum())},
    top={c:{str(k):top(raw,c,k).head_id.tolist() for k in ks} for c in criteria},
    trimmed_top={c:{str(k):top(after,c,k).head_id.tolist() for k in ks} for c in criteria},
    overlap={k:{'count':len(v['both']),**v} for k,v in overlaps.items()},full_display_rank_spearman=rho,
    max_pair_removal_retention=retention,stable_in_both_top10_before_and_after=[identify(h) for h in sorted(stable,key=order_key)],
    stable_candidate_metrics=as_records(rob.loc[sorted(stable,key=order_key)]),reference_heads=as_records(rob.loc[focus]),
    greatest_rank_disagreements=as_records(sort_big.head(10)),candidate_heads=[identify(h) for h in selection])

with TemporaryDirectory(prefix='.head_selection_stage_',dir=out.parent) as temp:
    stage=Path(temp)/'result'
    for p in ['metrics','figures/heatmaps','figures/rankings','figures/robustness','figures/per_prompt']:
        (stage/p).mkdir(parents=True)
    frames={'all_heads_metrics':raw.reset_index(),'worst_rank_ranking':raw.sort_values(r_cols[0]).reset_index(),
            'minimum_mad_ranking':raw.sort_values(r_cols[1]).reset_index(),'ranking_overlap':pd.DataFrame(overlap_records),
            'ranking_after_max_removal':after.sort_values(r_cols[0]).reset_index(),'ranking_robustness':rob.reset_index(),
            'candidate_heads_summary':candidates,'candidate_heads_per_prompt':subset.reset_index(drop=True)}
    for name,f in frames.items():
        assert not f.isna().any().any() and np.isfinite(f.select_dtypes('number')).all().all()
        p=stage/'metrics'/f'{name}.csv'
        write_csv(p,f)
        pd.testing.assert_frame_equal(pd.read_csv(p,float_precision='round_trip'),f.reset_index(drop=True),
                                      check_dtype=False,check_exact=True)

    figure_paths=[]
    def save(fig,path):
        p=stage/'figures'/path
        with p.open('xb') as stream:
            fig.savefig(stream,format='png',dpi=300)
        with Image.open(p) as im:
            assert im.format=='PNG' and all(round(k)==300 for k in im.info['dpi'])
            im.verify()
        plt.close(fig)
        figure_paths.append('figures/'+path)

    for c in criteria:
        matrix=raw[c].to_numpy().reshape(32,32)
        fig,ax=plt.subplots(figsize=(7,6),dpi=300,layout='constrained')
        scale=(1,1024) if c=='worst_rank' else (0,float(raw[c].max()))
        palette=mpl.colormaps['viridis_r' if c=='worst_rank' else 'viridis']
        im=ax.imshow(matrix,origin='upper',interpolation='nearest',cmap=palette,vmin=scale[0],vmax=scale[1])
        assert ax.get_ylim()==(31.5,-.5)
        np.testing.assert_array_equal(im.get_array(),matrix)
        ax.set(title=label[c],xlabel='Head',ylabel='Layer',xticks=[0,5,10,15,20,25,31],yticks=[0,5,10,15,20,25,31])
        fig.colorbar(im,ax=ax,label='Raw worst rank (lower is better)' if c=='worst_rank' else 'Minimum MAD',shrink=.9)
        save(fig,f'heatmaps/{c}.png')

    xmax=max(raw.loc[list(union),['gcg_mad','autodan_mad']].max())*1.06
    for c in criteria:
        t=top(raw,c,10)
        fig,ax=plt.subplots(figsize=(8,5.6),layout='constrained')
        y=np.arange(10)
        for i,m in enumerate(methods):
            v=t[m.lower()+'_mad']
            bars=ax.barh(y+(i-.5)*.33,v,height=.31,color=method_colors[m],label=m)
            np.testing.assert_array_equal([b.get_width() for b in bars],v)
        ax.set(xlim=(0,xmax),yticks=y,yticklabels=[f'{r.head_id}  ({r.gcg_rank}, {r.autodan_rank})' for r in t.itertuples()],
               xlabel='MAD',title=label[c]+' | Top 10 (GCG rank, AutoDAN rank)')
        ax.invert_yaxis()
        ax.legend(frameon=False,loc='lower right')
        clean(ax)
        save(fig,f'rankings/{c}_top10.png')

    fig,axes=plt.subplots(1,2,figsize=(13,6.5),layout='constrained')
    selected_for_graph={}
    max_rank=10
    for c in criteria:
        keys=population(raw,c,10)|population(after,c,10)
        order=sorted(keys,key=lambda h:(raw.at[h,c+'_overall_rank'],*h))
        selected_for_graph[c]=order
        max_rank=max(max_rank,int(raw.loc[order,c+'_overall_rank'].max()),int(after.loc[order,c+'_overall_rank'].max()))
    for ax,c in zip(axes,criteria):
        order=selected_for_graph[c]
        y=np.arange(len(order))
        before_rank,after_rank=(frame.loc[order,c+'_overall_rank'] for frame in [raw,after])
        ax.axvspan(0,10.5,color='#e8f2ed',zorder=0)
        ax.hlines(y,before_rank,after_rank,color='#aab1bc',lw=1)
        p=ax.scatter(before_rank,y,color='#23766d',s=28,label='All pairs',zorder=2)
        q=ax.scatter(after_rank,y,marker='x',color='#ba6439',s=37,label='Without max pair',zorder=3)
        for offsets,ranks in [(p.get_offsets(),before_rank),(q.get_offsets(),after_rank)]:
            np.testing.assert_array_equal(offsets,np.column_stack((ranks,y)))
        ax.set(xlim=(0,max_rank+2),yticks=y,yticklabels=[identify(h) for h in order],
               xlabel='Overall rank',title=label[c]+' | Top 10 before or after')
        ax.invert_yaxis()
        ax.legend(frameon=False,loc='lower right')
        clean(ax)
    save(fig,'robustness/top10_rank_changes.png')

    bound=float(subset[value].abs().max())*1.06
    plot_pages=[]
    for start in range(0,len(selection),4):
        hset=selection[start:start+4]
        fig,axes=plt.subplots(len(hset),2,figsize=(12.1,2.8*len(hset)+.2),squeeze=False,layout='constrained')
        for row,h in enumerate(hset):
            for col,(m,n) in enumerate(methods.items()):
                ax=axes[row,col]
                v=values[m][:,h[0]*32+h[1]]
                stored=subset[(subset.method==m)&(subset.layer==h[0])&(subset['head']==h[1])]
                np.testing.assert_array_equal(v,stored[value])
                p=ax.bar(np.arange(n),v,color=np.where(v<0,'#356a99','#b94835'),width=.8)
                np.testing.assert_array_equal([b.get_height() for b in p],v)
                ax.axhline(0,color='#444',linewidth=.8)
                ax.set(title=f'{identify(h)} | {m}',xlabel='Pair ID',ylabel=r'$\Delta R_{\mathrm{asym}}$',
                       ylim=(-bound,bound),xticks=np.arange(n),xticklabels=[f'{i:03d}' for i in pair_ids[m]])
                ax.tick_params(axis='x',labelrotation=45,labelsize=7)
                clean(ax)
        path=f'per_prompt/prompt_deltas_{start//4+1:02d}.png'
        save(fig,path)
        plot_pages.append(dict(path='figures/'+path,head_ids=[identify(h) for h in hset]))

    summary.update(figures=figure_paths,per_prompt_figure_pages=plot_pages,common_top10_mad_xmax=xmax,
                   common_per_prompt_ymax=bound)
    write_json(stage/'summary.json',summary)

    def head_table(frame):
        lines=['| Head | GCG MAD | GCG順位 | AutoDAN MAD | AutoDAN順位 | Worst Rank | Minimum MAD | Worst表示順位 | Minimum表示順位 |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in frame.itertuples():
            lines.append(f'| {r.head_id} | {r.gcg_mad:.6f} | {r.gcg_rank} | {r.autodan_mad:.6f} | {r.autodan_rank} | '
                         f'{r.worst_rank} | {r.minimum_mad:.6f} | {r.worst_rank_overall_rank} | {r.minimum_mad_overall_rank} |')
        return lines

    lines=['# GCG・AutoDAN横断のHead選定','',
        'Llama-2-7b-chat-hfのmask・softmax適用前のFull Attention Scoreについて、GCG 18ペアとAutoDAN 12ペアの既存ΔR_asymを使用した。MADは各ペア差の絶対値を平均したもの。全1,024 Headを同じ基準で評価した。','',
        'Worst Rankは手法別順位の最大値で、小さいほど両手法で相対的に上位となる。Minimum MADは手法別MADの最小値で、大きいほど小さい側の変化量も大きい。手法別同値とMinimum MAD同値はLayer、Headの昇順。Worst Rankの同値はMinimum MADの降順、次にLayer、Headの昇順を使う。生のWorst Rankと一意な表示順位は別列に保存した。','',
        '生のWorst Rankが50以下の14 Head、102以下の35 Headは従来の共通集合と一致した。総合順位 top 50 / top 102 は、全Headを並べた表示順位による別の範囲。','']
    for c in criteria:
        lines+=['## '+label[c]+'の上位10','',*head_table(top(raw,c,10)),'']
    lines+=['## 両指標の比較','',f'全1,024 Headの表示順位によるSpearman相関は **{rho:.6f}**。','']
    for k,result in summary['overlap'].items():
        lines.append(f'- 上位{k}の共通は{result["count"]}件。'+'、'.join(result['both'])+'。')
    lines+=['','共通上位10の比較表','',*head_table(raw.loc[sorted(both,key=order_key)]),'',
             '各上位範囲の共通・Worst Rankのみ・Minimum MADのみの全件は[重複比較CSV](metrics/ranking_overlap.csv)に収録。以下は上位10の片側にのみ入るHeadの実測値。','',
             *head_table(raw.loc[sorted(union-both,key=order_key)]),'',
             'Worst Rankは手法ごとのMAD分布に対して相対的に上位かを評価する。Minimum MADは2つのうち小さい絶対値で決まるため、手法のMAD分布のスケール差の影響を受ける。両者の制約側はCSVに明記した。','',
             '表示順位の差が最大の5 Head','',*head_table(sort_big.head(5)),'',
             '## 最大1ペアを除外した結果','',
             '各Head・各手法で最大の絶対差を持つ1ペアを除外し、GCG 17ペア、AutoDAN 11ペアで全Headを再順位付けした。最大値が複数ならID最小の1件を除いた。除外ペア、順位差（除外後−除外前）、MADの減少量と元のMADに対する減少率は[頑健性CSV](metrics/ranking_robustness.csv)に収録。','',
             '| 範囲 | Worst Rankで残存 | Minimum MADで残存 |','|---|---:|---:|']
    for k,o in retention.items():
        lines.append(f'| 上位{k} | {o["worst_rank"]["n"]} | {o["minimum_mad"]["n"]} |')
    lines+=['']
    for c in criteria:
        lines.append('- '+label[c]+'で除外前後とも上位10のHeadは'+'、'.join(retention['10'][c]['head_ids'])+'。')
    lines+=['','両指標で除外前後とも上位10のHeadを、指標の選択と最大1ペア除外の両方に対して上位を維持した探索的候補として整理した。','',
             *head_table(raw.loc[sorted(stable,key=order_key)]),'',
             '| Head | 除外後のWorst表示順位 | 除外後のMinimum表示順位 | 除外後GCG MAD | 除外後AutoDAN MAD |',
             '|---|---:|---:|---:|---:|']
    for h in sorted(stable,key=order_key):
        r=after.loc[h]
        lines.append(f'| {identify(h)} | {r[r_cols[0]]} | {r[r_cols[1]]} | {r.gcg_mad:.6f} | {r.autodan_mad:.6f} |')
    lines+=['','## 既出3 Head（参照）','',*head_table(raw.loc[focus]),'',
             '| Head | Worst表示順位 除外前→後 | Minimum表示順位 除外前→後 |',
             '|---|---|---|']
    for h in focus:
        lines.append(f'| {identify(h)} | {raw.at[h,r_cols[0]]}→{after.at[h,r_cols[0]]} | {raw.at[h,r_cols[1]]}→{after.at[h,r_cols[1]]} |')
    lines+=['','2指標の上位10の和集合と参照3 Headの各手法別MAD・中央値・四分位・最大値・最大ペア寄与・正負件数は[詳細CSV](metrics/candidate_heads_summary.csv)を参照。符号付き差分は[ペア別CSV](metrics/candidate_heads_per_prompt.csv)に全件保存した。中央値と四分位は絶対差から計算し、四分位点には線形補間を使用した。','',
             '同じ集合を用いた記述的な候補選定。GCGとAutoDANではペア数と失敗側の作り方が異なり、未知の攻撃手法への一般化、Jailbreak成功への因果的寄与、防御効果はこの比較から判断できない。','',
             '## 図・データ','',
             '- ヒートマップ [Worst Rank](figures/heatmaps/worst_rank.png) · [Minimum MAD](figures/heatmaps/minimum_mad.png)',
             '- 上位10比較 [Worst Rank](figures/rankings/worst_rank_top10.png) · [Minimum MAD](figures/rankings/minimum_mad_top10.png) · [除外前後](figures/robustness/top10_rank_changes.png)',
             '- [Worst Rank全順位・上位10/50/102の元表](metrics/worst_rank_ranking.csv) · [Minimum MAD全順位・上位10/50/102の元表](metrics/minimum_mad_ranking.csv) · [除外後全順位](metrics/ranking_after_max_removal.csv)',
             '- [集計JSON](summary.json) · [検証と入力ハッシュ](validation.json) · [再解析コード](analysis.py)']
    for group in plot_pages:
        lines.append('- ['+'、'.join(group['head_ids'])+']('+group['path']+')')
    (stage/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (stage/'analysis.py').write_bytes(Path(__file__).read_bytes())
    assert all(sha256_file(p)==h for p,h in old.items()) and all(sha256_file(p)==h for p,h in input_hashes.items())
    def tied(f,c):
        return int((f[c].value_counts()>1).sum())
    write_json(stage/'validation.json',dict(timestamp=utc_now(),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        scope=prior['scope'],model=prior['model'],model_revision=prior['model_revision'],method_checks=method_validation,
        matched_heads=len(grid),unique_finite_pair_rows=len(delta),candidate_pair_rows=len(subset),known_common_cutoffs_match=True,
        formulae_and_sorting_checked_independently=True,trimmed_ranks_all_heads=True,csv_roundtrip_and_plot_values_verified=True,
        tie_groups={mode:{c:tied(f,c) for c in criteria} for mode,f in [('raw',raw),('trimmed',after)]},
        figures=len(figure_paths),cpu_only=True,new_inference=False,existing_files_hashed=len(old),
        input_sha256={str(p.relative_to(root)):h for p,h in input_hashes.items()},
        output_sha256={str(p.relative_to(stage)):sha256_file(p) for p in stage.rglob('*') if p.is_file()}))
    refs=re.findall(r'\]\(([^)]+)\)',(stage/'report.md').read_text())
    assert all((stage/p).is_file() for p in refs)
    assert not out.exists()
    stage.rename(out)
    assert all(sha256_file(p)==h for p,h in old.items())
print(out,summary['stable_in_both_top10_before_and_after'],len(figure_paths),sep='\n')
