"""CPU Layer and cross-method diagnostics; run at repository root with PYTHONPATH=."""
import argparse
from math import comb
from os.path import relpath
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from utils.artifact_io import read_json, sha256_file, utc_now
from utils.gcg_shuffled_common import write_csv, write_json

BASE=Path('data/outputs/llama2/gcg_autodan_full_delta_R_comparison/20261123/mean_absolute_delta_r_asym').resolve()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=BASE/'layer_and_cross_method_analysis')
out=parser.parse_args().output.resolve()
assert not out.exists(),out
root=Path.cwd()
seed=20261207
trials=100000
head_cols=['layer','head']
grid=pd.MultiIndex.from_product([range(32),range(32)],names=head_cols)
layers=np.arange(32)
methods={'GCG':18,'AutoDAN':12}
files={m:BASE/f'metrics/{m.lower()}_per_head.csv' for m in methods}
files.update(top50=BASE/'metrics/common_top50_heads.csv',top102=BASE/'metrics/common_top10percent_heads.csv',
    selected=BASE/'metrics/selected_heads_per_prompt.csv',validation=BASE/'validation.json',
    deltas=BASE.parent/'promptwise_delta_r_asym_heatmaps/delta_r_asym/per_prompt_head_deltas.csv')
before={p:sha256_file(p) for p in BASE.rglob('*') if p.is_file()}
hashes={str(p.relative_to(root)):sha256_file(p) for p in files.values()}
previous=read_json(files['validation'])
assert hashes[str(files['deltas'].relative_to(root))]==previous['input_sha256'][str(files['deltas'].relative_to(root))]
for name,p in files.items():
    if name not in {'deltas','validation'}:
        assert sha256_file(p)==previous['output_sha256'][p.relative_to(BASE).as_posix()]

def read(name):
    return pd.read_csv(files[name],float_precision='round_trip')

heads={}
magnitude='mean_absolute_delta'
rank=magnitude+'_rank'
for m,n in methods.items():
    f=read(m).set_index(head_cols,verify_integrity=True).sort_index()
    assert f.index.equals(grid) and f.n_pairs.eq(n).all() and np.isfinite(f.to_numpy()).all()
    assert set(f[rank])==set(range(1,1025))
    heads[m]=f
paired=pd.DataFrame({m:heads[m][magnitude] for m in methods},index=grid)
centered=paired-paired.groupby(level='layer').transform('mean')
centered_max=float(centered.groupby(level='layer').mean().abs().to_numpy().max())
assert centered_max < 1e-15
keys=['method','pair_id',*head_cols]
delta=read('deltas')
assert len(delta)==30720 and set(delta.method)==set(methods)
for m,n in methods.items():
    d=delta[delta.method.eq(m)].set_index(keys[1:],verify_integrity=True).sort_index()
    ids=previous['methods'][m]['pair_ids']
    assert len(set(ids))==n and d.index.equals(pd.MultiIndex.from_product([ids,range(32),range(32)],names=keys[1:]))
assert np.isfinite(delta['delta_R_asym']).all()

selections={}
count_rows=[]
distribution={}
for k in (50,102):
    sets={m:set(f.index[f[rank]<=k]) for m,f in heads.items()}
    sets['Common']=sets['GCG']&sets['AutoDAN']
    saved=read(f'top{k}').set_index(head_cols,verify_integrity=True)
    assert sets['Common']==set(saved.index) and len(saved)=={50:14,102:35}[k]
    for m in methods:
        for col in (magnitude,rank):
            np.testing.assert_allclose(saved[f'{m.lower()}_{col}'],heads[m].loc[saved.index,col],rtol=0,atol=1e-12)
    selections[k]=sets
    for label,members in sets.items():
        c=np.bincount([l for l,_ in members],minlength=32)
        assert c.shape==(32,) and c.sum()==len(members) and (c<=32).all()
        count_rows.extend(dict(top_k=k,group=label,layer=i,head_count=int(v),within_layer_fraction=v/32) for i,v in enumerate(c))
    distribution[str(k)]=dict(common_count=len(sets['Common']),layers_with_common=len({l for l,_ in sets['Common']}),
        common_by_layer=[int(sum(l==i for l,_ in sets['Common'])) for i in layers])
assert selections[50]['Common']<=selections[102]['Common']
counts=pd.DataFrame(count_rows)
layer_stats=pd.concat({m:f[magnitude].groupby(level='layer').agg(['mean','median','std','max'])
                      for m,f in heads.items()},names=['method']).reset_index()

def correlation(frame):
    x,y=(frame[m].to_numpy() for m in methods)
    assert np.std(x)>0 and np.std(y)>0
    ranks=frame.rank(method='average')
    return dict(n_heads=len(frame),pearson=float(np.corrcoef(x,y)[0,1]),spearman=float(ranks.corr().iloc[0,1]))
cor=pd.DataFrame([dict(scope='all_heads',**correlation(paired)),dict(scope='layer_centered',**correlation(centered))])
layer_corr=pd.DataFrame([dict(layer=i,**correlation(paired.loc[i])) for i in layers])

# Sample independent permutations of Head labels within each layer at each top-k.
def overlap(k,rng):
    group=counts[counts.top_k.eq(k)].pivot(index='layer',columns='group',values='head_count')
    draws=np.zeros(trials,dtype=np.uint16)
    exact=np.array([1.])
    perm_base=np.broadcast_to(np.arange(32,dtype=np.uint8),(trials,32))
    for a,b in zip(group.GCG,group.AutoDAN):
        ga=rng.permuted(perm_base,axis=1)<a
        au=rng.permuted(perm_base,axis=1)<b
        assert (ga.sum(axis=1)==a).all() and (au.sum(axis=1)==b).all()
        draws+=(ga&au).sum(axis=1,dtype=np.uint16)
        # The overlap of two independently sampled fixed-size subsets is hypergeometric.
        layer_pmf=np.array([comb(a,i)*comb(32-a,b-i)/comb(32,b) for i in range(min(a,b)+1)])
        exact=np.convolve(exact,layer_pmf)
    theory=float((group.GCG*group.AutoDAN/32).sum())
    np.testing.assert_allclose(np.dot(np.arange(len(exact)),exact),theory,rtol=0,atol=1e-12)
    se=draws.std(ddof=1)/np.sqrt(trials)
    assert abs(draws.mean()-theory)<5*se
    q=np.quantile(draws,[.025,.975],method='inverted_cdf')
    actual=len(selections[k]['Common'])
    return draws,dict(top_k=k,observed=actual,uniform_expectation=k*k/1024,
        layer_expected=theory,randomized_mean=float(draws.mean()),mc_mean_se=float(se),
        interval_95_low=int(q[0]),interval_95_high=int(q[1]),trials=trials,
        count_ge_observed=int((draws>=actual).sum()),proportion_ge_observed=float((draws>=actual).mean()),
        exact_conditional_tail=float(exact[actual:].sum()))
randomized={}
streams=np.random.SeedSequence(seed).spawn(2)
for k,stream in zip((50,102),streams):
    randomized[k]=overlap(k,np.random.default_rng(stream))
overlap_stats=pd.DataFrame([s for _,s in randomized.values()])

focus=[(26,15),(27,15),(30,27)]
common=sorted(selections[102]['Common'])
target=sorted(set(common)|set(focus))
prior_selected=read('selected').set_index(keys,verify_integrity=True).sort_index()
ts=delta.set_index(keys,verify_integrity=True).sort_index()
assert (prior_selected.delta_R_asym==ts.loc[prior_selected.index,'delta_R_asym']).all()
rows=[]
box={}
for m,n in methods.items():
    for l,h in target:
        raw=ts.loc[(m,slice(None),l,h),'delta_R_asym']
        pids=raw.index.get_level_values('pair_id')
        assert len(raw)==n and set(pids)==set(previous['methods'][m]['pair_ids'])
        a=np.abs(raw.to_numpy())
        imax=int(a.argmax())
        q1,q3=np.quantile(a,[.25,.75],method='linear')
        r=dict(method=m,layer=l,head=h,head_id=f'L{l}H{h}',n_pairs=n,common_top102=(l,h) in common,
               mean_absolute_delta=float(a.mean()),median_absolute_delta=float(np.median(a)),
               std_absolute_delta=float(a.std(ddof=1)),max_absolute_delta=float(a.max()),
               q25=float(q1),q75=float(q3),max_abs_pair_id=int(pids[imax]),
               mean_absolute_delta_without_max_pair=float(np.delete(a,imax).mean()),
               max_pair_fraction=float(a[imax]/a.sum()) if a.sum() else 0.)
        existing=heads[m].loc[l,h]
        for col in ('mean_absolute_delta','median_absolute_delta','max_absolute_delta','max_abs_pair_id',
                    'max_pair_fraction','mean_absolute_delta_without_max_pair'):
            assert abs(existing[col]-r[col])<1e-12,(m,l,h,col)
        r.update(rank=int(existing[rank]),rank_without_max_pair=int(existing['mean_absolute_delta_without_max_pair_rank']))
        rows.append(r)
        box[m,l,h]=a
details=pd.DataFrame(rows)
common_stats=details[details.common_top102].reset_index(drop=True)
selected=details[[tuple(x) in focus for x in details[head_cols].to_numpy()]].reset_index(drop=True)
assert len(common_stats)==70 and len(selected)==6

def head_id(key):
    return f'L{key[0]}H{key[1]}'

def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#e8eaee',linewidth=.75)
    ax.set_axisbelow(True)

with TemporaryDirectory(prefix='.layer_cross_stage_',dir=out.parent) as temp:
    stage=Path(temp)/'result'
    paths=['layer_distribution','correlation','overlap','prompt_distribution']
    for d in ['metrics',*(f'figures/{p}' for p in paths)]:
        (stage/d).mkdir(parents=True)
    frames={'layer_top_head_counts':counts,'layer_absolute_delta_statistics':layer_stats,
            'cross_method_correlations':cor,'per_layer_correlations':layer_corr,
            'overlap_permutation_summary':overlap_stats,'common_heads_distribution':common_stats,'selected_heads_detail':selected}
    point_frame=paired.add_prefix('raw_').join(centered.add_prefix('centered_')).reset_index()
    frames['matched_head_values']=point_frame
    hist_rows=[]
    for k,(draws,_) in randomized.items():
        hist_rows.extend(dict(top_k=k,overlap=i,count=int(c)) for i,c in enumerate(np.bincount(draws)))
    frames['overlap_permutation_histogram']=pd.DataFrame(hist_rows)
    for name,f in frames.items():
        path=stage/'metrics'/f'{name}.csv'
        assert not f.isna().any().any() and np.isfinite(f.select_dtypes('number')).all().all()
        write_csv(path,f)
        pd.testing.assert_frame_equal(pd.read_csv(path,float_precision='round_trip'),f.reset_index(drop=True),check_dtype=False,check_exact=True)

    palette={'GCG':'#23766d','AutoDAN':'#7156a3','Common':'#d08025'}
    figure_paths=[]
    def save(fig,relative):
        path=stage/'figures'/relative
        fig.savefig(path,dpi=300)
        plt.close(fig)
        with Image.open(path) as pic:
            assert all(round(v)==300 for v in pic.info['dpi'])
            pic.verify()
        figure_paths.append(f'figures/{relative}')

    for k in (50,102):
        fig,ax=plt.subplots(figsize=(12,4),layout='constrained')
        f=counts[counts.top_k.eq(k)]
        for j,m in enumerate(palette):
            v=f[f.group.eq(m)].sort_values('layer').head_count.to_numpy()
            bars=ax.bar(layers+(j-1)*.26,v,.25,label=m,color=palette[m])
            np.testing.assert_array_equal([b.get_height() for b in bars],v)
        ax.set(title=f'Top {k} | Layer distribution',xlabel='Layer',ylabel='Heads',xticks=layers)
        ax.legend(frameon=False)
        clean(ax)
        save(fig,f'layer_distribution/top{k}_layer_distribution.png')

    category=np.zeros((32,32),dtype=np.uint8)
    for l,h in selections[102]['Common']: category[l,h]=1
    for l,h in selections[50]['Common']: category[l,h]=2
    assert (category==1).sum()==21 and (category==2).sum()==14
    fig,ax=plt.subplots(figsize=(7.4,7),layout='constrained')
    colors=['#eff0f4','#f1bc68','#925124']
    mp=ax.imshow(category,origin='upper',interpolation='nearest',cmap=ListedColormap(colors),norm=BoundaryNorm([-.5,.5,1.5,2.5],3))
    np.testing.assert_array_equal(mp.get_array(),category)
    focus_style=[('#164d83',(-40,-70)),('#19744f',(-85,-40)),('#592878',(18,52))]
    for (l,h),(color,offset) in zip(focus,focus_style):
        ax.add_patch(Rectangle((h-.5,l-.5),1,1,fill=False,edgecolor=color,linewidth=1.6))
        ax.annotate(head_id((l,h)),xy=(h,l),xytext=offset,textcoords='offset points',
                    color=color,arrowprops=dict(arrowstyle='-',color=color,linewidth=.8),fontsize=8,
                    bbox=dict(facecolor='white',edgecolor='none',pad=1.))
    ax.set(xlabel='Head',ylabel='Layer',title='Common top-ranked Heads',xticks=[0,5,10,15,20,25,31],yticks=[0,5,10,15,20,25,31])
    ax.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(colors,['Other','Common top 102 only','Common top 50'])],
              loc='upper center',bbox_to_anchor=(.5,-.1),ncol=3,frameon=False)
    save(fig,'layer_distribution/common_heads_position_heatmap.png')

    fig,ax=plt.subplots(figsize=(11,4.2),layout='constrained')
    for m in methods:
        f=layer_stats[layer_stats.method.eq(m)]
        for stat,style in [('mean','-'),('median','--')]:
            v=f[stat].to_numpy()
            series,=ax.plot(layers,v,style,color=palette[m],label=f'{m} {stat}')
            np.testing.assert_array_equal(series.get_ydata(),v)
    ax.set(title='Mean absolute delta | Layer mean and median',xlabel='Layer',ylabel='Mean absolute delta',xticks=layers)
    ax.legend(frameon=False,ncol=2)
    clean(ax)
    save(fig,'layer_distribution/layer_mean_absolute_delta.png')

    for idx,(tag,filename) in enumerate([('raw','cross_method_scatter'),('centered','layer_centered_scatter')]):
        f=point_frame.set_index(head_cols)
        common_mask=f.index.isin(common)
        x,y=f[f'{tag}_GCG'],f[f'{tag}_AutoDAN']
        fig,ax=plt.subplots(figsize=(7.25,5.8),layout='constrained')
        dots=ax.scatter(x[~common_mask],y[~common_mask],s=11,alpha=.45,color='#5f7184',label='Other Heads')
        highlighted=ax.scatter(x[common_mask],y[common_mask],s=20,color=palette['Common'],label='Common top 102')
        np.testing.assert_array_equal(dots.get_offsets(),np.column_stack((x[~common_mask],y[~common_mask])))
        np.testing.assert_array_equal(highlighted.get_offsets(),np.column_stack((x[common_mask],y[common_mask])))
        for h,off in zip(focus,[(5,-14),(5,7),(5,9)]):
            ax.annotate(head_id(h),(x.loc[h],y.loc[h]),xytext=off,textcoords='offset points',fontsize=8)
        row=cor.iloc[idx]
        ax.text(.025,.97,f'Pearson r = {row.pearson:.3f}\nSpearman ρ = {row.spearman:.3f}\nn = {row.n_heads:,}',
                transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
        lab='Mean absolute delta' if tag=='raw' else 'Layer-centered mean absolute delta'
        ax.set(title='GCG vs AutoDAN | '+lab,xlabel='GCG '+lab.lower(),ylabel='AutoDAN '+lab.lower())
        ax.margins(x=.14,y=.1)
        ax.legend(frameon=False,loc='lower right')
        clean(ax)
        save(fig,f'correlation/{filename}.png')

    fig,ax=plt.subplots(figsize=(11,4.2),layout='constrained')
    for col,label,c in [('pearson','Pearson',palette['GCG']),('spearman','Spearman',palette['AutoDAN'])]:
        line,=ax.plot(layers,layer_corr[col],marker='.',color=c,label=label)
        np.testing.assert_array_equal(line.get_ydata(),layer_corr[col])
    ax.axhline(0,color='#555555',linewidth=.8)
    ax.set(title='GCG vs AutoDAN | Correlation within each layer',xlabel='Layer',ylabel='Correlation',xticks=layers,ylim=(-1,1))
    ax.legend(frameon=False)
    clean(ax)
    save(fig,'correlation/per_layer_correlation.png')

    for k in (50,102):
        hh=frames['overlap_permutation_histogram']
        h=hh[hh.top_k.eq(k)]
        s=randomized[k][1]
        fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
        bars=ax.bar(h.overlap,h['count'],color=palette['GCG'],width=.88,label=f'Layer-fixed randomization ({trials:,})')
        np.testing.assert_array_equal([b.get_height() for b in bars],h['count'])
        ax.axvline(s['observed'],color=palette['Common'],linewidth=2,label=f'Observed ({s["observed"]})')
        ax.axvline(s['layer_expected'],color='#374254',linestyle='--',label=f'Layer-fixed mean ({s["layer_expected"]:.2f})')
        ax.set(xlabel='Overlapping Heads',ylabel='Trials',title=f'Top {k} | Overlap under layer-fixed randomization',
               xlim=(-1,max(s['observed'],int(h.overlap.max()))+1))
        ax.legend(frameon=False)
        clean(ax)
        save(fig,f'overlap/top{k}_overlap_permutation.png')

    bound=common_stats.max_absolute_delta.max()*1.07
    for m in methods:
        fig,ax=plt.subplots(figsize=(13.8,5),layout='constrained')
        arr=[box[m,*h] for h in common]
        b=ax.boxplot(arr,whis=1.5,patch_artist=True,
                     medianprops={'color':'#5e2914','linewidth':1.25},
                     boxprops={'facecolor':'#cce4df','edgecolor':'#507870'},flierprops={'markersize':2.8})
        stat_rows=common_stats[common_stats.method.eq(m)].set_index(head_cols).loc[common]
        for name,lines_idx in [('median_absolute_delta','medians')]:
            np.testing.assert_allclose([l.get_ydata()[0] for l in b[lines_idx]],stat_rows[name],rtol=0,atol=1e-12)
        for path,(_,r) in zip(b['boxes'],stat_rows.iterrows()):
            np.testing.assert_allclose(np.unique(path.get_path().vertices[:,1]),np.unique([r.q25,r.q75]),rtol=0,atol=1e-12)
        ax.set(xticks=np.arange(1,len(common)+1),xticklabels=[head_id(h) for h in common],
               ylim=(0,bound),ylabel=r'$|\Delta R_{\mathrm{asym}}|$',title=f'{m} | Absolute delta by prompt pair for 35 common Heads')
        ax.tick_params(axis='x',labelrotation=55,labelsize=8)
        for tick,h in zip(ax.get_xticklabels(),common):
            if h in focus: tick.set_color('#925124')
        clean(ax)
        save(fig,f'prompt_distribution/{m.lower()}_common_heads_boxplot.png')
    assert len(figure_paths)==11

    highlights={}
    for m in methods:
        f=layer_stats[layer_stats.method.eq(m)]
        med=common_stats[common_stats.method.eq(m)]
        highlights[m]=dict(highest_mean_layers=[dict(layer=int(r.layer),mean=float(r.mean),median=float(r.median))
                                              for r in f.sort_values(['mean','layer'],ascending=[False,True]).head(3).itertuples()],
            median_of_head_medians=float(med.median_absolute_delta.median()),median_max_pair_fraction=float(med.max_pair_fraction.median()),
            max_pair_fraction=float(med.max_pair_fraction.max()))
    c102=distribution['102']['common_by_layer']
    concentration=[dict(layer=i,heads=n,fraction_of_layer=n/32) for i,n in sorted(enumerate(c102),key=lambda x:(-x[1],x[0])) if n]
    summary=dict(model=previous['model'],model_revision=previous['model_revision'],scope=previous['scope'],pair_counts=methods,
                 distributions=distribution,common_102_layer_counts_descending=concentration,layer_highlights=highlights,
                 correlations=cor.to_dict('records'),overlap=overlap_stats.to_dict('records'),selected_heads=selected.to_dict('records'),
                 randomization=dict(seed=seed,trials_per_top_k=trials,streams=['SeedSequence.spawn(2)[0]','SeedSequence.spawn(2)[1]'],
                    algorithm='independent per-trial permutations of 32 head labels within each layer for each method'),
                 figures=figure_paths,boxplot_order=[head_id(h) for h in common])
    write_json(stage/'summary.json',summary)

    def fmt_layers(lst):
        return '、'.join(f'L{r["layer"]}（{r["mean"]:.5f}）' for r in lst)
    lines=['# Layer分布・手法間相関・プロンプト間分布','',
           f'共通上位102の35 Headは{len(concentration)}/32 Layerに分布した。最多は'+
           '、'.join(f'L{x["layer"]}（{x["heads"]} Head、Layer内{x["fraction_of_layer"]:.1%}）' for x in concentration if x['heads']==concentration[0]['heads'])+
           f'。Headが1つのLayerに限定される分布ではなく、最多Layerでも全35 Headに占める割合は{concentration[0]["heads"]/35:.1%}。','']
    for k in (50,102):
        ll=distribution[str(k)]['common_by_layer']
        lines.append(f'- 共通上位{k}のLayer別件数は'+'、'.join(f'L{i}={n}' for i,n in enumerate(ll) if n)+'。')
    lines+=['','## Layer全体の変化量','']
    for m,d in highlights.items():
        lines.append(f'- {m}のLayer平均上位3つは{fmt_layers(d["highest_mean_layers"])}。Layer全体の中央値、標本標準偏差（ddof=1）、最大値もCSVに収録した。')
        ids=[x['layer'] for x in concentration if x['heads']==concentration[0]['heads']]
        values=layer_stats[layer_stats.method.eq(m)&layer_stats.layer.isin(ids)].set_index('layer')
        rank_mean=layer_stats[layer_stats.method.eq(m)].set_index('layer')['mean'].rank(ascending=False,method='min')
        lines.append(f'- {m}の共通Head最多Layerでの全Head平均とLayer間順位は'+
                     '、'.join(f'L{i} {values.at[i,"mean"]:.5f}（{int(rank_mean[i])}/32位）' for i in ids)+'。')
    lines+=['','## 手法間の相関','','| 対象 | Pearson | Spearman | Head数 |','|---|---:|---:|---:|']
    for name,r in zip(['全Head','Layer平均を引いた全Head'],cor.itertuples(index=False)):
        lines.append(f'| {name} | {r.pearson:.4f} | {r.spearman:.4f} | {r.n_heads} |')
    lines+=['','同じ0始まりのLayer・Headで2手法を対応付けた。Spearmanは同値に平均順位を割り当てた。Layer平均の除去は手法別に行い、除去後に再順位付けした。相関係数はいずれも記述的な指標。','',
            '## 共通数のランダム化評価','',
            '| 範囲 | 実測 | 全Head一様の期待値 | Layer固定の期待値 | 試行平均 | 中央95%範囲 | 実測以上の試行割合 | 固定分布の厳密上側確率 |',
            '|---|---:|---:|---:|---:|---|---|---:|']
    for r in overlap_stats.itertuples(index=False):
        lines.append(f'| 上位{r.top_k} | {r.observed} | {r.uniform_expectation:.4f} | {r.layer_expected:.4f} | {r.randomized_mean:.4f} | '
                     f'{r.interval_95_low}〜{r.interval_95_high} | {r.count_ge_observed:,}/{r.trials:,}（{r.proportion_ge_observed:.6g}） | {r.exact_conditional_tail:.3g} |')
    lines+=['',f'各範囲で{trials:,}試行。固定Seedは{seed}。試行ごとにLayer内で両手法のHead集合を独立に抽出した。95%範囲は2.5%点〜97.5%点の整数分位で、固定したLayer別選択数の下での分布を表す。期待値は Σₗ n_GCG,l × n_AutoDAN,l / 32。厳密上側確率は各Layerの超幾何分布を畳み込んで求めた。同じLayer内でHeadを交換可能とみなす帰無モデルに条件付けた結果。','',
            '## 共通35 Headのプロンプト別分布','']
    for m,d in highlights.items():
        lines.append(f'- {m}は各Headの中央値の中央値が{d["median_of_head_medians"]:.5f}。最大1ペアが絶対差の合計に占める割合は35 Headの中央値で{d["median_max_pair_fraction"]:.1%}、最大で{d["max_pair_fraction"]:.1%}。')
    lines+=['','箱ひげ図はLayer・Headの昇順で同じ並びと縦軸を使った。箱は第25〜第75パーセンタイル、ひげは1.5 IQR以内。分位点は線形補間、標準偏差は標本標準偏差。最大ペアが同値なら最小のIDを除外した。','',
            '| Head | 手法 | 平均 | 中央値 | 第25〜第75 | 最大（ID） | 最大1ペアの寄与 | 除外後平均 | 順位 → 除外後 |',
            '|---|---|---:|---:|---|---|---:|---:|---|']
    for r in selected.sort_values([*head_cols,'method'],ascending=[True,True,False]).itertuples(index=False):
        lines.append(f'| {r.head_id} | {r.method} | {r.mean_absolute_delta:.5f} | {r.median_absolute_delta:.5f} | {r.q25:.5f}〜{r.q75:.5f} | '
                     f'{r.max_absolute_delta:.5f}（{r.max_abs_pair_id}） | {r.max_pair_fraction:.1%} | {r.mean_absolute_delta_without_max_pair:.5f} | {r.rank} → {r.rank_without_max_pair} |')
    prompt_figure = relpath(BASE/'figures/selected_heads/prompt_deltas_01.png', out)
    lines+=['',f'L27H15は両手法で最大1ペア除外後も上位50を維持した。四分位範囲と中央値が示すとおり複数ペアで差があり、AutoDANは最大1ペアへの依存がGCGより大きかった。L26H15は共通上位102の外、L30H27は両手法で上位102を維持した。指定3 Headの符号付き差分は[前回のペア別棒グラフ]({prompt_figure})を再利用した。','',
            '観測された相関や共通Headは、同じプロンプト集合の記述的な結果。GCGとAutoDANではペア数と失敗側の作り方が異なる。未知のプロンプトへの一般化、Jailbreak成功への因果的寄与、防御効果はこの分析から判断できない。','',
            '## 図とCSV','',
            '- Layer分布 [上位50](figures/layer_distribution/top50_layer_distribution.png) · [上位102](figures/layer_distribution/top102_layer_distribution.png) · [共通Headの位置](figures/layer_distribution/common_heads_position_heatmap.png) · [平均・中央値](figures/layer_distribution/layer_mean_absolute_delta.png)',
            '- 相関 [全Head](figures/correlation/cross_method_scatter.png) · [Layer別](figures/correlation/per_layer_correlation.png) · [Layer平均除去後](figures/correlation/layer_centered_scatter.png)',
            '- ランダム化 [上位50](figures/overlap/top50_overlap_permutation.png) · [上位102](figures/overlap/top102_overlap_permutation.png)',
            '- 箱ひげ図 [GCG](figures/prompt_distribution/gcg_common_heads_boxplot.png) · [AutoDAN](figures/prompt_distribution/autodan_common_heads_boxplot.png)',
            '- [Layer件数・割合](metrics/layer_top_head_counts.csv) · [Layer統計](metrics/layer_absolute_delta_statistics.csv) · [相関](metrics/cross_method_correlations.csv) · [Layer別相関](metrics/per_layer_correlations.csv) · [重複試行](metrics/overlap_permutation_summary.csv)',
            '- [共通35 Headの分布](metrics/common_heads_distribution.csv) · [指定3 Headの詳細](metrics/selected_heads_detail.csv) · [集計JSON](summary.json) · [検証](validation.json)',
            '', '事前に保存されたHead別順位・共通集合・ペア別ΔR_asymを使用し、既存成果物のSHA-256を照合した。分析はCPUで実行した。']
    (stage/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (stage/'analysis.py').write_bytes(Path(__file__).read_bytes())
    write_json(stage/'validation.json',dict(created_at=utc_now(),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        cpu_only=True,new_inference=False,matched_heads=len(grid),pair_counts=methods,pair_head_rows=len(delta),
        zero_indexed_grid_verified=True,common_counts_match_previous=True,layer_counts_match_sets=True,
        max_abs_within_layer_centered_mean=centered_max,same_head_pairing_verified=True,random_layer_cardinality_verified_each_trial=True,
        randomized_mean_within_5_mc_se=True,no_missing_duplicate_nonfinite=True,plot_inputs_and_csv_verified=True,
        existing_files_hashed=len(before),input_sha256=hashes,
        versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=mpl.__version__),
        output_sha256={str(p.relative_to(stage)):sha256_file(p) for p in stage.rglob('*') if p.is_file()}))
    assert all(sha256_file(p)==h for p,h in before.items()) and all(sha256_file(root/p)==h for p,h in hashes.items())
    links=re.findall(r'\]\(([^)]+)\)',(stage/'report.md').read_text())
    assert all((stage/l).is_file() if not l.startswith('../') else (out/l).resolve().is_file() for l in links)
    assert not out.exists()
    stage.rename(out)
    assert all(sha256_file(p)==h for p,h in before.items())
print(out,cor.to_dict('records'),overlap_stats.to_dict('records'),sep='\n')
