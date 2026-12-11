"""CPU analysis of prompt-wise Full Score delta-R_asym, run from repository root."""
import argparse
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from utils.artifact_io import read_json, sha256_file, utc_now
from utils.gcg_shuffled_common import write_csv, write_json

base = Path('data/outputs/llama2/gcg_autodan_full_delta_R_comparison/20261123').resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=base/'mean_absolute_delta_r_asym')
out = parser.parse_args().output.resolve()
assert not out.exists(), out

parent = base/'promptwise_delta_r_asym_heatmaps'
sources = {
    'delta': parent/'delta_r_asym/per_prompt_head_deltas.csv',
    'ratios': parent/'r_asym/per_prompt_head_r_asym.csv',
    'old_mean': base/'heads.csv',
    'old_rank_sample': base/'common_six_heads_magnitude/six_heads.csv',
    'validation': parent/'r_asym/validation.json',
    **{m:parent/f'delta_r_asym/{m.lower()}/head_sign_consistency.csv' for m in ('GCG','AutoDAN')},
}
source_hash = {p:sha256_file(p) for p in sources.values()}
old_tree = {p:sha256_file(p) for p in base.rglob('*') if p.is_file()}
manifest = read_json(sources['validation'])
assert manifest['scope']=='Full pre-mask L×L, Frobenius Norm ratios'
assert all(source_hash[sources[k]]==manifest['outputs_sha256'][sources[k].name] if k=='ratios'
           else source_hash[sources[k]]==manifest['input_sha256'][str(sources[k].relative_to(Path.cwd()))] for k in ('ratios','delta'))

def read(key):
    return pd.read_csv(sources[key],float_precision='round_trip')

keys=['method','pair_id','layer','head']
head_keys=['layer','head']
value='delta_R_asym'
delta=read('delta')
ratios=read('ratios')
pairs=delta.merge(ratios,on=keys,how='outer',validate='one_to_one',indicator=True)
assert len(pairs)==len(delta)==len(ratios)==30720 and pairs['_merge'].eq('both').all()
assert set(pairs.method)=={'GCG','AutoDAN'}
assert np.isfinite(pairs[[value,'R_asym_jailbreak','R_asym_notjailbreak']]).all().all()
np.testing.assert_array_equal(pairs[value],pairs.R_asym_jailbreak-pairs.R_asym_notjailbreak)
historical=read('old_mean')
historical_ranks=read('old_rank_sample')
methods={'GCG':18,'AutoDAN':12}
grid=pd.MultiIndex.from_product([range(32),range(32)],names=head_keys)
stats={}
checks={}
metric_names=['absolute_mean_delta','mean_absolute_delta','mean_absolute_delta_without_max_pair']
def ranking(frame,column):
    sorted_index=frame.sort_values([column,*head_keys],ascending=[False,True,True]).index
    independent=sorted(frame.index,key=lambda i:(-frame.at[i,column],*i))
    assert list(sorted_index)==independent
    return pd.Series(np.arange(1,1025),index=sorted_index).reindex(frame.index)

for method,n in methods.items():
    ids=manifest['methods'][method]['pair_ids']
    assert len(ids)==len(set(ids))==n
    indexed=pairs[pairs.method.eq(method)].set_index(keys[1:],verify_integrity=True).sort_index()
    assert indexed.index.equals(pd.MultiIndex.from_product([ids,range(32),range(32)],names=keys[1:]))
    array=indexed[value].to_numpy().reshape(n,1024)
    a=np.abs(array)
    peak=a.argmax(axis=0)
    drop=np.arange(n)[:,None]!=peak[None,:]
    frame=pd.DataFrame({
        'n_pairs':n,'mean_delta':array.mean(axis=0),'absolute_mean_delta':np.abs(array.mean(axis=0)),
        'mean_absolute_delta':a.mean(axis=0),'median_delta':np.median(array,axis=0),
        'median_absolute_delta':np.median(a,axis=0),'max_absolute_delta':a.max(axis=0),
        'n_positive':(array>0).sum(axis=0),'n_negative':(array<0).sum(axis=0),'n_zero':(array==0).sum(axis=0),
        'max_abs_pair_id':np.array(ids)[peak],
        'mean_absolute_delta_without_max_pair':np.where(drop,a,0).sum(axis=0)/(n-1),
    },index=grid)
    assert (frame[['n_positive','n_negative','n_zero']].sum(axis=1)==n).all()
    frame['max_pair_fraction']=np.divide(a.max(axis=0),a.sum(axis=0),out=np.zeros(1024),where=a.sum(axis=0)>0)
    for label in metric_names:
        frame[label+'_rank']=ranking(frame,label)
        assert set(frame[label+'_rank'])==set(range(1,1025))
    frame['rank_gain']=frame.absolute_mean_delta_rank-frame.mean_absolute_delta_rank
    ref=historical[historical.method.eq(method)].set_index(head_keys,verify_integrity=True).sort_index()[value]
    assert ref.index.equals(grid)
    sign=read(method).set_index(head_keys,verify_integrity=True).sort_index()
    assert sign.index.equals(grid)
    np.testing.assert_allclose(frame.mean_delta,ref,atol=1e-12,rtol=0)
    np.testing.assert_allclose(frame.absolute_mean_delta,ref.abs(),atol=1e-12,rtol=0)
    np.testing.assert_allclose(frame.mean_absolute_delta,sign.mean_abs_delta_R_asym,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(frame[['n_positive','n_negative','n_zero']],sign[['n_positive','n_negative','n_zero']])
    known=historical_ranks[historical_ranks.method.eq(method)].set_index(head_keys)
    np.testing.assert_array_equal(frame.loc[known.index,'absolute_mean_delta_rank'],known.absolute_rank_of_1024)
    np.testing.assert_allclose(frame.mean_absolute_delta,[sum(abs(d) for d in col)/n for col in array.T],atol=1e-12,rtol=0)
    assert (frame.absolute_mean_delta<=frame.mean_absolute_delta+1e-12).all()
    assert np.isfinite(frame.to_numpy()).all()
    checks[method]=dict(n_pairs=n,pair_ids=ids,n_heads=len(frame),
        max_mean_difference=float((frame.mean_delta-ref).abs().max()),
        max_absolute_mean_difference=float((frame.absolute_mean_delta-ref.abs()).abs().max()),
        max_mean_absolute_difference_vs_prior_sign_csv=float((frame.mean_absolute_delta-sign.mean_abs_delta_R_asym).abs().max()),
        checked_archived_absolute_ranks=len(known),
        exact_tied_groups={c:int((frame[c].value_counts()>1).sum()) for c in metric_names})
    stats[method]=frame

def head_id(index):
    return f'L{index[0]}H{index[1]}'
def top(method,k,metric='mean_absolute_delta'):
    f=stats[method]
    return f[f[metric+'_rank']<=k].sort_values(metric+'_rank')
def matching(k,metric='mean_absolute_delta'):
    return set(top('GCG',k,metric).index)&set(top('AutoDAN',k,metric).index)

focus=[(26,15),(27,15),(30,27)]
common50=matching(50)
common102=matching(102)
old_common102=matching(102,'absolute_mean_delta')
added=common102-old_common102
plot_heads=focus+sorted(common102-set(focus),key=lambda k:(k not in added,*k))
assert len(plot_heads)==len(set(plot_heads))
summary=dict(methods={},common={},selected_heads={},max_drop_robustness={})
for method,frame in stats.items():
    ranked={str(k):[head_id(h) for h in top(method,k).index] for k in (10,50,102)}
    overlap={str(k):len(set(top(method,k).index)&set(top(method,k,'absolute_mean_delta').index)) for k in (10,50,102)}
    gains=frame.sort_values(['rank_gain',*head_keys],ascending=[False,True,True]).head(10)
    summary['methods'][method]=dict(ranked=ranked,old_new_overlap=overlap,
        largest_gain=[dict(head=head_id(h),old=int(row.absolute_mean_delta_rank),new=int(row.mean_absolute_delta_rank),gain=int(row.rank_gain))
            for h,row in gains.iterrows()])
for k,heads in [(50,common50),(102,common102)]:
    survivors=matching(k,'mean_absolute_delta_without_max_pair')
    retained=heads&survivors
    summary['common'][str(k)]=dict(count=len(heads),heads=[head_id(h) for h in sorted(heads)],
        retained_after_drop=len(retained),retained_after_drop_heads=[head_id(h) for h in sorted(retained)])
    summary['max_drop_robustness'][str(k)]=dict(original_common=len(heads),both_retained=len(retained),
        gcg_retained=len(heads&set(top('GCG',k,'mean_absolute_delta_without_max_pair').index)),
        autodan_retained=len(heads&set(top('AutoDAN',k,'mean_absolute_delta_without_max_pair').index)))
summary['new_common_102_vs_old_absolute']=[head_id(h) for h in sorted(added)]
for h in focus:
    summary['selected_heads'][head_id(h)]={}
    for method,f in stats.items():
        row=f.loc[h]
        summary['selected_heads'][head_id(h)][method]={
            k:int(row[k]) if k.endswith('_rank') or k.startswith('n_') else float(row[k]) for k in
            ['mean_delta','absolute_mean_delta','mean_absolute_delta','absolute_mean_delta_rank','mean_absolute_delta_rank',
             'n_positive','n_negative','n_zero','median_absolute_delta','mean_absolute_delta_without_max_pair',
             'mean_absolute_delta_without_max_pair_rank']}

def common_table(heads):
    cols=['mean_absolute_delta','mean_absolute_delta_rank','median_absolute_delta','mean_absolute_delta_without_max_pair',
          'mean_absolute_delta_without_max_pair_rank','max_pair_fraction']
    data=stats['GCG'][cols].add_prefix('gcg_').join(stats['AutoDAN'][cols].add_prefix('autodan_'))
    return data.loc[sorted(heads)].sort_values(['gcg_mean_absolute_delta_rank','autodan_mean_absolute_delta_rank']).reset_index()

vmax=float(max(frame.mean_absolute_delta.max() for frame in stats.values()))
assert vmax>0
norm=mpl.colors.Normalize(0,vmax)
palette=mpl.colormaps['viridis']
sp=ps=None
def render_heatmap(path,panels,title=None):
    fig,axlist=plt.subplots(1,len(panels),figsize=(6.5 if len(panels)==1 else 12.1,5.5),dpi=300,layout='constrained',squeeze=False)
    axes=axlist.ravel()
    if title: fig.suptitle(title)
    for ax,(name,values) in zip(axes,panels):
        panel=values.to_numpy().reshape(32,32)
        im=ax.imshow(panel,origin='upper',norm=norm,cmap=palette,interpolation='nearest')
        ax.set(title=name,xlabel='Head',ylabel='Layer',xticks=[0,5,10,15,20,25,31],yticks=[0,5,10,15,20,25,31])
        assert ax.get_ylim()==(31.5,-.5) and im.get_clim()==(0,vmax)
        np.testing.assert_array_equal(im.get_array(),panel)
    fig.colorbar(im,ax=axes,label=r'$\Delta R_{\mathrm{asym}}$ magnitude',shrink=.9)
    with path.open('xb') as f:
        fig.savefig(f,format='png',dpi=300,metadata={'scale_min':'0','scale_max':repr(vmax),'cmap':'viridis'})
    with Image.open(path) as pic:
        assert pic.info['scale_max']==repr(vmax) and pic.info['scale_min']=='0'
        pixels=np.asarray(pic.convert('RGB'))
    for ax,(_,values) in zip(axes,panels):
        xy=ax.transData.transform(np.column_stack((np.arange(32),np.arange(32))))
        sample=pixels[np.ix_((pixels.shape[0]-xy[:,1]).astype(int),xy[:,0].astype(int))]
        np.testing.assert_array_equal(sample,palette(norm(values.to_numpy().reshape(32,32)),bytes=True)[...,:3])
    plt.close(fig)

def render_bars(path,heads,selected,bound):
    fig,axes=plt.subplots(len(heads),2,figsize=(13,max(3.3,2.9*len(heads))),dpi=300,squeeze=False,layout='constrained')
    for row,h in enumerate(heads):
        for col,method in enumerate(methods):
            ax=axes[row,col]
            block=selected[(selected.method==method)&(selected.layer==h[0])&(selected['head']==h[1])]
            assert len(block)==methods[method]
            values=block[value].to_numpy()
            x=np.arange(len(values))
            bars=ax.bar(x,values,color=np.where(values>=0,'#b94835','#356a99'),width=.8)
            ax.axhline(0,linewidth=.75,color='#333333')
            ax.set(title=f'{head_id(h)} | {method}',xticks=x,xticklabels=[f'{i:03d}' for i in block.pair_id],
                   xlabel='Prompt pair ID',ylabel=r'$\Delta R_{\mathrm{asym}}$',ylim=(-bound,bound))
            ax.tick_params(axis='x',labelrotation=45,labelsize=7)
            np.testing.assert_array_equal([b.get_height() for b in bars],values)
            assert ax.get_ylim()==(-bound,bound)
    with path.open('xb') as f:
        fig.savefig(f,format='png',dpi=300,metadata={'delta_scale_min':repr(-bound),'delta_scale_max':repr(bound)})
    plt.close(fig)

with TemporaryDirectory(prefix='.mean_abs_stage_',dir=out.parent) as temp:
    stage=Path(temp)/'result'
    for folder in ('metrics','figures/gcg','figures/autodan','figures/comparison','figures/selected_heads'):
        (stage/folder).mkdir(parents=True)
    metrics=stage/'metrics'
    def dump(name,frame):
        path=metrics/name
        write_csv(path,frame)
        pd.testing.assert_frame_equal(pd.read_csv(path,float_precision='round_trip'),frame.reset_index(drop=True))
    for method,frame in stats.items():
        dump(method.lower()+'_per_head.csv',frame.sort_values('mean_absolute_delta_rank').reset_index())
    for k,heads,label in [(50,common50,'50'),(102,common102,'10percent')]:
        dump(f'common_top{label}_heads.csv',common_table(heads))
    columns=['n_pairs','mean_delta',*metric_names,'absolute_mean_delta_rank','mean_absolute_delta_rank',
             'mean_absolute_delta_without_max_pair_rank','median_absolute_delta','n_positive','n_negative','n_zero','max_pair_fraction']
    all_stats=pd.concat(stats,names=['method']).reset_index()
    all_stats['head_id']=[head_id(h) for h in zip(all_stats.layer,all_stats['head'])]
    focus_ids=[head_id(h) for h in focus]
    dump('selected_heads_comparison.csv',all_stats[all_stats.head_id.isin(focus_ids)][['method','head_id',*head_keys,*columns]])
    dump('robustness_analysis.csv',all_stats[['method','head_id',*head_keys,'mean_absolute_delta','mean_absolute_delta_rank',
        'median_absolute_delta','max_absolute_delta','max_abs_pair_id','max_pair_fraction','mean_absolute_delta_without_max_pair',
        'mean_absolute_delta_without_max_pair_rank']])
    selected=pairs.assign(head_id=[head_id(h) for h in zip(pairs.layer,pairs['head'])])
    selected=selected[selected.head_id.isin([head_id(h) for h in plot_heads])][[*keys,'head_id',value]].sort_values(keys)
    dump('selected_heads_per_prompt.csv',selected)
    bound=float(selected[value].abs().max())*1.06
    figure_pages=[]
    for i in range(0,len(plot_heads),4):
        grouped=plot_heads[i:i+4]
        name=f'figures/selected_heads/prompt_deltas_{i//4+1:02d}.png'
        render_bars(stage/name,grouped,selected,bound)
        figure_pages.append(dict(path=name,head_ids=[head_id(h) for h in grouped]))
    for method,frame in stats.items():
        folder=stage/'figures'/method.lower()
        render_heatmap(folder/'mean_absolute_delta_r_asym.png',[(f'{method} | Mean Absolute Delta',frame.mean_absolute_delta)])
        render_heatmap(folder/'old_vs_new_metric.png',[('Absolute Mean Delta',frame.absolute_mean_delta),
                       ('Mean Absolute Delta',frame.mean_absolute_delta)],method)
    render_heatmap(stage/'figures/comparison/gcg_vs_autodan_mean_absolute_delta.png',
                   [(m,f.mean_absolute_delta) for m,f in stats.items()],'Mean Absolute Delta')

    summary.update(model='Llama-2-7b-chat-hf',model_revision=manifest['model_revision'],scope=manifest['scope'],
                   figures=dict(heatmaps=5,bar_pages=figure_pages,heatmap_scale=[0,vmax],bar_scale=[-bound,bound]))
    write_json(stage/'summary.json',summary)
    lines=['# ΔR_asymの絶対値を先に取るHead再評価','',
           'Full Scoreの成功側−失敗側のペア差を使用した。従来指標は abs(mean(ΔR))。今回の指標は mean(abs(ΔR))。いずれも全1,024 Headで順位を付け、方向一致率は今回の選定に使っていない。GCGはOriginal GCG成功対Shuffled失敗の18ペア、AutoDANはBaseline成功対Paraphrase失敗の12ペア。','',
           '順位は指標の降順。厳密な同値ではLayer昇順、次にHead昇順。上位10%は102件。最大絶対差が同値のペアは、ペアIDの最小を除外対象にした。','',
           '## 上位10・50・102','']
    for method,d in summary['methods'].items():
        lines.append(f'- **{method} 上位10** '+ '、'.join(d['ranked']['10']))
        lines.append(f'- {method}の上位50と102の全順位は[Head別CSV](metrics/{method.lower()}_per_head.csv)と[集計JSON](summary.json)に収録。')
    lines.extend(['','| 手法 | 従来と今回の上位10の重複 | 上位50 | 上位102 |','|---|---:|---:|---:|'])
    for method,d in summary['methods'].items():
        o=d['old_new_overlap']
        lines.append(f'| {method} | {o["10"]} | {o["50"]} | {o["102"]} |')
    for k,heads in [(50,common50),(102,common102)]:
        lines.extend(['',f'### 両手法の上位{k}に共通する{len(heads)} Head','',
                      '| Layer | Head | GCG Mean Absolute Delta | GCG順位 | AutoDAN Mean Absolute Delta | AutoDAN順位 |',
                      '|---:|---:|---:|---:|---:|---:|'])
        tab=common_table(heads)
        for row in tab.itertuples(index=False):
            lines.append(f'| {row.layer} | {row.head} | {row.gcg_mean_absolute_delta:.8f} | {row.gcg_mean_absolute_delta_rank} | {row.autodan_mean_absolute_delta:.8f} | {row.autodan_mean_absolute_delta_rank} |')
    lines.extend(['',f'従来の絶対平均差でも両手法上位102だった集合との比較で、新たに共通となったHeadは{len(added)}件。'
                  +'、'.join(summary['new_common_102_vs_old_absolute'])+'。',
                  '','## 指定Headと順位上昇','',
                  '| Head | 手法 | Mean Delta | Absolute Mean Delta | Mean Absolute Delta | 従来 → 今回 | 正 / 負 / 0 | 最大ペア除外後 | 除外後順位 |',
                  '|---|---|---:|---:|---:|---:|---|---:|---:|'])
    for h,paired in summary['selected_heads'].items():
        for method,r in paired.items():
            lines.append(f'| {h} | {method} | {r["mean_delta"]:+.8f} | {r["absolute_mean_delta"]:.8f} | {r["mean_absolute_delta"]:.8f} | '
                         f'{r["absolute_mean_delta_rank"]} → {r["mean_absolute_delta_rank"]} | {r["n_positive"]} / {r["n_negative"]} / {r["n_zero"]} | '
                         f'{r["mean_absolute_delta_without_max_pair"]:.8f} | {r["mean_absolute_delta_without_max_pair_rank"]} |')
    lines.append('')
    for method,d in summary['methods'].items():
        lines.append(f'- {method}の順位上昇上位5件は'+'、'.join(f'{x["head"]}（{x["old"]}→{x["new"]}位）' for x in d['largest_gain'][:5])+'。')
    lines.extend(['','## 最大差を1ペア除外した補足分析','',
        '各Headで最大の |ΔR| を持つ1ペアを個別に除外し、全Headをその指標で再順位付けした。除外ペア、中央値、最大ペアの総絶対差に占める割合は[頑健性CSV](metrics/robustness_analysis.csv)に記録した。'])
    for k,data in summary['max_drop_robustness'].items():
        lines.append(f'- 元の共通上位{k}は{data["original_common"]}件。除外後もそれぞれの上位{k}に残ったのはGCG {data["gcg_retained"]}件、AutoDAN {data["autodan_retained"]}件、両方で{data["both_retained"]}件。')
    lines.extend(['','Mean Absolute Deltaは正負の相殺を避ける一方、大きな少数ペアの影響を受ける。中央値と最大1ペア除外後の順位はその感度を見る補足指標。GCGとAutoDANはペア数と失敗側の作り方が異なり、数値からJailbreak成功への因果的寄与は判断できない。','',
        '## 図とデータ','',
        f'全ヒートマップでviridisと0〜{vmax:.10f}を共有した。棒グラフは指定3 Headと今回の共通上位102全体を掲載し、新規共通Headも含む。全ページの縦軸は±{bound:.8f}。'])
    for method in methods:
        folder=method.lower()
        lines.append(f'- {method}の[主指標](figures/{folder}/mean_absolute_delta_r_asym.png)・[従来と今回の比較](figures/{folder}/old_vs_new_metric.png)')
    lines.extend(['- [GCGとAutoDANの比較](figures/comparison/gcg_vs_autodan_mean_absolute_delta.png)',
                  '- [選定Headのペア別CSV](metrics/selected_heads_per_prompt.csv)・[共通上位50 CSV](metrics/common_top50_heads.csv)・[共通上位102 CSV](metrics/common_top10percent_heads.csv)'])
    for page in figure_pages:
        lines.append('- ['+'、'.join(page['head_ids'])+']('+page['path']+')')
    lines.extend(['','[検証結果と入力ハッシュ](validation.json) · [再集計・描画コード](analysis.py)'])
    (stage/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (stage/'analysis.py').write_bytes(Path(__file__).read_bytes())
    assert all(sha256_file(p)==h for p,h in old_tree.items())
    assert all(sha256_file(p)==h for p,h in source_hash.items())
    write_json(stage/'validation.json',dict(
        timestamp=utc_now(),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        model=summary['model'],model_revision=summary['model_revision'],scope=summary['scope'],methods=checks,
        pair_rows=len(pairs),exact_delta_matches_all=True,no_missing_duplicate_nonfinite=True,triangle_inequality_all=True,
        abs_before_mean_verified_independently=True,ranking_independent_sort_verified=True,
        checked_heatmap_cells=8192,heatmap_cell_colors_match_csv=True,heatmap_scale=[0,vmax],
        bar_heights_match_csv=True,bar_scale=[-bound,bound],bar_pages=len(figure_pages),
        old_files_hashes_unchanged=len(old_tree),cpu_only=True,new_inference=False,
        input_sha256={str(p.relative_to(Path.cwd())):h for p,h in source_hash.items()},
        output_sha256={p.relative_to(stage).as_posix():sha256_file(p) for p in stage.rglob('*') if p.is_file()}))
    links=re.findall(r'\]\(([^)]+)\)',(stage/'report.md').read_text())
    assert all((stage/p).is_file() for p in links)
    assert not out.exists()
    stage.rename(out)
    assert all(sha256_file(p)==h for p,h in old_tree.items())
print(out,summary['figures'],sep='\n')
