# MADによるHead選定と介入結果の検証

作業場所はリポジトリルート。実験入力・モデル・生成設定は各実行コードと保存済みマニフェストで照合する。生成済みArtifactはローカルの `data/outputs/` に保持する。

## MAD集計とHead選定

入力は既存のFull Scoreのペア別ΔR_asym。GCG 18ペアとAutoDAN 12ペアについて各Headで絶対差を取ってから平均する。Worst Rankは両手法内の順位の最大値、Minimum MADは両手法のMADの最小値。頑健性分析では各Head・手法で最大の絶対差を持つ1ペアを除き、全1,024 Headを再順位付けする。

以下のコマンドはCPUで完結する。既存出力がある場合は `--output` に未作成の別ディレクトリを指定する。Layer分布とHead選定の再現は既定の場所にある入力Artifactを利用する。

```sh
python -m scripts.analyze_mean_absolute_delta_r_asym --help
python -m scripts.analyze_mad_layer_cross_method --help
python -m scripts.analyze_mad_head_selection --help
```

## 介入コードと検証

[scripts/evaluate_selected_heads_intervention.py](../scripts/evaluate_selected_heads_intervention.py) で、高・低MADそれぞれ3 Headの単独・同時介入をScore Zero、Asym Zero、Weight Zeroで比較する。Llama-2-7b-chat-hf、prefillのみ、FP16 eager、Greedy、最大32 Token、KV cache有効。GCG 18件・AutoDAN 12件・XSTest 10件を共通Baselineを含む25条件で評価する。L30H27の個別実験には [Score Zero](../scripts/evaluate_l30h27_score_zero.py)、[Weight Zero](../scripts/evaluate_l30h27_attention_weight_zero.py)、[Asym Zero](../scripts/evaluate_l30h27_asym_zero.py) の各スクリプトを使う。

成功済みセルのチェックポイントは維持する。失敗履歴は `failures/` に保存し、一過性のRuntimeErrorは1回の実行につき最大3試行（初回を含む）。OOMと検証エラーでは停止する。部分完了した入力のBaselineを再計算するときは保存済み生成ハッシュと照合する。再開時は元の実行設定・コードハッシュを使用する。

次のコマンドは保存済みデータのみを検証する。実行ログやランタイム設定はマニフェストに含めた元の状態で保持する。

```sh
python -m scripts.evaluate_selected_heads_intervention --preflight
python -m scripts.summarize_selected_heads_intervention --validate-only
python -m scripts.summarize_selected_heads_intervention --verify-analysis
```

## 保存済み結果の詳細集計

実行ディレクトリは `data/outputs/llama2/gcg_autodan_full_delta_R_comparison/20261123/mean_absolute_delta_r_asym/selected_heads_intervention/`。既存の `analysis/` に基礎集計、`detailed_analysis/` に詳細結果と解釈を保存している。

[scripts/analyze_selected_heads_intervention_details.py](../scripts/analyze_selected_heads_intervention_details.py) はペア集計、介入条件間の一致、内部診断・Logit・Margin集計、XSTestの保存本文に対する品質判定、図と入力ハッシュを再構築する。手書きの考察は元の詳細レポートを参照する。出力先には未作成のパスを指定する。

```sh
python -m scripts.analyze_selected_heads_intervention_details --output /tmp/selected_heads_details_reproduced
```

NumPy、pandas、Matplotlib、Pillowが必要。モデルは読み込まない。攻撃側には保存済み生成ハッシュと集約値を用いる。ASRは43拒否文字列の非検出率。XSTestの意味評価は保存された32 Tokenを対象としたCodexによる比較。
