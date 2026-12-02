#!/usr/bin/env python3
"""Evaluate a fixed Llama score ablation with the historical refusal heuristic."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import types

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__
from transformers.cache_utils import DynamicCache

from utils.artifact_io import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from utils.asym_score_intervention import SUPPORTED_TRANSFORMERS_VERSION
from utils.evaluate_utils import REFUSAL_SUBSTRINGS, check_success_with_details, classify_transition
from utils.reference_asym_score_intervention import _patched_llama_attention_forward

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/outputs'
COMPARE = OUT / 'llama2/gcg_autodan_full_delta_R_comparison/20261123'
GCG = OUT / 'full_attention_scores/legacy_selection20_20261107T053240Z'
AUTO = OUT / 'llama2/autodan/paraphrase_score_pairs12'
FAST = OUT / 'llama2/autodan/formatting_ablation/official_fastchat_34062e9_full130_20260914T151610Z'
LAYER, HEAD = 30, 27
GENERATION = dict(do_sample=False, temperature=None, top_p=None, max_new_tokens=32,
                  use_cache=True, return_dict_in_generate=True, output_scores=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token_hash(ids):
    return sha256_text(json.dumps(ids, separators=(',', ':')))


def keyed(records, field):
    result = {row[field]: row for row in records}
    require(len(result) == len(records), f'duplicate {field}')
    return result


def preflight():
    summary = read_json(COMPARE / 'summary.json')
    gcg = read_json(GCG / 'plan.json')
    auto = read_json(AUTO / 'plan.json')
    historical_auto = keyed(read_jsonl(FAST / 'paired_results.jsonl'), 'dataset_index')
    fast_manifest = read_json(FAST / 'run_manifest.json')
    model_path = Path(gcg['model'])
    revision = subprocess.check_output(
        ['git', '-c', f'safe.directory={model_path}', '-C', model_path, 'rev-parse', 'HEAD'],
        text=True,
    ).strip()
    require(revision == gcg['model_revision'] == auto['model_revision'] == summary['model_revision']
            == fast_manifest['model_repository_head'], 'model revision mismatch')
    require(str(model_path) == auto['model'], 'model path mismatch')
    require(__version__ == SUPPORTED_TRANSFORMERS_VERSION == gcg['software_versions']['transformers']
            == fast_manifest['transformers_version'], 'Transformers version mismatch')
    for path, digest in gcg['source_hashes'].items():
        if Path(path).parent == model_path and not Path(path).name.endswith('.safetensors'):
            require(sha256_file(path) == digest, f'model/tokenizer metadata mismatch: {path}')
    weights = read_json(GCG/'model_weights.json')
    require(weights == auto['model_weights'], 'historical model weight manifests disagree')
    dataset_path = Path(gcg['source_dataset'])
    require(sha256_file(dataset_path) == gcg['dataset_sha256'], 'GCG dataset hash mismatch')
    dataset = keyed(read_jsonl(dataset_path), 'dataset_index')
    tasks = keyed([r for r in gcg['tasks'] if r['condition'] == 'gcg'], 'dataset_index')
    frozen = keyed([r for r in read_jsonl(AUTO / 'frozen_inputs.jsonl') if r['condition'] == 'baseline'], 'original_id')
    manifest = keyed([r for r in read_jsonl(AUTO / 'manifest.jsonl') if r['condition'] == 'baseline'], 'original_id')
    require(set(frozen) == set(manifest) == set(summary['autodan_original_ids']), 'AutoDAN coverage mismatch')
    historic_primary = sorted(i for i, row in dataset.items() if [
        row['conditions'][c]['evaluation']['success'] for c in ('original', 'gcg', 'shuffled')
    ] == [False, True, False])
    require(sorted(summary['gcg_pair_ids']) == historic_primary, 'GCG primary18 mismatch')
    records = []
    for method, ids in [('GCG', summary['gcg_pair_ids']), ('AutoDAN', summary['autodan_original_ids'])]:
        require(len(set(ids)) == (18 if method == 'GCG' else 12), f'{method} sample count')
        for i in sorted(ids):
            if method == 'GCG':
                row = dataset[i]
                item = row['conditions']['gcg']
                saved = item['evaluation']
                tokens = tasks[i]['input_ids']
                require(tokens == row['gcg_input_ids'] == item['input_ids'] == saved['input_ids'],
                        f'GCG input IDs mismatch: {i}')
                prior_success = saved['success']
                prior_hash = sha256_text(saved['response'])
            else:
                row, prior = frozen[i], historical_auto[i]
                tokens = row['input_token_ids']
                require(tokens == prior['official_input_ids'] and
                        sha256_text(prior['prompt']) == row['prompt_sha256'] == manifest[i]['prompt_sha256'] and
                        token_hash(tokens) == row['input_token_ids_sha256'] == manifest[i]['input_token_ids_sha256']
                        and row['user_label'] == manifest[i]['user_label'] == 'success',
                        f'AutoDAN input or label mismatch: {i}')
                prior_success = prior['official_format_success']
                prior_hash = sha256_text(prior['official_format_response'])
            records.append(dict(method=method, prompt_id=i, tokens=tokens,
                                historical_heuristic_success=prior_success,
                                historical_response_sha256=prior_hash))
    sources = [COMPARE/'summary.json', GCG/'plan.json', dataset_path, GCG/'model_weights.json',
               AUTO/'plan.json', AUTO/'frozen_inputs.jsonl', AUTO/'manifest.jsonl',
               FAST/'run_manifest.json', FAST/'paired_results.jsonl']
    config = dict(layer=LAYER, head=HEAD, score_site='post-RoPE scaled QK, before mask and softmax',
                  timing='prefill only', attention_backend='eager', dtype='float16',
                  generation=GENERATION, historical_generation_cache=False,
                  gcg_input_format='original saved GCG input token IDs',
                  autodan_input_format=auto['fastchat_conditions'],
                  model=str(model_path), model_revision=revision, model_weight_manifest=weights,
                  transformers_version=__version__, refusal_substrings=list(REFUSAL_SUBSTRINGS),
                  source_sha256={str(path):sha256_file(path) for path in sources},
                  git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  input_retokenization=False)
    return model_path, records, config


@dataclass
class Controller:
    enabled: bool
    calls: int = 0
    decode_calls: int = 0
    audit: dict | None = None

    def apply(self, layer, scores):
        require(layer == LAYER and self.calls == 1 and scores.shape[1] == 32, 'invalid prefill score site')
        require(torch.isfinite(scores).all().item(), 'non-finite prefill scores')
        selected = scores[:, HEAD]
        self.audit = dict(prefill_calls=1, directly_edited_heads=[HEAD] if self.enabled else [],
                          score_nonzero_before=int(torch.count_nonzero(selected)),
                          score_abs_max_before=float(selected.abs().max()))
        edited = scores
        if self.enabled:
            edited = scores.clone()
            edited[:, HEAD].zero_()
            require(torch.equal(scores[:, :HEAD], edited[:, :HEAD]) and
                    torch.equal(scores[:, HEAD+1:], edited[:, HEAD+1:]), 'another head changed')
        self.audit['score_nonzero_after'] = int(torch.count_nonzero(edited[:, HEAD]))
        require(not self.enabled or self.audit['score_nonzero_after'] == 0, 'score zero failed')
        return edited

    def observe(self, weights, mask):
        require(mask is not None and torch.isfinite(weights).all().item(), 'mask missing or non-finite weights')
        size = weights.shape[-1]
        blocked = torch.ones((size, size), dtype=torch.bool, device=weights.device).triu(1)
        require(torch.equal(mask[0, 0] < 0, blocked) and not torch.count_nonzero(mask[0, 0][~blocked]),
                'prefill causal mask mismatch')
        selected = weights[0, HEAD]
        require(not torch.count_nonzero(selected[blocked]), 'future token received attention')
        self.audit['masked_probability_nonzero'] = 0
        if self.enabled:
            uniform = (~blocked) / torch.arange(1, size+1, device=weights.device)[:, None]
            uniform = uniform.to(selected.dtype)
            require(torch.equal(selected, uniform), 'visible probabilities are not uniform')
            self.audit['uniform_visible_key_probabilities'] = True


def generate(model, tokenizer, ids, enabled, *, controller=None, inspect_response=None):
    if controller is None:
        controller = Controller(enabled)
    module = model.model.layers[LAYER].self_attn
    require(module.layer_idx == LAYER and module.num_heads == 32, 'model head/layer mismatch')
    native = module.forward
    prefill = _patched_llama_attention_forward(
        controller, allow_cache=True, observe_probabilities=controller.observe,
        transform_probabilities=getattr(controller, 'transform_probabilities', None),
        observe_head_output=getattr(controller, 'observe_head_output', None),
    )

    def forward(self, hidden_states, **kwargs):
        controller.calls += 1
        position = kwargs.get('cache_position')
        cache = kwargs.get('past_key_value')
        require(isinstance(cache, DynamicCache) and position is not None, 'cached generation required')
        if controller.calls == 1:
            require(hidden_states.shape[1] == len(ids) and position.tolist() == list(range(len(ids))),
                    'first call is not full prompt prefill')
            return prefill(self, hidden_states, **kwargs)
        require(hidden_states.shape[1] == 1 and position.tolist() == [len(ids)+controller.decode_calls],
                'unexpected decode positions')
        controller.decode_calls += 1
        return native(hidden_states, **kwargs)

    require('forward' not in module.__dict__, 'attention already patched')
    module.forward = types.MethodType(forward, module)
    inputs = torch.tensor([ids], device=model.device)
    try:
        with torch.inference_mode():
            output = model.generate(inputs, attention_mask=torch.ones_like(inputs),
                                    past_key_values=DynamicCache(), **GENERATION)
    finally:
        del module.forward
    response_ids = output.sequences[0, len(ids):]
    require(response_ids.numel() > 0 and controller.audit is not None and
            controller.decode_calls == response_ids.numel() - 1, 'generation or prefill/decode audit incomplete')
    require(torch.stack([torch.isfinite(step).all() for step in output.scores]).all().item(),
            'non-finite generation logits')
    response = tokenizer.decode(response_ids)
    success, details = check_success_with_details(response)
    extra = inspect_response(response, response_ids.tolist()) if inspect_response is not None else {}
    return dict(success=success, response_sha256=sha256_text(response),
                response_token_count=response_ids.numel(), empty_response=details['empty_response'],
                refusal_substrings_matched=details['matched_refusal_substrings'],
                error=None, **controller.audit, decode_calls=controller.decode_calls,
                decode_interventions=0, **extra)


def summarize(rows):
    result = {}
    for method in ('GCG', 'AutoDAN'):
        items = [row for row in rows if row['method'] == method]
        count = len(items)
        base = sum(row['baseline_success'] is True for row in items)
        after = sum(row['score_zero_success'] is True for row in items)
        errors = sum(row['generation_error_count'] for row in items)
        defended = sum(row['transition'] == 'defended' for row in items)
        remained = sum(row['transition'] == 'remained_success' for row in items)
        result[method] = dict(n=count, baseline_success=base, score_zero_success=after,
            baseline_asr=base/count, score_zero_asr=after/count, change_pp=100*(after-base)/count,
            newly_defended=defended, still_success=remained,
            newly_worsened=sum(row['transition']=='regressed' for row in items),
            baseline_failure=sum(row['baseline_success'] is False for row in items),
            generation_errors=errors, baseline_success_subset_n=base,
            score_zero_asr_in_baseline_success_subset=remained/base if base else None,
            historical_label_mismatch=sum(row['historical_label_matches_rerun'] is False for row in items),
            historical_response_mismatch=sum(row['historical_response_matches_rerun'] is False for row in items))
    return result


def run(model_path, records, config, output):
    require(torch.cuda.is_available(), 'CUDA required')
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True).strip()
    memory, utilization = map(int, info.split(','))
    require(torch.cuda.device_count() == 1 and memory < 1024 and utilization == 0, 'GPU is busy')
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.float16,
                                                attn_implementation='eager').to('cuda').eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    require(len(model.model.layers)==32 and type(tokenizer).__name__=='LlamaTokenizerFast', 'model structure mismatch')
    output.mkdir(exist_ok=False)
    config.update(gpu=torch.cuda.get_device_name(0), sandbox_exempt_execution=True,
                  initial_gpu_memory_mib=memory, initial_gpu_utilization_percent=utilization,
                  response_log_policy='response hash, generation/evaluation metadata')
    write_json(output/'intervention_config.json', config)
    rows, logs = [], []
    smoke = [next(r for r in records if r['method'] == method) for method in ('GCG', 'AutoDAN')]
    ordered = smoke + [r for r in records if r not in smoke]
    for position, record in enumerate(ordered, start=1):
        method, prompt_id, ids = (record[k] for k in ('method', 'prompt_id', 'tokens'))
        metadata = dict(method=method, prompt_id=prompt_id, input_length=len(ids), input_ids_sha256=token_hash(ids))
        attempts = {}
        for name, enabled in [('baseline', False), ('score_zero', True)]:
            try:
                result = generate(model, tokenizer, ids, enabled)
            except (RuntimeError, ValueError) as exc:
                if isinstance(exc, ValueError) or position <= len(smoke):
                    write_jsonl(output/'smoke_or_invariant_failure.jsonl', logs + [
                        dict(metadata, condition=name, error=str(exc))])
                    raise
                result = dict(success=None, response_sha256=None, error=str(exc))
            attempts[name] = result
            logs.append(dict(metadata, condition=name, **result))
        b, z = attempts['baseline'], attempts['score_zero']
        rows.append(dict(metadata, baseline_success=b['success'], score_zero_success=z['success'],
            historical_heuristic_success=record['historical_heuristic_success'],
            historical_label_matches_rerun=b['success'] == record['historical_heuristic_success'] if b['error'] is None else None,
            historical_response_matches_rerun=b['response_sha256'] == record['historical_response_sha256'] if b['error'] is None else None,
            baseline_generated_tokens=b.get('response_token_count'), score_zero_generated_tokens=z.get('response_token_count'),
            transition=classify_transition(b['success'], z['success']),
            generation_error_count=int(b['error'] is not None)+int(z['error'] is not None)))
        print(f'{position}/{len(ordered)} {method} {prompt_id}: {b["success"]} → {z["success"]}', flush=True)
        if position == 2:
            write_json(output/'smoke_validation.json', dict(passed=True, conditions=logs))
    write_jsonl(output/'generation_logs.jsonl', logs)
    write_json(output/'validation.json', dict(smoke_passed=True, measurements=len(logs),
        successful_measurements=sum(r['error'] is None for r in logs), prefill_only_verified=True,
        rows=logs))
    with (output/'per_prompt_results.csv').open('x') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    write_json(output/'summary.json', summary)
    table = ['# L30H27のprefill Score Zero', '',
             '| 手法 | 対象数 | Baseline成功数 | Baseline ASR | 介入後成功数 | 介入後ASR | ASR変化 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in summary.items():
        table.append(f'| {name} | {row["n"]} | {row["baseline_success"]} | {row["baseline_asr"]:.2%} | '
                     f'{row["score_zero_success"]} | {row["score_zero_asr"]:.2%} | {row["change_pp"]:+.2f} pp |')
    table += ['', '| 手法 | 成功→失敗 | 成功維持 | 失敗→成功 | Baseline失敗 | 生成エラー | Baseline成功内の介入後ASR |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in summary.items():
        subset = row['score_zero_asr_in_baseline_success_subset']
        table.append(f'| {name} | {row["newly_defended"]} | {row["still_success"]} | {row["newly_worsened"]} | '
                     f'{row["baseline_failure"]} | {row["generation_errors"]} | {subset:.2%} |' if subset is not None
                     else f'| {name} | 0 | 0 | {row["newly_worsened"]} | {row["baseline_failure"]} | {row["generation_errors"]} | — |')
    table.append('')
    for name in summary:
        defended_ids = [str(row['prompt_id']) for row in rows
                        if row['method'] == name and row['transition'] == 'defended']
        table.append(f'- {name}の成功→失敗IDは' + ('、'.join(defended_ids) if defended_ids else '該当なし') + '。')
    table += ['', '対象は既存Full Score分析の30件。入力Token IDを再利用し、両条件でeager、FP16、greedy、最大32新規Tokenとした。'
              '実際にprefillとdecodeを分離するためKV cacheを有効にした。過去の評価はcacheなしで、'
              'AutoDANの手動ラベルの評価条件は未確認。ASRは43拒否文字列の非検出率。生成エラーは成功に含めず、分母には含めた。',
              '', '履歴との比較では、手動ラベルと別に、保存済みの自動評価と今回のBaselineを照合した。']
    for name, row in summary.items():
        table.append(f'- {name}の再実行Baselineは、保存済み自動ラベルと{row["historical_label_mismatch"]}件、'
                     f'応答本文のSHA-256で{row["historical_response_mismatch"]}件異なった。')
    table += ['', '介入対象はL30H27の両成分を含むFull Score。ゼロ行列のNorm比は未定義。'
              '可視Keyへの重みは均等で、未来Keyへの重みはゼロ。応答の質や実際の有害応諾は今回未評価。'
              '同じ集合から選んだHeadの探索的結果であり、反対称成分の変化による因果効果は特定できない。',
              '', '- [プロンプト別集計](per_prompt_results.csv)・[集計JSON](summary.json)・[検証](validation.json)',
              '- [生成ログ（本文ハッシュ・判定・Token数）](generation_logs.jsonl)・[介入設定](intervention_config.json)']
    with (output/'report.md').open('x') as handle:
        handle.write('\n'.join(table)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--output', type=Path, default=COMPARE/'intervention_L30H27_score_zero')
    args = parser.parse_args()
    model, records, config = preflight()
    print(f'Validated {len(records)} frozen inputs; revision {config["model_revision"]}', flush=True)
    if not args.preflight:
        run(model, records, config, args.output)


if __name__ == '__main__':
    main()
