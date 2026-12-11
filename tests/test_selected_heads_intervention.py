"""Exercise the multi-layer prefill path with a randomly initialized CPU Llama."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from scripts.evaluate_selected_heads_intervention import (
    CONDITIONS, HIGH, LAYERS, MAX_ATTEMPTS, checkpoint, diagnostics,
    first_difference, generation, pending_checkpoint, raw_step_metrics, retry_cell,
)
from scripts.summarize_selected_heads_intervention import (
    REQUIRED_OUTPUTS, checkpoints, run_fingerprint, validate_diagnostics, verify_analysis,
)
from utils.artifact_io import read_json


class Tokenizer:
    all_special_ids = [0,1]

    def decode(self, ids):
        return ' '.join(map(str,ids))


class TestSelectedHeads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.model=LlamaForCausalLM(LlamaConfig(vocab_size=64,hidden_size=64,
            intermediate_size=128,num_hidden_layers=32,num_attention_heads=32,
            eos_token_id=None,pad_token_id=0,attn_implementation='eager')).eval()
        cls.ids=[1,12,23,29]
        cls.tok=Tokenizer()

    def run_case(self, mode, targets, **kwargs):
        result=generation(self.model,self.tok,self.ids,mode,targets,max_tokens=3,**kwargs)
        for l in LAYERS:
            module=self.model.model.layers[l].self_attn
            self.assertNotIn('forward',module.__dict__)
            self.assertFalse(module.o_proj._forward_pre_hooks)
        self.assertTrue(all(not m._forward_hooks for m in self.model.model.layers))
        return result

    def test_all_configurations_same_cache_local_and_prefill_scope(self):
        base=self.run_case('baseline',(),capture=True)
        native=self.run_case('baseline',(),native=True)
        self.assertEqual(base[1],native[1])
        self.assertTrue(torch.equal(base[2],native[2]) and torch.equal(base[3],native[3]))
        self.assertEqual(len(base[4]),96)
        self.assertEqual(len(diagnostics(self.model,base,base,())[1]),96)
        for name,(mode,targets) in CONDITIONS.items():
            if not targets:
                continue
            with self.subTest(condition=name):
                result=self.run_case(mode,targets,capture=True)
                self.assertEqual(set(result[4]),set(targets))
                audits=result[0]['attention_audit']
                self.assertEqual([r['layer'] for r in audits],list(LAYERS))
                self.assertTrue(all(r['prefill_visits']==1 and r['decode_visits']==2
                    and r['decode_edits']==0 and r['projection_received_head_concat'] for r in audits))
                applied=[(r['layer'],h) for r in audits for h in r['score_edits']+r['weight_edits']]
                self.assertEqual(set(applied),set(targets))
                self.assertGreater(float((base[2][0]-result[2][0]).norm()),0)
                if mode=='attention_weight_zero':
                    self.assertTrue(all(int(x.count_nonzero())==0 for x in result[4].values()))
        repeated=self.run_case('baseline',())
        self.assertTrue(torch.equal(repeated[2],base[2]))

    def test_combination_differs_from_single_in_same_forward(self):
        base=self.run_case('baseline',(),capture=True)
        single=self.run_case('asym_zero',(HIGH[0],),capture=True)
        combined=self.run_case('asym_zero',HIGH,capture=True)
        self.assertFalse(torch.equal(single[2][0],combined[2][0]))
        steps,heads,projections,trace=diagnostics(self.model,base,combined,HIGH)
        self.assertGreater(steps[0]['raw_diff_l2'],0)
        self.assertEqual(len(heads),3)
        self.assertEqual(len(projections),3)
        by={(r['site'],r['scope']):r for r in trace}
        self.assertGreater(by['layer_11_output','full']['diff_l2'],0)
        self.assertGreater(by['layer_31_output','last_token']['diff_l2'],0)
        self.assertGreater(by['final_norm','full']['diff_l2'],0)

    def test_shared_history_stops_at_first_different_token(self):
        a=torch.tensor([[3.,2.,1.,0.,0.,0.,0.,0.,0.,0.]]).repeat(3,1)
        b=a.clone()
        b[1,1]=4
        rows=raw_step_metrics(a,b,a,b,[0,0,0],[0,1,0])
        self.assertEqual(len(rows),2)
        self.assertFalse(rows[0]['processed_top1_changed'])
        self.assertTrue(rows[1]['processed_top1_changed'])
        self.assertGreater(rows[1]['kl_baseline_to_intervention'],0)
        self.assertIsNone(first_difference([1],[1]))
        self.assertEqual(first_difference([1],[1,2]),2)

    def test_checkpoint_keeps_existing_result(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'condition/record.json'
            checkpoint(path,{'a':1})
            with self.assertRaises(ValueError):
                checkpoint(path,{'a':2})
            self.assertEqual(read_json(path),{'a':1})

    def test_failed_checkpoint_archived_and_success_never_replaced(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            path=out/'score_zero/high_combined/GCG_068.json'
            meta=dict(dataset='GCG',prompt_id=68,condition='score_zero/high_combined',input_ids_sha256='test')
            legacy=dict(meta,generation_error='RuntimeError')
            checkpoint(path,legacy)
            self.assertTrue(pending_checkpoint(out,path,meta))
            archived=list((out/'failures').rglob('*.json'))
            self.assertEqual(len(archived),1)
            self.assertEqual(read_json(archived[0]),legacy)
            action=Mock(side_effect=[RuntimeError('transient'),dict(meta,success=True)])
            checkpoint(path,retry_cell(out,path,meta,action))
            self.assertEqual(action.call_count,2)
            self.assertFalse(pending_checkpoint(out,path,meta))
            self.assertEqual(len(checkpoints(out)),1)
            self.assertEqual(len(list((out/'failures').rglob('*.json'))),2)

    def test_retries_are_bounded_and_oom_stops_immediately(self):
        for exc,limit in [(RuntimeError('persistent'),MAX_ATTEMPTS),
                          (torch.cuda.OutOfMemoryError('CUDA out of memory'),1),
                          (ValueError('scientific invariant'),1)]:
            with self.subTest(exc=exc), tempfile.TemporaryDirectory() as temp:
                out=Path(temp)
                path=out/'baseline/GCG_068.json'
                action=Mock(side_effect=exc)
                with self.assertRaises(type(exc)):
                    retry_cell(out,path,{},action)
                self.assertEqual(action.call_count,limit)
                self.assertFalse(path.exists())
                rows=[read_json(p) for p in (out/'failures').rglob('*.json')]
                self.assertEqual(sorted(r['attempt'] for r in rows),list(range(1,limit+1)))
                self.assertFalse(next(r for r in rows if r['attempt']==limit)['will_retry'])

    def test_condition_and_diagnostics_validation(self):
        name='asym_zero/high_combined'
        base=self.run_case('baseline',(),capture=True)
        edited=self.run_case('asym_zero',HIGH,capture=True)
        steps,heads,projections,internal=diagnostics(self.model,base,edited,HIGH)
        row=dict(edited[0],response_equal=edited[0]['response_sha256']==base[0]['response_sha256'],
                 generated_ids_equal=edited[1]==base[1],first_different_token=first_difference(base[1],edited[1]),
                 logit_steps=steps,head_outputs=heads,projected_contributions=projections,layerwise=internal)
        key=('GCG',68,name)
        validate_diagnostics(key,row,base[0])
        for field in ('layerwise','projected_contributions','logit_steps'):
            bad=deepcopy(row)
            bad[field].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_diagnostics(key,bad,base[0])
        bad=deepcopy(row)
        bad['logit_steps'][0]['raw_diff_l2']=float('inf')
        with self.assertRaisesRegex(ValueError,'non-finite raw_diff_l2'):
            validate_diagnostics(key,bad,base[0])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/name/'GCG_068.json'
            checkpoint(path,dict(dataset='GCG',prompt_id=68,condition='asym_zero/low_combined'))
            with self.assertRaisesRegex(ValueError,'path and metadata'):
                checkpoints(Path(tmp))

    def test_existing_analysis_requires_complete_matching_artifacts(self):
        from PIL import Image
        from utils.artifact_io import sha256_file
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            dest=out/'analysis'
            rows={('GCG',i,'baseline'):{} for i in range(1000)}
            for name in ('intervention_config.json','smoke_validation.json'):
                checkpoint(out/name,{})
            dest.mkdir()
            with self.assertRaises(FileNotFoundError):
                verify_analysis(dest,out,rows)
            csv_rows={}
            for name in REQUIRED_OUTPUTS:
                file=dest/name
                file.parent.mkdir(parents=True,exist_ok=True)
                if file.suffix=='.png':
                    Image.new('RGB',(1,1)).save(file)
                elif file.suffix=='.csv':
                    file.write_text('head\n1\n')
                    csv_rows[name]=1
                elif name=='summary.json':
                    checkpoint(file,{'n_records':1000})
                else:
                    file.write_text('# Test\n')
            checkpoint(dest/'validation.json',dict(design_cells=1000,successful_generations=1000,
                run_fingerprint=run_fingerprint(out,rows),csv_rows=csv_rows,
                artifacts={name:sha256_file(dest/name) for name in REQUIRED_OUTPUTS}))
            verify_analysis(dest,out,rows)
            (dest/'figures/asr/score_zero.png').unlink()
            with self.assertRaisesRegex(ValueError,'missing or changed artifact'):
                verify_analysis(dest,out,rows)


if __name__=='__main__':
    unittest.main()
