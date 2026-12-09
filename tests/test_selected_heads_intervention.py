"""Exercise the multi-layer prefill path with a randomly initialized CPU Llama."""
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from scripts.evaluate_selected_heads_intervention import (
    CONDITIONS, GENERATION, HIGH, LAYERS, checkpoint, diagnostics,
    first_difference, generation, raw_step_metrics,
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


if __name__=='__main__':
    unittest.main()
