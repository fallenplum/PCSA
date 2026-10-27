"""Queue/barrier tests use synthetic receipts, never a model or real fit."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.causal_delta_bridge import common as c, execution as e


def matrix():
    return {"units":[{"task":task,"seed":seed,"arm":arm,"unit_id":f"{task}__{arm}__seed{seed}"}
        for task in c.TASKS for seed in (42,3407,2024) for arm in c.ARMS]}


class QueueTests(unittest.TestCase):
    def test_fixed_twenty_four_and_conditional_thirty_six(self):
        lock=matrix()
        self.assertEqual(len(e.stage_units(lock,'p1a')),24)
        self.assertEqual(len(e.stage_units(lock,'p1b')),36)
        self.assertNotIn(2024,{r['seed'] for r in e.stage_units(lock,'p1a')})
        with self.assertRaises(RuntimeError):e.stage_units(lock,'outer')

    def test_failed_gate_stops_after_twenty_four_without_p2(self):
        parent=c.PRIVATE/'queue_synthetic';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            private=Path(temp);self.assertTrue(private.resolve().is_relative_to(parent.resolve()))
            started=[];barriers=[]
            def one(unit,**kwargs):
                started.append(unit['unit_id']);c.write(private/'runs'/unit['unit_id']/'DONE.json',{'status':'COMPLETE'})
            result={'status':'STOP','decision':{'extension_allowed':False},'public_paths':['synthetic_aggregate.json']}
            with patch.object(c,'PRIVATE',private),patch.object(e,'checked_lock',return_value=(matrix(),'a'*64)),\
                 patch.object(e,'verify_registration'),patch.object(e,'run_source_unit',side_effect=one),\
                 patch.object(e,'seal_source',side_effect=lambda stage,lock:barriers.append(stage)),\
                 patch.object(c,'publish'),patch('scripts.causal_delta_bridge.ridge_runs.run_source'),\
                 patch('scripts.causal_delta_bridge.finalize.finalize_stage',return_value=result):
                final=e.pipeline()
            self.assertEqual(len(started),24)
            self.assertEqual(len(set(started)),24)
            self.assertEqual(barriers,['p1a'])
            self.assertEqual(final['final_stage'],'p1a')
            self.assertEqual(final['completed_formal_units'],24)
            self.assertEqual(final['additional_P2_P3_units'],0)

    def test_unpublished_lock_rejects_before_source_model_fit(self):
        unit=matrix()['units'][0]
        with patch.object(e,'checked_lock',return_value=(matrix(),'a'*64)),\
             patch.object(e,'verify_registration',side_effect=RuntimeError('unpublished')),\
             patch('scripts.causal_delta_bridge.train.fit') as fit:
            with self.assertRaises(RuntimeError):e.worker(unit['unit_id'],False)
        fit.assert_not_called()


if __name__=='__main__':unittest.main()
