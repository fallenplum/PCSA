"""Checkpoint and forward-input contracts; zero optimizer updates."""
import random
import unittest
import numpy as np
import torch
from scripts.causal_delta_bridge.train import FEATURE_KEYS,capture_rng,restore_rng,nested_hash,to_device


class TrainingContracts(unittest.TestCase):
    def test_rng_restoration_reproduces_next_data_order_and_random_draws(self):
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        generator=torch.Generator().manual_seed(42)
        state=capture_rng(generator,torch.device('cpu'));signature=nested_hash(state)
        expected=(random.random(),np.random.random(),torch.rand(3),torch.randperm(17,generator=generator))
        restore_rng(state,generator,torch.device('cpu'))
        self.assertEqual(signature,nested_hash(capture_rng(generator,torch.device('cpu'))))
        actual=(random.random(),np.random.random(),torch.rand(3),torch.randperm(17,generator=generator))
        self.assertEqual(actual[0],expected[0]);self.assertEqual(actual[1],expected[1])
        torch.testing.assert_close(actual[2],expected[2],rtol=0,atol=0)
        torch.testing.assert_close(actual[3],expected[3],rtol=0,atol=0)

    def test_target_future_length_and_identity_are_not_forward_inputs(self):
        self.assertEqual(FEATURE_KEYS,('RAW','physical','soh_mask','anchor','point_mask'))
        class Pack(dict):
            def __getitem__(self,key):
                if key not in FEATURE_KEYS:raise AssertionError('future field read')
                return super().__getitem__(key)
        pack=Pack({k:np.ones((2,1),np.float32) for k in FEATURE_KEYS})
        result=to_device(pack,np.array([1]),torch.device('cpu'))
        self.assertEqual(len(result),5)
        self.assertTrue(all(r.shape==(1,1) for r in result))


if __name__=='__main__':unittest.main()
