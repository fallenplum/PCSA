"""Finite synthetic checks without real arrays, checkpoints or optimizer steps."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from scripts.viq10lodo_representation_head_mechanism_v1.heads import (
    BHead, HEAD_PARAMETERS, head_name,
)
from scripts.viq10lodo_representation_head_mechanism_v1 import probe
from scripts.state_dynamics_shared_flow.model import Generator, flow
from scripts.pm16_flow_vs_query.model import SharedTimeQuery


def synthetic_head(kind, seed=123):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if kind == "DIRECT":
            return BHead(kind, direct_head=nn.Linear(128, 128))
        state = nn.Sequential(nn.Linear(128, 40), nn.GELU(), nn.Linear(40, 16))
        condition = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 16))
        generator = Generator(16)
        decoder = (nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 1, bias=False))
                   if kind == "FLOW" else
                   nn.Sequential(nn.Linear(50, 22), nn.GELU(), nn.Linear(22, 1, bias=False)))
        return BHead(kind, state_projection=state, condition_pool=condition,
                     generator_f=generator, decoder=decoder)


class HeadChecks(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(46)
        self.summary = torch.randn(4, 128, generator=generator)
        self.anchor = torch.randn(4, generator=generator)

    def test_parameter_counts_and_all_parameter_gradient_paths(self):
        for kind in HEAD_PARAMETERS:
            model = synthetic_head(kind)
            self.assertEqual(sum(p.numel() for p in model.parameters()), HEAD_PARAMETERS[kind])
            result = model(self.summary, self.anchor)
            self.assertEqual(tuple(result['queries'].shape), (4, 128))
            self.assertIs(result['anchor'], self.anchor)
            target = torch.linspace(-0.5, 0.8, 128)[None]
            (result['queries'] - target).square().mean().backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, (kind, name))
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()), (kind, name))
                self.assertGreater(float(parameter.grad.abs().sum()), 0, (kind, name))

    def test_flow_exact_inherited_formula_and_zero_time(self):
        model = synthetic_head("FLOW")
        query = torch.tensor([100, 101, 300, 5000])
        actual = model(self.summary, self.anchor, query_records=query)['queries']
        condition = model.condition_pool(self.summary)
        state = model.state_projection(self.summary).tanh()
        rate, mean = model.generator_f(condition)
        tau = (query.to(self.summary.dtype) - 100) / 1000.
        future = flow(state[:, None], tau[None, :, None], (rate[:, None], mean[:, None]))
        correction = model.decoder(future).squeeze(-1) - model.decoder(state).squeeze(-1)[:, None]
        expected = self.anchor[:, None] + torch.where((query == 100)[None], 0., correction)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[:, 0], self.anchor, rtol=0, atol=0)

    def test_query_exact_shared_time_readout_and_zero_time(self):
        model = synthetic_head("QUERY")
        query = torch.tensor([60, 101, 1100, 5000])
        actual = model(self.summary, self.anchor, cutoff=60, query_records=query)['queries']
        state = model.state_projection(self.summary).tanh()
        theta = model.generator_f(model.condition_pool(self.summary))
        expected = SharedTimeQuery.readout(model, state, self.anchor, theta, query, 60)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[:, 0], self.anchor, rtol=0, atol=0)

    def test_fixed_direct_head_and_permutation(self):
        model = synthetic_head("DIRECT")
        expected = self.anchor[:, None] + model.direct_head(self.summary)
        actual = model(self.summary, self.anchor)['queries']
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        permutation = torch.arange(128 - 1, -1, -1)
        permuted = model(self.summary, self.anchor, query_records=model.query_records[permutation])['queries']
        torch.testing.assert_close(permuted, actual[:, permutation], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            model(self.summary, self.anchor, query_records=torch.tensor([100]))

    def test_frozen_inputs_and_registration(self):
        for kind in HEAD_PARAMETERS:
            model = synthetic_head(kind)
            with self.assertRaises(ValueError):
                model(self.summary.clone().requires_grad_(), self.anchor)
            with self.assertRaises(ValueError):
                model(self.summary, self.anchor.clone().requires_grad_())
            with self.assertRaises(ValueError):
                model(self.summary, self.anchor, cutoff=20)
            self.assertEqual(head_name('B-FLOW-' + kind), kind)
        with self.assertRaises(ValueError):
            head_name('B-UNKNOWN-FLOW')

    def test_batch_partition_query_order_and_state_immutability(self):
        for kind in HEAD_PARAMETERS:
            model = synthetic_head(kind).eval()
            before = deepcopy(model.state_dict())
            full = model(self.summary, self.anchor)['queries']
            pieces = torch.cat([model(self.summary[i:i+2], self.anchor[i:i+2])['queries']
                                for i in range(0, 4, 2)])
            torch.testing.assert_close(full, pieces, rtol=1e-5, atol=1e-6)
            order = torch.randperm(128, generator=torch.Generator().manual_seed(93))
            actual = model(self.summary, self.anchor, query_records=model.query_records[order])['queries']
            torch.testing.assert_close(actual, full[:, order], rtol=1e-5, atol=1e-6)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)


class ProbeChecks(unittest.TestCase):
    def setUp(self):
        self.generator = np.random.default_rng(731)
        self.x = self.generator.normal(size=(240, 128))
        self.y = 0.3 + 0.4 * self.x[:, 0] - 0.2 * self.x[:, 4]

    def test_objective_stationarity_and_fixed_regularization(self):
        model = probe.fit(self.x, self.y)
        z = probe.standardized(self.x, model)
        residual = probe.predict(model, self.x) - self.y
        gradient = z.T @ residual / len(self.y) + probe.RIDGE_LAMBDA * model['coefficient']
        np.testing.assert_allclose(gradient, 0.0, rtol=0, atol=3e-15)
        self.assertLess(abs(residual.mean()), 1e-15)
        self.assertEqual(model['ridge_lambda'], 1e-3)
        self.assertEqual(model['coefficient'].dtype, np.float64)

    def test_valid_anchor_rows_only_and_missing_label_mask(self):
        mask = np.arange(len(self.x)) % 3 != 0
        x, y = self.x.copy(), self.y.copy()
        x[~mask] = np.nan
        y[~mask] = np.nan
        actual = probe.fit(x, y, mask)
        expected = probe.fit(self.x[mask], self.y[mask])
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])

    def test_train_constant_columns_zero_in_every_role(self):
        x = self.x.copy()
        x[:, 7] = 12.0
        x[:, 9] = np.tile([-0.5e-8, 0.5e-8], len(x) // 2)
        model = probe.fit(x, self.y)
        self.assertFalse(model['active_columns'][7])
        self.assertFalse(model['active_columns'][9])
        baseline = probe.predict(model, x)
        changed = x.copy()
        changed[:, 7] = np.nan
        changed[:, 9] = np.inf
        np.testing.assert_array_equal(probe.predict(model, changed), baseline)
        np.testing.assert_array_equal(model['coefficient'][[7, 9]], [0.0, 0.0])
        boundary = np.zeros((2, 128), dtype=np.float64)
        boundary[:, 9] = [-1e-8, 1e-8]
        boundary_model = probe.fit(boundary, np.array([0.0, 1.0]))
        self.assertEqual(boundary_model['feature_std'][9], probe.CONSTANT_COLUMN_THRESHOLD)
        self.assertFalse(boundary_model['active_columns'][9])

    def test_all_constant_intercept_and_serialized_replay(self):
        model = probe.fit(np.ones_like(self.x), self.y)
        self.assertEqual(model['active_features'], 0)
        np.testing.assert_array_equal(probe.predict(model, self.x), np.full(len(self.x), self.y.mean()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'synthetic_probe.npz'
            np.savez(path, **model)
            with np.load(path, allow_pickle=False) as saved:
                restored = {key: saved[key] for key in saved.files}
            np.testing.assert_array_equal(probe.predict(restored, self.x), probe.predict(model, self.x))

    def test_row_permutation_equivalence_and_invalid_support(self):
        expected = probe.predict(probe.fit(self.x, self.y), self.x)
        order = self.generator.permutation(len(self.x))
        actual = probe.predict(probe.fit(self.x[order], self.y[order]), self.x)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)
        with self.assertRaises(ValueError):
            probe.fit(self.x, self.y, np.zeros(len(self.x), dtype=np.bool_))
        with self.assertRaises(ValueError):
            probe.fit(self.x, self.y, np.ones(len(self.x), dtype=np.int64))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    path = root / 'report/viq_only_10lodo_representation_head_mechanism_v1/HEAD_PROBE_SYNTHETIC_ACCEPTANCE.json'
    path.unlink(missing_ok=True)
    suite = unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromTestCase(HeadChecks),
        unittest.defaultTestLoader.loadTestsFromTestCase(ProbeChecks),
    ])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun != 11:
        raise SystemExit(1)
    evidence = dict(status='PASS_SYNTHETIC_FROZEN_HEAD_AND_LINEAR_PROBE', tests=result.testsRun,
        target_arrays_read=0, real_checkpoint_archives_read=0, optimizer_updates=0,
        true_anchor_used_as_future_input=False,
        head_parameters=HEAD_PARAMETERS, ridge_lambda=probe.RIDGE_LAMBDA,
        constant_column_threshold=probe.CONSTANT_COLUMN_THRESHOLD,
        source_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                       for name in ('heads.py', 'probe.py', 'test_heads_probe.py')})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(evidence))
