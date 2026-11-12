"""Synthetic-only checks for the frozen Flow diagnostic and its role gate."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import flow_rate_diagnostics as diagnostic
from flow_state_capture import HORIZON_OFFSETS, PROBE_RECORDS, QUERY_RECORDS, capture_flow_cache


class SyntheticDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        weight = torch.full((100525,), 0.4)
        weight[:16] = torch.linspace(.1, 1.6, 16)
        self.weight = nn.Parameter(weight)

    def forward(self, state):
        offset = self.weight[16:].mean()
        return ((state * self.weight[:16]).sum(-1) + offset)[..., None]


class SyntheticFlow(nn.Module):
    """One registered-size synthetic tensor with an explicit linear decoder.

    The first sixteen values set the readout direction. All remaining values
    affect its offset and predicted anchor. This checks the diagnostic math and
    deliberately makes no claim to reproduce the real SRSR architecture.
    """
    def __init__(self):
        super().__init__()
        self.decoder = SyntheticDecoder()
        self.generator_f = nn.Identity()
        self.sr_arm = 'SR-111'
        self.register_buffer('query_records', torch.as_tensor(QUERY_RECORDS))

    def infer(self, raw, point_mask, reference, cutoff=100):
        batch = len(raw)
        state = torch.full((batch, 16), .2, device=raw.device)
        state[1] = 0
        mean = torch.zeros_like(state)
        rate = torch.linspace(.2, 4, 16, device=raw.device)[None].expand_as(state)
        anchor = self.decoder.weight[16:].mean().expand(batch)
        return state, anchor, (rate, mean), {}

    def forward(self, raw, point_mask, reference, query_records=None, cutoff=100):
        state, anchor, (rate, mean), _ = self.infer(raw, point_mask, reference, cutoff)
        query = self.query_records if query_records is None else query_records
        tau = (query.to(raw.dtype) - cutoff) / 1000.
        product = rate[:, None] * tau[None, :, None]
        future = torch.exp(-product) * state[:, None] + (-torch.expm1(-product)) * mean[:, None]
        correction = self.decoder(future).squeeze(-1) - self.decoder(state).squeeze(-1)[:, None]
        return dict(queries=anchor[:, None] + correction, anchor=anchor)


def synthetic_inputs():
    return dict(raw=torch.zeros(2, 100, 2, 150, 3),
                reference=torch.zeros(2, 100, 2, 150, 3),
                point_mask=torch.ones(2, 100, 2, 150, dtype=torch.bool))


def synthetic_arrays(fold='HUST', role='source', seed=31415):
    model = SyntheticFlow().eval()
    cache = capture_flow_cache(model, synthetic_inputs())
    domain = diagnostic.DOMAINS[(diagnostic.DOMAINS.index(fold) + 1) % len(diagnostic.DOMAINS)] if role == 'source' else fold
    ids = np.array([f'synthetic_{fold}_a', f'synthetic_{fold}_b'])
    cache.update(ids=ids, domains=np.array([domain, domain]),
        selected_checkpoint_sha256=np.array(hashlib.sha256(f'{fold}/{seed}'.encode()).hexdigest()),
        scaler_sha256=np.array('a' * 64))
    dense = np.stack([np.interp(np.arange(1, 5001), QUERY_RECORDS, row.astype(np.float64)) for row in cache['queries']])
    true_native = .92 - .00004 * (np.arange(1, 5001) - 100)
    target = np.broadcast_to((true_native - .8) / .2, (2, 5000)).astype(np.float32).copy()
    mask = np.ones((2, 5000), dtype=np.bool_)
    mask[:, :100] = False
    mask[1, 1500:] = False
    target[1, 1500:] = np.nan
    prediction = dict(ids=ids, domains=cache['domains'], query_records=QUERY_RECORDS,
        queries=cache['queries'].astype(np.float64), learned_anchor=cache['learned_anchor'].astype(np.float64),
        prediction=dense, target_encoded=target, score_mask=mask,
        anchor_label_encoded=np.array([.6, np.nan], dtype=np.float32),
        anchor_capacity_state=np.array([1, 0]), scaler_sha256=np.array('a' * 64))
    unit = dict(model='SR111-FLOW', fold=fold, seed=seed, role=role,
                selected_checkpoint_sha256=str(cache['selected_checkpoint_sha256'].item()))
    return model, cache, prediction, unit


class FrozenFlowDiagnosticTests(unittest.TestCase):
    def test_capture_restores_original_bracket_order_and_keeps_weights(self):
        model = SyntheticFlow().eval()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        output = capture_flow_cache(model, synthetic_inputs())
        expected = model(**synthetic_inputs())
        np.testing.assert_array_equal(output['queries'], expected['queries'].detach().numpy())
        np.testing.assert_array_equal(output['learned_anchor'], expected['anchor'].detach().numpy())
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))

    def test_initial_derivative_and_latent_decay(self):
        model, cache, prediction, unit = synthetic_arrays()
        expected = (cache['rate'] * (cache['mean'] - cache['state']) * np.linspace(.1, 1.6, 16)).sum(-1)
        np.testing.assert_allclose(cache['initial_output_derivative_encoded_per_tau'], expected, rtol=2e-7, atol=2e-7)
        points, _ = diagnostic.diagnostic_rows(cache, prediction, unit)
        first = next(row for row in points if row['id'].endswith('_a') and row['horizon'] == 100)
        self.assertGreater(first['lambda_tau_max'], first['lambda_tau_min'])
        self.assertLessEqual(first['latent_relative_gap_analytic_FP64'], 1)
        self.assertGreater(first['latent_relative_gap_analytic_FP64'], 0)
        self.assertAlmostEqual(first['bias'], first['anchor_error'] - first['drop_error'])

    def test_zero_gap_missing_anchor_and_missing_future_are_retained(self):
        _, cache, prediction, unit = synthetic_arrays()
        points, windows = diagnostic.diagnostic_rows(cache, prediction, unit)
        self.assertEqual(len(points), 14)
        zero_gap = [row for row in points if row['id'].endswith('_b')]
        self.assertTrue(all(row['latent_relative_gap_analytic_FP64'] is None for row in zero_gap))
        self.assertTrue(all(row['anchor_support'] == 0 and row['true_drop'] is None for row in zero_gap))
        unsupported = [row for row in zero_gap if row['horizon'] >= 2000]
        self.assertTrue(all(row['future_support'] == 0 and row['MAE'] is None for row in unsupported))
        self.assertTrue(any(row['id'].endswith('_b') for row in windows))

    def test_partial_zero_gap_seed_denominator_is_explicit(self):
        _, cache, prediction, unit = synthetic_arrays()
        row = diagnostic.diagnostic_rows(cache, prediction, unit)[0][0]
        rows = [dict(row, seed=seed, latent_relative_gap_analytic_FP64=None if index == 0 else .5)
                for index, seed in enumerate(diagnostic.SEEDS)]
        averaged = diagnostic.average_seeds(rows, 'horizon')[0]
        self.assertEqual(averaged['latent_relative_gap_analytic_FP64_defined_seed_count'], 2)
        self.assertEqual(averaged['latent_relative_gap_analytic_FP64'], .5)

    def test_target_gate_blocks_before_any_array_decode(self):
        units = [dict(model='SR111-FLOW', fold=fold, seed=seed, role='target')
                 for fold in diagnostic.DOMAINS for seed in diagnostic.SEEDS]
        with patch.object(np, 'load', side_effect=AssertionError('ARRAY_DECODE_BEFORE_GATE')) as trap:
            with self.assertRaisesRegex(ValueError, 'NEW_SOURCE_SELECTION_GATE_REQUIRED'):
                diagnostic.authenticate_units({'units': units}, Path('.'), 'target')
            trap.assert_not_called()

    def test_selected_identity_and_saved_query_mismatch_fail_closed(self):
        _, cache, prediction, unit = synthetic_arrays()
        wrong = copy.deepcopy(cache)
        wrong['selected_checkpoint_sha256'] = np.array('f' * 64)
        with self.assertRaisesRegex(ValueError, 'CHECKPOINT_BINDING_CHANGED'):
            diagnostic.validate_arrays(wrong, prediction, unit)
        wrong = copy.deepcopy(cache)
        wrong['queries'][0, 0] = np.nextafter(wrong['queries'][0, 0], np.float32(np.inf))
        with self.assertRaises(AssertionError):
            diagnostic.validate_arrays(wrong, prediction, unit)

    def test_source_and_sealed_target_full_synthetic_thirty_unit_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            units = []
            for role in ('source', 'target'):
                for fold in diagnostic.DOMAINS:
                    for seed in diagnostic.SEEDS:
                        _, cache, prediction, unit = synthetic_arrays(fold, role, seed)
                        prefix = f'{role}_{fold}_{seed}'
                        cache_path = root / (prefix + '_cache.npz')
                        prediction_path = root / (prefix + '_prediction.npz')
                        np.savez_compressed(cache_path, **cache)
                        np.savez_compressed(prediction_path, **prediction)
                        unit.update(cache=dict(path=cache_path.name, sha256=diagnostic.sha(cache_path)),
                                    prediction=dict(path=prediction_path.name, sha256=diagnostic.sha(prediction_path)))
                        units.append(unit)
            seal_path = root / 'source_seal.json'
            seal_path.write_text(json.dumps(dict(status=diagnostic.SOURCE_SEAL_STATUS,
                target_used_for_selection=False, target_scored=False, completed_source_fit_count=360)), encoding='utf-8')
            manifest = dict(units=units,
                source_selection_seal=dict(path=seal_path.name, sha256=diagnostic.sha(seal_path)))
            manifest_path = root / 'manifest.json'
            manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
            for role in ('source', 'target'):
                output = diagnostic.run(manifest_path, role, root / 'public' / role, root / 'private' / role)
                self.assertEqual(output['units'], 30)
                self.assertEqual(output['cell_seed_point_rows'], 420)
                self.assertEqual(output['three_seed_cell_contexts'], 20)
                self.assertEqual(output['optimizer_updates'], 0)
                public_csv = (root / 'public' / role / 'FLOW_FIXED_HORIZON_DOMAIN_PROFILE.csv').read_text(encoding='utf-8-sig')
                self.assertNotIn('synthetic_', public_csv)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FrozenFlowDiagnosticTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    receipt = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures),
        synthetic_only=True, real_battery_arrays_read=0, server_accesses=0,
        optimizer_updates=0, source_and_target_synthetic_roles=30)
    here = Path(__file__).resolve().parent
    receipt['code_sha256'] = {name: diagnostic.sha(here / name) for name in
        ('flow_state_capture.py', 'flow_rate_diagnostics.py', 'test_flow_rate_diagnostics.py')}
    (here / 'FLOW_DIAGNOSTIC_SYNTHETIC_ACCEPTANCE.json').write_text(
        json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
