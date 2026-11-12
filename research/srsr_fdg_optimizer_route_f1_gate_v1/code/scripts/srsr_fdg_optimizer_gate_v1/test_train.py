"""Synthetic regressions for denominators, client aggregation and Adam resume."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
torch.set_num_threads(2)
PACKAGE = 'fdg_train_cpu_regression_package'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(HERE)]
sys.modules[PACKAGE] = package


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_batch_losses(output, target, mask, anchor, anchor_mask, future_denominator, anchor_denominator):
    future = (torch.where(mask, output['queries'], 0.) - torch.where(mask, target, 0.)).square().sum()
    anchor_loss = (torch.where(anchor_mask, output['anchor'], 0.) - torch.where(anchor_mask, anchor, 0.)).square().sum()
    future = future / max(1, future_denominator)
    anchor_loss = anchor_loss / max(1, anchor_denominator)
    return future + anchor_loss, future, anchor_loss


c = load(PACKAGE + '.common', HERE / 'common.py')
load(PACKAGE + '.optimizers', HERE / 'optimizers.py')
load(PACKAGE + '.diagnostics', HERE / 'diagnostics.py')
data_stub = types.ModuleType(PACKAGE + '.data')
data_stub.load_context = lambda *args: None
sys.modules[PACKAGE + '.data'] = data_stub
batch_stub = types.ModuleType('scripts.mamba_flow_fair_confirmation.train')
batch_stub.batch_losses = synthetic_batch_losses
metrics_stub = types.ModuleType('scripts.signal_only_4lodo_epo')
metrics_stub.metrics = types.SimpleNamespace()
with patch.dict(sys.modules, {'scripts.mamba_flow_fair_confirmation.train': batch_stub,
                              'scripts.signal_only_4lodo_epo': metrics_stub}):
    t = load(PACKAGE + '.train', HERE / 'train.py')
    a = load(PACKAGE + '.acceptance', HERE / 'acceptance.py')


class SyntheticModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor_weight = torch.nn.Parameter(torch.tensor([.2], dtype=torch.float64))
        self.anchor_bias = torch.nn.Parameter(torch.tensor([.1], dtype=torch.float64))
        self.slope = torch.nn.Parameter(torch.tensor([-.05], dtype=torch.float64))
        self.dropout = torch.nn.Dropout(0.)
        self.register_buffer('query_records', torch.as_tensor(c.QUERY.copy()))

    def forward(self, raw, reference, point_mask, cutoff=100, query_records=None):
        allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff
        mask = point_mask & allowed
        safe = torch.where(mask[..., None], raw + .1 * reference, 0.)
        signal = safe.sum((1, 2, 3, 4)) / (mask.sum((1, 2, 3)) * 3).clamp_min(1)
        signal = self.dropout(signal)
        anchor = self.anchor_weight * signal + self.anchor_bias
        query = self.query_records if query_records is None else torch.as_tensor(query_records)
        tau = (query.to(raw.dtype) - cutoff) / 1000.
        return dict(queries=anchor[:, None] + self.slope * tau[None], anchor=anchor)


def synthetic_pack(count=17, domains=None):
    rng = np.random.default_rng(20261113)
    raw = rng.normal(size=(count, 100, 2, 2, 3)).astype(np.float32)
    mask = rng.random((count, 100, 2, 2)) > .15
    raw[~mask] = np.nan
    reference = np.where(mask[..., None], np.nan_to_num(raw) / 2, np.float32(0))
    target = np.broadcast_to(np.linspace(.95, .55, 5000, dtype=np.float32), (count, 5000)).copy()
    target += np.arange(count, dtype=np.float32)[:, None] / 100
    loss_mask = rng.random((count, 5000)) > .25
    loss_mask[:, :100] = True
    capacity = loss_mask.astype(np.int8)
    capacity[::4, 39] = 0
    target[~loss_mask] = np.nan
    anchor_state = np.ones(count, np.int8)
    anchor_state[::3] = 0
    anchor = target[:, 99].copy()
    anchor[anchor_state != 1] = np.nan
    return dict(ids=np.asarray([f'SYNTHETIC_{index:03}' for index in range(count)]),
                domains=np.asarray(domains if domains is not None else ['A'] * count),
                raw=raw, reference=reference, point_mask=mask, target_encoded=target,
                loss_mask=loss_mask, score_mask=loss_mask.copy(), capacity_state=capacity,
                anchor_label_encoded=anchor, anchor_capacity_state=anchor_state)


class TrainingRegressions(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix='fdg_train_synthetic_', dir=HERE))

    def tearDown(self):
        assert self.directory.parent == HERE and self.directory.name.startswith('fdg_train_synthetic_')
        shutil.rmtree(self.directory)

    def test_01_microbatch_whole_batch_denominators_match_independent_loss(self):
        pack, index = synthetic_pack(), np.arange(17)
        model = SyntheticModel()
        gradient, loss, counts = t.objective_gradient(model, pack, index, 2024, 'F', 'P', 'A', 2, 1,
                                                      'cpu', training=False, auxiliary_cutoff=40)
        manual, expected_loss, expected_counts = a.manual_full_gradient(model, pack, index, 'cpu', cutoff=40)
        self.assertEqual(counts, expected_counts)
        self.assertAlmostEqual(loss, expected_loss, places=12)
        self.assertGreater(counts['main_query_labels'], 0)
        self.assertEqual(counts['main_query_labels'], int(pack['loss_mask'][:, c.QUERY - 1].sum()))
        for name in gradient:
            torch.testing.assert_close(gradient[name], manual[name], rtol=1e-12, atol=1e-12)
        self.assertFalse(model.training)

    def test_02_auxiliary_order_uses_successful_step_and_not_tags_or_seeds(self):
        pack, model, index = synthetic_pack(2), SyntheticModel(), np.arange(2)
        expected = {(0, 0): 40, (0, 1): 60, (0, 2): 80, (1, 0): 80, (1, 1): 40}
        for (round_index, step), cutoff in expected.items():
            for seed, client, context in ((2024, 'A', 'proxy'), (3407, 'OTHER', 'full')):
                _, _, counts = t.objective_gradient(model, pack, index, seed, 'F', context, client,
                    round_index, step, 'cpu', training=False)
                self.assertEqual(counts['auxiliary_cutoff'], cutoff)
        _, _, explicit = t.objective_gradient(model, pack, index, 1234, 'F', 'P', 'TAG', 1, 0,
                                              'cpu', training=False, auxiliary_cutoff=40)
        self.assertEqual(explicit['auxiliary_cutoff'], 40)

    def test_03_eval_gradient_stays_deterministic_and_labels_are_separate(self):
        pack, model, index = synthetic_pack(2), SyntheticModel(), np.arange(2)
        model.dropout.p = .8
        first, _, _ = t.objective_gradient(model, pack, index, 2024, 'F', 'P', 'A', 0, 0,
                                           'cpu', training=False, auxiliary_cutoff=40)
        second, _, _ = t.objective_gradient(model, pack, index, 3407, 'F', 'P', 'B', 99, 99,
                                            'cpu', training=False, auxiliary_cutoff=40)
        self.assertTrue(all(torch.equal(first[name], second[name]) for name in first))
        self.assertFalse(any(module.training for module in model.modules()))
        original = c.inputs(pack, index, 'cpu')
        poisoned = dict(pack, target_encoded=np.full_like(pack['target_encoded'], np.nan),
                        score_mask=np.zeros_like(pack['score_mask']), domains=np.asarray(['PRIVATE'] * 2))
        changed = c.inputs(poisoned, index, 'cpu')
        self.assertEqual(set(original), {'raw', 'reference', 'point_mask'})
        for name in original:
            torch.testing.assert_close(original[name], changed[name], rtol=0, atol=0, equal_nan=True)

    def full_context(self):
        domains = [name for count, name in enumerate('ABCDEFGHI', start=1) for _ in range(count)]
        return synthetic_pack(len(domains), domains)

    def patches(self, root, pack, *, rounds, steps):
        patches = dict(PRIVATE=root / 'private', PUBLIC=root / 'public', REPORT=root / 'report',
                       ROUNDS=rounds, LOCAL_STEPS=steps)
        def score(query, data):
            number = float(np.abs(query).mean()) + 1
            return dict(full=dict(MAPE=number, point_MAPE=number)), []
        return (patch.multiple(c, **patches),
                patch.object(c, 'verify_lock', return_value='SYNTHETIC_LOCK'),
                patch.object(c, 'build', side_effect=lambda architecture, seed, device: (SyntheticModel(), dict(synthetic=True))),
                patch.object(t, 'load_context', side_effect=lambda *args: pack),
                patch.object(t, 'score_predictions', side_effect=score))

    def fit_in(self, root, pack, row, *, rounds, steps, interrupt=False):
        first, second, third, fourth, fifth = self.patches(root, pack, rounds=rounds, steps=steps)
        original_save = c.atomic_torch
        stopped = [False]
        class SyntheticInterruption(RuntimeError):
            pass
        def save(path, value):
            original_save(path, value)
            if (interrupt and not stopped[0] and Path(path).name == 'last.pt'
                    and value['optimizer_updates'] == 1):
                stopped[0] = True
                raise SyntheticInterruption('SAVED_CPU_ADAM_STATE_THEN_INTERRUPT')
        with first, second, third, fourth, fifth, patch.object(c, 'atomic_torch', side_effect=save):
            if interrupt:
                with self.assertRaises(SyntheticInterruption):
                    t.fit(row, 'cpu')
                return None
            return t.fit(row, 'cpu')

    def test_04_central_step_aggregates_client_objectives_by_training_battery_weights(self):
        pack = self.full_context()
        row = dict(phase='formal', fold='RWTH', architecture='SR-111', seed=2024,
                   arm='CENT_SGD', lr=.003, selected_round=1)
        expected = SyntheticModel()
        aggregate = {name: torch.zeros_like(value) for name, value in expected.named_parameters()}
        with patch.object(c, 'LOCAL_STEPS', 1):
            for client, indices in c.clients(pack).items():
                batch = t.batch_indices(indices, 2024, 'RWTH', 'full', client, 0, 0)
                gradient, _, _ = t.objective_gradient(expected, pack, batch, 2024, 'RWTH', 'full',
                                                       client, 0, 0, 'cpu', training=False)
                for name in aggregate:
                    aggregate[name].add_(gradient[name], alpha=len(indices) / len(pack['ids']))
        t.apply_sgd(expected, aggregate, row['lr'])
        root = self.directory / 'weighted'
        receipt = self.fit_in(root, pack, row, rounds=1, steps=1)
        selected = torch.load(root / 'private/fits' / c.unit_name(row) / 'selected.pt', weights_only=False)
        for name, value in expected.state_dict().items():
            torch.testing.assert_close(selected['global_model'][name], value, rtol=0, atol=0)
        self.assertEqual(receipt['optimizer_updates'], 1)
        self.assertEqual(receipt['gradient_equivalents'], 9)
        self.assertEqual(receipt['sample_presentations'], 9 * 32)

    def test_05_cpu_adam_checkpoint_resume_reproduces_model_and_moments(self):
        pack = self.full_context()
        row = dict(phase='formal', fold='RWTH', architecture='SR-111', seed=2024,
                   arm='CENT_ADAM0', lr=.001, selected_round=2)
        baseline, resumed = self.directory / 'baseline', self.directory / 'resumed'
        complete = self.fit_in(baseline, pack, row, rounds=2, steps=2)
        self.fit_in(resumed, pack, row, rounds=2, steps=2, interrupt=True)
        recovered = self.fit_in(resumed, pack, row, rounds=2, steps=2)
        name = c.unit_name(row)
        first = torch.load(baseline / 'private/fits' / name / 'last.pt', map_location='cpu', weights_only=False)
        second = torch.load(resumed / 'private/fits' / name / 'last.pt', map_location='cpu', weights_only=False)
        for key in ('optimizer_updates', 'gradient_equivalents', 'sample_presentations', 'labels', 'best_round'):
            self.assertEqual(first[key], second[key])
        self.assertEqual(complete['selected_sha256'], recovered['selected_sha256'])
        for parameter in first['global_model']:
            self.assertTrue(torch.equal(first['global_model'][parameter], second['global_model'][parameter]))
        for parameter, slots in first['adam_optimizer']['state'].items():
            for name, value in slots.items():
                self.assertTrue(torch.equal(value, second['adam_optimizer']['state'][parameter][name]))
                self.assertEqual(second['adam_optimizer']['state'][parameter][name].device.type, 'cpu')
        first_grad, _, _ = t.objective_gradient(SyntheticModel(), pack, np.arange(2), 2024,
            'F', 'full', 'A', 0, 0, 'cpu', training=False)
        model = SyntheticModel()
        model.load_state_dict(second['global_model'])
        other = SyntheticModel()
        other.load_state_dict(first['global_model'])
        restored_gradient, _, _ = t.objective_gradient(model, pack, np.arange(2), 2024,
            'F', 'full', 'A', 0, 0, 'cpu', training=False)
        expected_gradient, _, _ = t.objective_gradient(other, pack, np.arange(2), 2024,
            'F', 'full', 'A', 0, 0, 'cpu', training=False)
        self.assertEqual(set(first_grad), set(restored_gradient))
        self.assertTrue(all(torch.equal(restored_gradient[name], expected_gradient[name]) for name in restored_gradient))


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TrainingRegressions))
    receipt = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests_run=result.testsRun,
                   failures=len(result.failures), errors=len(result.errors),
                   real_training_or_labels_read=0, source_or_target_archive_reads=0,
                   train_sha256=hashlib.sha256((HERE / 'train.py').read_bytes()).hexdigest(),
                   common_sha256=hashlib.sha256((HERE / 'common.py').read_bytes()).hexdigest(),
                   test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    destination = HERE.parent / 'private/TRAIN_SYNTHETIC_ACCEPTANCE.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
