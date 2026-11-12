"""Synthetic collector checks with no private checkpoints or dataset access."""
from __future__ import annotations

from contextlib import nullcontext
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
PACKAGE = '_synthetic_frozen_collector_package'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(HERE)]
sys.modules[PACKAGE] = package
common = types.ModuleType(PACKAGE + '.common')
io = types.ModuleType(PACKAGE + '.io')
sys.modules[PACKAGE + '.common'] = common
sys.modules[PACKAGE + '.io'] = io
spec = importlib.util.spec_from_file_location(PACKAGE + '.collector', HERE / 'collector.py')
collector = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = collector
spec.loader.exec_module(collector)


def tensor_state_hash(state):
    hasher = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous().numpy()
        hasher.update(name.encode())
        hasher.update(str(value.dtype).encode())
        hasher.update(str(value.shape).encode())
        hasher.update(value.tobytes())
    return hasher.hexdigest()


def dense(queries):
    return np.stack([np.interp(np.arange(1, 5001), common.QUERY, row) for row in queries])


class SyntheticPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(-.003, .003, 16 * 128).reshape(16, 128))

    def forward(self, summary):
        return nn.functional.linear(summary, self.weight)


class SyntheticDecoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        weight = torch.full((size,), .4)
        weight[:16] = torch.linspace(.01, .16, 16)
        self.weight = nn.Parameter(weight)

    def forward(self, value):
        return ((value * self.weight[:16]).sum(-1) + self.weight[16:].mean())[..., None]


class SyntheticFrozenEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.condition_pool = SyntheticPool()
        self.decoder = SyntheticDecoder(collector.PARAMETERS[encoder] - 16 * 128)
        self.generator_f = nn.Identity()
        self.sr_arm = 'SR-111'
        self.register_buffer('query_records', torch.as_tensor(common.QUERY))

    def infer(self, raw, point_mask, reference, cutoff=100):
        allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff
        mask = point_mask & allowed
        safe = torch.where(mask[..., None], raw, 0.)
        safe_reference = torch.where(mask[..., None], reference, 0.)
        mean = (safe.sum((1, 2, 3, 4)) + .1 * safe_reference.sum((1, 2, 3, 4))) / (
            3 * mask.sum((1, 2, 3)).clamp_min(1))
        summary = mean[:, None] + torch.arange(128, device=raw.device)[None] / 1000
        condition = self.condition_pool(summary)
        state = condition.tanh()
        anchor = condition.mean(-1) + self.decoder.weight[16:].mean()
        rate = torch.nn.functional.softplus(condition) + 1e-4
        position = (-condition).tanh()
        return state, anchor, (rate, position), {}

    def forward(self, raw, point_mask, reference, cutoff=100):
        state, anchor, (rate, mean), _ = self.infer(raw, point_mask, reference, cutoff)
        tau = (self.query_records.to(raw.dtype) - cutoff) / 1000
        product = rate[:, None] * tau[None, :, None]
        future = torch.exp(-product) * state[:, None] + (-torch.expm1(-product)) * mean[:, None]
        correction = self.decoder(future).squeeze(-1) - self.decoder(state).squeeze(-1)[:, None]
        return dict(queries=anchor[:, None] + correction, anchor=anchor)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n', encoding='utf-8')


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def save_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)


class CollectorChecks(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        common.ROOT = self.root
        common.STAGE = 'synthetic_collector'
        common.PRIVATE = self.root / '.cache' / 'synthetic_collector'
        common.PUBLIC = self.root / 'results' / 'synthetic_collector'
        common.REPORT = self.root / 'report' / 'synthetic_collector'
        common.FOLDS = ('HUST', 'ISU_ILCC')
        common.ENCODERS = ('FLOW', 'DIRECT', 'QUERY')
        common.SEEDS = (31415, 2024, 1234)
        common.CUTOFFS = (40, 60, 80, 100)
        common.QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
        common.sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        common.read = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
        common.write = save_json
        common.save_npz = save_npz
        common.arrays = arrays
        common.process_lock = lambda path: nullcontext()
        common.math_flags = lambda: torch.set_num_threads(2)
        common.verify_source_seal = lambda: dict(status='SYNTHETIC_SEALED')
        common.cache_paths = lambda encoder, fold, seed, role: (
            common.PRIVATE / 'representations' / f'{encoder}__{fold}__seed{seed}' / (role + '.npz'),
            common.PRIVATE / 'representations' / f'{encoder}__{fold}__seed{seed}' / (role + '.json'))
        io.ARCHIVE_FIELDS = ('target_encoded', 'score_mask', 'legacy_score_mask', 'ids', 'domains',
            'loss_mask', 'anchor_label_encoded', 'anchor_capacity_state', 'scaler_sha256', 'query_records')
        io.OPTIONAL_SUPERVISION_FIELDS = ('original_target_mask',)
        io.validate_output = lambda output, count: np.testing.assert_array_equal(output['prediction'], dense(output['queries']))
        io.archive_prediction = lambda path, output, supervision: save_npz(path, **dict(output,
            **{name: supervision[name] for name in io.ARCHIVE_FIELDS},
            **{name: supervision[name] for name in io.OPTIONAL_SUPERVISION_FIELDS if name in supervision}))
        self.patchers = [patch.object(collector, 'state_hash', tensor_state_hash),
                         patch.object(collector, 'build_original', self.build_original)]
        for patcher in self.patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        metric_module = types.ModuleType('scripts.signal_only_4lodo_epo.metrics')
        metric_module.dense_from_queries = dense
        previous = sys.modules.get('scripts.signal_only_4lodo_epo.metrics')
        sys.modules['scripts.signal_only_4lodo_epo.metrics'] = metric_module
        self.addCleanup(lambda: sys.modules.pop('scripts.signal_only_4lodo_epo.metrics', None)
                        if previous is None else sys.modules.__setitem__('scripts.signal_only_4lodo_epo.metrics', previous))
        self.bindings = {}
        common.binding = lambda encoder, fold, seed: self.bindings[encoder, fold, seed]
        self.pack = self.make_pack()
        common.base = types.SimpleNamespace(load_data=self.load_pack)
        common.load_supervision = self.load_supervision

    def make_pack(self):
        count = 3
        raw = np.arange(count * 100 * 2 * 150 * 3, dtype=np.float32).reshape(count, 100, 2, 150, 3) / np.float32(100000)
        mask = np.ones(raw.shape[:-1], dtype=np.bool_)
        mask[:, :, :, -3:] = False
        raw[~mask] = np.nan
        score = np.ones((count, 5000), dtype=np.bool_)
        score[:, :100] = False
        return dict(raw=raw, reference=raw / np.float32(2), point_mask=mask,
            ids=np.array(['synthetic_a', 'synthetic_b', 'synthetic_c']), domains=np.array(['ISU_ILCC'] * count),
            query_records=common.QUERY.copy(), scaler_sha256=np.array('c' * 64),
            target_encoded=np.full((count, 5000), .6, dtype=np.float32), score_mask=score,
            legacy_score_mask=score.copy(), loss_mask=score.copy(), original_target_mask=score.copy(),
            anchor_label_encoded=np.full(count, .6, dtype=np.float32), anchor_capacity_state=np.ones(count, dtype=np.int8))

    def load_pack(self, fold, role, **kwargs):
        pack = copy.deepcopy(self.pack)
        if role == 'test':
            pack['domains'] = np.array([fold] * len(pack['ids']))
        return pack

    def load_supervision(self, fold, role):
        pack = self.load_pack(fold, role)
        return {name: pack[name] for name in (*io.ARCHIVE_FIELDS, *io.OPTIONAL_SUPERVISION_FIELDS)}

    def build_original(self, encoder, seed):
        model = SyntheticFrozenEncoder(encoder)
        return model, dict(initial_state_sha256=tensor_state_hash(model.state_dict()))

    def register(self, encoder='DIRECT', *, source_shift=0.0, partial=False):
        common.math_flags()
        fold, seed = 'HUST', 31415
        initial, metadata = self.build_original(encoder, seed)
        selected = copy.deepcopy(initial)
        with torch.no_grad():
            selected.condition_pool.weight.add_(.0001)
        selected.eval()
        folder = self.root / 'historical' / encoder
        folder.mkdir(parents=True)
        selected_path = folder / 'selected.pt'
        torch.save(dict(model=selected.state_dict(), state=dict(update=100),
                        unit=dict(fold=fold, seed=seed), initial_state_sha256=metadata['initial_state_sha256']), selected_path)
        fit = dict(status='COMPLETE', unit=dict(fold=fold, seed=seed), selected_update=100,
            selected_checkpoint_sha256=common.sha(selected_path), target_used_for_selection=False,
            build=dict(initial_state_sha256=metadata['initial_state_sha256']))
        fit_path = folder / 'fit.json'
        save_json(fit_path, fit)
        arguments = collector.deployment_inputs(self.pack, slice(None), 'cpu')
        with torch.no_grad():
            result = selected(**arguments)
        query = result['queries'].numpy().astype(np.float64) + source_shift
        old = dict(queries=query, learned_anchor=result['anchor'].numpy().astype(np.float64))
        if not partial:
            old.update(prediction=dense(query), **self.load_supervision(fold, 'val'))
        source_path = folder / 'source.npz'
        save_npz(source_path, **old)
        binding = dict(encoder=encoder, fold=fold, seed=seed,
            selected_checkpoint_path=selected_path.relative_to(self.root).as_posix(),
            selected_checkpoint_sha256=common.sha(selected_path),
            source_fit_receipt_path=fit_path.relative_to(self.root).as_posix(),
            source_fit_receipt_sha256=common.sha(fit_path),
            source_archive_path=source_path.relative_to(self.root).as_posix(),
            source_archive_sha256=common.sha(source_path),
            restore_tolerance=dict(rtol=1e-5 if encoder == 'QUERY' else 0,
                                   atol=2e-6 if encoder == 'QUERY' else 1e-10,
                                   origin='synthetic_declared_previous_rule'))
        self.bindings[encoder, fold, seed] = binding
        unit = dict(name=f'{encoder}__{fold}__seed{seed}', encoder=encoder, fold=fold, seed=seed)
        return unit, selected, binding

    def test_selected_restore_freezes_all_parameters_and_buffers(self):
        for encoder in common.ENCODERS:
            unit, selected, _ = self.register(encoder)
            model, proof = collector.restore_encoder(encoder, unit['fold'], unit['seed'])
            self.assertFalse(model.training)
            self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
            self.assertEqual(tensor_state_hash(selected.state_dict()), proof['selected_model_state_sha256'])
            self.assertEqual(tensor_state_hash(model.state_dict()), proof['selected_model_state_sha256'])

    def test_train_four_cutoffs_and_validation_nan_slots(self):
        unit, _, _ = self.register('DIRECT')
        train = collector.collect(unit, 'train', device='cpu')
        stored = arrays(common.cache_paths('DIRECT', 'HUST', 31415, 'train')[0])
        self.assertEqual(train['available_cutoffs'], [40, 60, 80, 100])
        self.assertTrue(np.isfinite(stored['summary_by_cutoff']).all())
        self.assertFalse(set(stored).intersection({'target_encoded', 'score_mask', 'loss_mask', 'anchor_label_encoded'}))
        val = collector.collect(unit, 'val', device='cpu')
        stored = arrays(common.cache_paths('DIRECT', 'HUST', 31415, 'val')[0])
        self.assertEqual(val['available_cutoffs'], [100])
        self.assertTrue(np.isnan(stored['summary_by_cutoff'][:, :3]).all())
        self.assertTrue(np.isnan(stored['anchor_by_cutoff'][:, :3]).all())
        self.assertTrue(np.isfinite(stored['summary_by_cutoff'][:, 3]).all())

    def test_registered_old_query_tolerance_is_preserved_and_new_replay_is_exact(self):
        unit, _, _ = self.register('QUERY', source_shift=1e-7)
        receipt = collector.collect(unit, 'val', device='cpu')
        comparison = receipt['historical_source_restore']
        self.assertEqual(comparison['tolerance']['atol'], 2e-6)
        self.assertFalse(comparison['prediction_comparisons']['queries']['bitwise_equal'])
        path = common.cache_paths('QUERY', 'HUST', 31415, 'val')[0]
        before = common.sha(path)
        collector.collect(unit, 'val', device='cpu', replay=True)
        self.assertEqual(common.sha(path), before)
        replay = common.read(path.with_name('val_replay.json'))
        self.assertTrue(replay['summary_and_anchor_bitwise_exact'])

    def test_partial_source_archive_and_excess_restore_difference(self):
        unit, _, _ = self.register('DIRECT', partial=True)
        receipt = collector.collect(unit, 'val', device='cpu')
        self.assertEqual(receipt['historical_source_restore']['source_support_fields_compared'], [])
        self.bindings.clear()
        other = self.root / 'historical' / 'QUERY'
        if other.exists():
            self.fail('Unexpected existing synthetic checkpoint')
        unit, _, _ = self.register('QUERY', source_shift=.1)
        with self.assertRaises(AssertionError):
            collector.collect(unit, 'val', device='cpu')

    def test_target_gate_precedes_data_and_binding_access(self):
        unit = dict(name='FLOW__HUST__seed31415', encoder='FLOW', fold='HUST', seed=31415)
        with (patch.object(common, 'verify_source_seal', side_effect=ValueError('SYNTHETIC_UNSEALED')),
              patch.object(common.base, 'load_data', side_effect=AssertionError('DATA_OPENED_BEFORE_SEAL')) as loader,
              patch.object(common, 'binding', side_effect=AssertionError('BINDING_OPENED_BEFORE_SEAL')) as binder):
            with self.assertRaisesRegex(ValueError, 'SYNTHETIC_UNSEALED'):
                collector.collect(unit, 'test', device='cpu')
            loader.assert_not_called()
            binder.assert_not_called()

    def test_prefix_future_nan_isolation_and_unique_hook(self):
        model = SyntheticFrozenEncoder('DIRECT').eval()
        arguments = collector.deployment_inputs(self.pack, slice(None), 'cpu')
        expected, anchor, _ = collector.forward_summary(model, arguments, 40, predict=False)
        altered = {name: value.clone() for name, value in arguments.items()}
        altered['raw'][:, 40:] = torch.nan
        altered['reference'][:, 40:] = torch.nan
        actual, actual_anchor, _ = collector.forward_summary(model, altered, 40, predict=False)
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(anchor, actual_anchor)
        model.condition_pool.register_forward_pre_hook(lambda module, args: None)
        self.assertEqual(len(model.condition_pool._forward_pre_hooks), 1)
        collector.forward_summary(model, arguments, 100, predict=True)
        self.assertEqual(len(model.condition_pool._forward_pre_hooks), 1)

    def test_flow_capture_is_label_free_and_matches_reference(self):
        unit, _, _ = self.register('FLOW')
        analysis = HERE.parents[1] / 'analysis' / 'flow_state_capture.py'
        installed_capture = self.root / 'analysis' / common.STAGE / 'flow_state_capture.py'
        installed_capture.parent.mkdir(parents=True)
        installed_capture.write_bytes(analysis.read_bytes())
        module_spec = importlib.util.spec_from_file_location('_synthetic_collector_flow_capture', analysis)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        with patch.object(collector, 'capture_flow', module.capture_flow_cache):
            receipt = collector.collect(unit, 'val', device='cpu')
        flow_path = self.root / receipt['flow_diagnostic_cache']['path']
        cached = arrays(flow_path)
        self.assertTrue({'state', 'rate', 'mean', 'probe_queries', 'asymptote_encoded'}.issubset(cached))
        self.assertFalse(set(cached).intersection({'target_encoded', 'score_mask', 'loss_mask', 'anchor_label_encoded'}))
        reference = arrays(self.root / receipt['reference_prediction']['path'])
        np.testing.assert_array_equal(cached['queries'].astype(np.float64), reference['queries'])


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CollectorChecks))
    output = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), synthetic_only=True,
        real_battery_arrays_read=0, real_checkpoint_files_read=0, server_accesses=0, optimizer_updates=0,
        collector_sha256=hashlib.sha256((HERE / 'collector.py').read_bytes()).hexdigest(),
        synthetic_test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE / 'COLLECTOR_SYNTHETIC_ACCEPTANCE.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
