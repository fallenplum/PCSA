"""Finite synthetic source-fit, artifact-seal and target-gate tests."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import anchor_probes as ap


class SyntheticCommon:
    def __init__(self, root):
        self.ROOT = Path(root)
        self.PRIVATE, self.PUBLIC, self.REPORT = (self.ROOT / name for name in ('private', 'public', 'report'))
        self.FOLDS = ('OUTER',) + tuple('SOURCE' + str(i) for i in range(1, 10))
        self.SEEDS, self.ENCODERS, self.CUTOFFS = (31415, 2024, 1234), ('FLOW', 'DIRECT', 'QUERY'), (40, 60, 80, 100)
        self.gate_open = False
        self.loaded_roles = []
        self.write(self.REPORT / 'EXPERIMENT_LOCK.json', dict(status='synthetic_only'))

    def encoder_units(self):
        return [dict(name=f'{encoder}__{fold}__seed{seed}', encoder=encoder, fold=fold, seed=seed)
                for fold in self.FOLDS for seed in self.SEEDS for encoder in self.ENCODERS]

    def verify_lock(self):
        return dict(status='SYNTHETIC_LOCK_MOCK')

    def verify_source_seal(self):
        if not self.gate_open:
            raise ValueError('SYNTHETIC_SOURCE_NOT_SEALED')
        return dict(a_source_probes_sha256=self.sha(self.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json'))

    def cache_paths(self, encoder, fold, seed, role):
        path = self.PRIVATE / 'representations' / f'{encoder}__{fold}__seed{seed}' / (role + '.npz')
        return path, path.with_suffix('.json')

    def supervision_path(self, fold, role):
        return self.PRIVATE / 'supervision' / fold / (role + '.npz')

    def load_supervision(self, fold, role):
        if role == 'test':
            self.verify_source_seal()
        self.loaded_roles.append(role)
        path = self.supervision_path(fold, role)
        proof = self.read(path.with_suffix('.json'))
        if self.sha(path) != proof['archive_sha256']:
            raise ValueError('SYNTHETIC_SUPERVISION_SHA_MISMATCH')
        return self.arrays(path)

    @staticmethod
    def read(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    @staticmethod
    def write(path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')

    @staticmethod
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @staticmethod
    def arrays(path):
        with np.load(path, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}

    @staticmethod
    def save_npz(path, **arrays):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @staticmethod
    @contextmanager
    def process_lock(path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        yield


class AnchorProbeChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.common = SyntheticCommon(self.temporary.name)
        self.patch = patch.object(ap, 'c', self.common)
        self.patch.start()
        self.unit = self.common.encoder_units()[0]
        self.random = np.random.default_rng(554)
        for role in ('train', 'val', 'test'):
            self.create_role(role)

    def tearDown(self):
        self.patch.stop()
        self.temporary.cleanup()

    def create_role(self, role):
        source = self.common.FOLDS[1:]
        domains = (np.repeat(source, 4) if role == 'train' else np.asarray(source[:-1]))
        if role == 'test':
            domains = np.repeat(self.unit['fold'], 3)
        count = len(domains)
        summary = self.random.normal(size=(count, 128)).astype(np.float32)
        label = (0.2 + 0.1 * summary[:, 0] - 0.1 * summary[:, 3]).astype(np.float32)
        capacity = np.ones(count, dtype=np.int64)
        if role == 'val':
            capacity[3] = 0
            label[3] = np.nan
        ids = np.asarray([f'synthetic_{role}_{i}' for i in range(count)])
        scaler = np.asarray('1' * 64)
        pack = dict(ids=ids, domains=domains, anchor_label_encoded=label,
                    anchor_capacity_state=capacity, scaler_sha256=scaler)
        path = self.common.supervision_path(self.unit['fold'], role)
        self.common.save_npz(path, **pack)
        self.common.write(path.with_suffix('.json'), dict(archive_sha256=self.common.sha(path)))
        cutoffs = self.common.CUTOFFS if role == 'train' else (100,)
        summaries = np.full((count, 4, 128), np.nan, dtype=np.float32)
        anchors = np.full((count, 4), np.nan, dtype=np.float32)
        for cutoff in cutoffs:
            slot = self.common.CUTOFFS.index(cutoff)
            summaries[:, slot] = summary
            anchors[:, slot] = self.random.normal(size=count).astype(np.float32)
        path, receipt_path = self.common.cache_paths(self.unit['encoder'], self.unit['fold'], self.unit['seed'], role)
        self.common.save_npz(path, summary_by_cutoff=summaries, anchor_by_cutoff=anchors,
            ids=ids, domains=domains, scaler_sha256=scaler, cutoff_values=np.asarray(self.common.CUTOFFS),
            available_cutoffs=np.asarray(cutoffs), selected_checkpoint_sha256=np.asarray('2' * 64),
            selected_model_state_sha256=np.asarray('3' * 64))
        self.common.write(receipt_path, dict(status='COMPLETE_FROZEN_REPRESENTATION_CACHE',
            unit=self.unit, role=role, archive_sha256=self.common.sha(path), model_frozen_eval=True,
            optimizer_updates=0, selected_state_before='3' * 64, selected_state_after='3' * 64,
            restoration=dict(selected_checkpoint_sha256='2' * 64, selected_model_state_sha256='3' * 64)))

    def allow_mock_target_after_source(self, receipt):
        path = self.common.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json'
        self.common.write(path, dict(status=ap.SOURCE_SEAL_STATUS, contexts=90, probe_fits_completed=900,
            target_used_for_selection=False, artifact_sha256=receipt['artifact_sha256'],
            context_receipt_sha256={self.unit['name']: self.common.sha(ap.source_receipt_path(self.unit))}))
        self.common.write(self.common.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json', dict(mock_complete_source=True))
        self.common.gate_open = True

    def test_source_context_has_exact_ten_fits_and_zero_support_is_preserved(self):
        with patch.object(ap.probe, 'fit', wraps=ap.probe.fit) as fit:
            result = ap.source(self.unit)
        self.assertEqual(fit.call_count, 10)
        self.assertEqual(result['probe_fits_completed'], 10)
        self.assertEqual(result['analytic_fits_performed_this_invocation'], 10)
        self.assertNotIn('test', self.common.loaded_roles)
        unsupported = next(row for row in result['fits'] if row['fit_name'] == 'LEAVE_SOURCE4')
        self.assertEqual(unsupported['validation_metrics']['cell_equal']['support'], 0)
        self.assertIsNone(unsupported['validation_metrics']['cell_equal']['MAE'])
        absent = next(row for row in result['fits'] if row['fit_name'] == 'LEAVE_SOURCE9')
        self.assertEqual(absent['validation_metrics']['cell_equal']['cells'], 0)
        self.assertEqual(absent['validation_metrics']['cell_equal']['support'], 0)
        with patch.object(ap.probe, 'fit', side_effect=AssertionError('UNEXPECTED_RESUME_REFIT')):
            resumed = ap.source(self.unit)
        self.assertEqual(resumed, result)

    def test_target_gate_precedes_any_target_cache_or_label_read(self):
        with patch.object(ap, 'load_context', side_effect=AssertionError('EARLY_TARGET_CACHE_READ')):
            with self.assertRaisesRegex(ValueError, 'SOURCE_NOT_SEALED'):
                ap.target(self.unit)
        self.assertEqual(self.common.loaded_roles, [])

    def test_target_reuses_all_coefficients_without_refit_or_selection(self):
        source = ap.source(self.unit)
        self.allow_mock_target_after_source(source)
        with patch.object(ap.probe, 'fit', side_effect=AssertionError('TARGET_ANALYTIC_REFIT')):
            result = ap.target(self.unit)
            resumed = ap.target(self.unit)
        self.assertEqual(result, resumed)
        self.assertEqual(result['source_fit_name'], 'ALL')
        self.assertEqual(result['analytic_fits_performed'], 0)
        self.assertFalse(result['target_used_for_selection'])
        self.assertEqual(result['target_metrics']['cell_equal']['support'], 3)
        saved = self.common.arrays(ap.artifact_path(next(iter(result['artifact_sha256']))))
        np.testing.assert_array_equal(saved['prediction_native'],
            (np.float32(.8) + np.float32(.2) * saved['prediction_encoded'].astype(np.float32)).astype(np.float64))

    def test_source_and_target_reject_coefficient_tampering(self):
        source = ap.source(self.unit)
        self.allow_mock_target_after_source(source)
        path = ap.artifact_path(source['fits'][0]['coefficient_path'])
        saved = self.common.arrays(path)
        saved['intercept'] += np.float64(.1)
        self.common.save_npz(path, **saved)
        with self.assertRaisesRegex(ValueError, 'ARTIFACT_SHA_CHANGED'):
            ap.source(self.unit)
        with self.assertRaisesRegex(ValueError, 'ARTIFACT_SHA_CHANGED'):
            ap.target(self.unit)

    def test_global_source_seal_refuses_missing_contexts(self):
        ap.source(self.unit)
        with self.assertRaises(FileNotFoundError):
            ap.seal()
        self.assertFalse((self.common.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json').exists())

    def test_global_seal_counts_all900_and_hashes_every_context(self):
        marker = self.common.PRIVATE / 'synthetic_coefficients.npz'
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_bytes(b'synthetic-provenance-placeholder-not-a-real-readout')
        for unit in self.common.encoder_units():
            self.common.write(ap.source_receipt_path(unit), dict(unit=unit, mock_ten_fits=True))
        mock = dict(probe_fits_completed=10,
                    artifact_sha256={ap.relative(marker): self.common.sha(marker)})
        with patch.object(ap, 'source_receipt', return_value=mock):
            result = ap.seal()
        self.assertEqual(result['contexts'], 90)
        self.assertEqual(result['probe_fits_completed'], 900)
        self.assertEqual(len(result['context_receipt_sha256']), 90)
        self.assertEqual(len(result['artifact_sha256']), 91)
        self.assertFalse(result['target_used_for_selection'])
        self.assertNotIn('test', self.common.loaded_roles)


if __name__ == '__main__':
    task = Path(__file__).resolve().parents[2]
    output = task / 'report/viq_only_10lodo_representation_head_mechanism_v1/ANCHOR_PROBE_SYNTHETIC_ACCEPTANCE.json'
    output.unlink(missing_ok=True)
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(AnchorProbeChecks))
    if not result.wasSuccessful() or result.testsRun != 6:
        raise SystemExit(1)
    proof = dict(status='PASS_SYNTHETIC_ANCHOR_SOURCE_AND_TARGET_GATES', tests=result.testsRun,
        real_source_arrays_read=0, real_target_arrays_read=0, model_checkpoint_archives_read=0,
        neural_forward_calls=0, optimizer_updates=0,
        global900_seal_test_uses_mock_contexts=True,
        finite_per_context_Ridge_fits_use_only_synthetic_arrays=True,
        code_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                     for name in ('anchor_probes.py', 'test_anchor_probes.py')})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(proof))
