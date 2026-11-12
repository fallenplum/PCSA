"""Source-free tests of compact predictions and the complete source seal gate."""
from __future__ import annotations

import contextlib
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

from . import common as c
from . import evaluate
from . import io
from . import train


class SyntheticHead(nn.Module):
    def __init__(self, value=0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value, dtype=torch.float32))
        self.register_buffer('horizon', torch.linspace(0.1, 1.0, 128))
        self.arm = 'B-FLOW-DIRECT'
        self.native_output = False

    def forward(self, summary_by_cutoff, anchor_by_cutoff, cutoff=100):
        position = (40, 60, 80, 100).index(cutoff)
        anchor = anchor_by_cutoff[:, position]
        future = summary_by_cutoff[:, position, 0, None] * self.weight * self.horizon
        return dict(queries=anchor[:, None] + future, anchor=anchor)


class LabelBomb:
    def __array__(self, *args, **kwargs):
        raise AssertionError('PREDICT_READ_A_SUPERVISION_ARRAY')


@contextlib.contextmanager
def no_op_lock(path):
    yield


class IOEvaluationChecks(unittest.TestCase):
    def setUp(self):
        self.temporary_base = Path(__file__).resolve().parents[2] / 'private/synthetic_io_evaluate'
        self.temporary_base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='fixture_', dir=self.temporary_base)
        root = Path(self.temporary.name)
        assert root.resolve().is_relative_to(self.temporary_base.resolve())
        self.patches = []
        for name, value in dict(ROOT=root, PRIVATE=root / '.cache' / 'synthetic',
                                PUBLIC=root / 'results' / 'synthetic', REPORT=root / 'report' / 'synthetic').items():
            item = patch.object(c, name, value)
            item.start()
            self.patches.append(item)
        self.units = [dict(name='synthetic_' + str(index).zfill(3), arm='B-FLOW-DIRECT',
            experiment='B', head='DIRECT', encoder='FLOW', fold='synthetic_fold', seed=31415)
            for index in range(360)]
        for name, value in dict(units=lambda: copy.deepcopy(self.units),
                                verify_lock=lambda: dict(new_fits=360), process_lock=no_op_lock).items():
            item = patch.object(c, name, value)
            item.start()
            self.patches.append(item)
        c.write(c.REPORT / 'EXPERIMENT_LOCK.json', dict(fixture='synthetic_only', new_fits=360))
        self.pack = dict(kind='B', ids=np.asarray(['synthetic_a', 'synthetic_b', 'synthetic_c']),
            domains=np.asarray(['synthetic_alpha', 'synthetic_alpha', 'synthetic_beta']),
            target_encoded=np.ones((3, 5000), dtype=np.float32),
            score_mask=np.ones((3, 5000), dtype=np.bool_),
            legacy_score_mask=np.ones((3, 5000), dtype=np.bool_),
            loss_mask=np.ones((3, 5000), dtype=np.bool_),
            anchor_label_encoded=np.ones(3, dtype=np.float32),
            anchor_capacity_state=np.asarray([1, 0, 1], dtype=np.int8),
            scaler_sha256=np.asarray('a' * 64), query_records=np.array(c.QUERY, copy=True),
            summary_by_cutoff=np.arange(3 * 4 * 128, dtype=np.float32).reshape(3, 4, 128) / 2000.0,
            anchor_by_cutoff=np.arange(12, dtype=np.float32).reshape(3, 4) / 30.0)
        self.pack['score_mask'][:, :100] = False
        self.pack['loss_mask'][:, :100] = False
        self.pack['score_mask'][0, 205] = False
        self.pack['loss_mask'][0, 205] = False
        self.pack['target_encoded'][0, 205] = np.nan
        reference = c.PRIVATE / 'supervision' / 'validation.npz'
        c.save_npz(reference, **{key:self.pack[key] for key in io.ARCHIVE_FIELDS})
        self.pack['supervision_archive_path'] = reference.relative_to(c.ROOT).as_posix()
        self.pack['supervision_archive_sha256'] = c.sha(reference)
        self.reference = reference
        self.network = SyntheticHead(1.0).eval()
        self.output = io.predict(self.network, self.pack, device='cpu', microbatch=2)
        self.target_loads = 0

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        assert Path(self.temporary.name).resolve().is_relative_to(self.temporary_base.resolve())
        self.temporary.cleanup()

    def test_cached_inference_uses_ids_without_raw_and_never_reads_labels(self):
        hidden_labels = dict(self.pack)
        for key in ('target_encoded', 'score_mask', 'loss_mask', 'anchor_label_encoded', 'anchor_capacity_state'):
            hidden_labels[key] = LabelBomb()
        result = io.predict(self.network, hidden_labels, device='cpu', microbatch=2)
        self.assertEqual(result['queries'].dtype, np.float64)
        self.assertEqual(result['learned_anchor'].dtype, np.float64)
        self.assertEqual(result['prediction'].shape, (3, 5000))
        self.assertEqual(self.network.last_inference_cost['cells'], 3)
        self.assertEqual(self.network.last_inference_cost['forward_microbatches'], 2)
        np.testing.assert_array_equal(result['queries'], self.output['queries'])
        self.network.native_output = True
        with self.assertRaisesRegex(ValueError, 'ENCODED_OUTPUT_MODEL_REQUIRED'):
            io.predict(self.network, hidden_labels, device='cpu')

    def test_compact_candidate_has_no_dense_or_repeated_labels_and_replays(self):
        path = c.PRIVATE / 'fits' / 'synthetic' / 'validations' / 'update_000100.npz'
        io.archive_prediction(path, self.output, self.pack)
        compact = io.load_archive(path)
        self.assertEqual(set(compact), io.COMPACT_FIELDS)
        self.assertNotIn('prediction', compact)
        self.assertNotIn('target_encoded', compact)
        restored = io.load_candidate(path, self.pack)
        evaluate.cohort_checks(restored, self.pack)
        for key in ('queries', 'learned_anchor', 'prediction'):
            np.testing.assert_array_equal(restored[key], self.output[key])
        checks = evaluate.Checks()
        scores, _ = evaluate.independent_score(restored, checks, 'synthetic_compact')
        self.assertGreater(checks.count, 0)
        self.assertEqual(scores['full']['cells'], 3)
        changed = dict(self.pack, target_encoded=np.zeros_like(self.pack['target_encoded']))
        with self.assertRaises(AssertionError):
            io.load_candidate(path, changed)
        compact['supervision_archive_sha256'] = np.asarray('b' * 64)
        c.save_npz(path, **compact)
        with self.assertRaisesRegex(ValueError, 'CANDIDATE_SUPERVISION_REFERENCE_CHANGED'):
            io.load_candidate(path, self.pack)

    def test_full_archive_geometry_and_private_path_guards(self):
        path = c.PRIVATE / 'evaluations' / 'synthetic' / 'source.npz'
        io.archive_prediction(path, self.output, self.pack)
        full = io.load_archive(path)
        evaluate.cohort_checks(full, self.pack)
        self.assertTrue(set(io.ARCHIVE_FIELDS).issubset(full))
        self.assertIn('prediction', full)
        with self.assertRaisesRegex(ValueError, 'PRIVATE_PREDICTION_ARCHIVE_PATH_REQUIRED'):
            io.archive_prediction(c.PUBLIC / 'forbidden.npz', self.output, self.pack)
        bad = dict(self.output, prediction=self.output['prediction'] + 1)
        with self.assertRaises(AssertionError):
            io.archive_prediction(path, bad, self.pack)
        bad_pack = dict(self.pack, supervision_archive_path='../outside.npz')
        with self.assertRaisesRegex(ValueError, 'ROOT_RELATIVE_SUPERVISION_PATH_REQUIRED'):
            io.supervision_reference(bad_pack)
        self.reference.write_bytes(b'tampered_synthetic_reference')
        with self.assertRaisesRegex(ValueError, 'IMMUTABLE_SUPERVISION_ARCHIVE_SHA_CHANGED'):
            io.supervision_reference(self.pack)

    def _source_fit_fixture(self):
        unit = self.units[0]
        directory = c.PRIVATE / 'fits' / unit['name']
        scores, _ = evaluate.metrics.score(self.output['prediction'], self.pack['target_encoded'],
            self.pack['score_mask'], self.pack['domains'], self.pack['ids'])
        history = []
        from scripts.mamba_flow_fair_confirmation.train import update_selection
        cfg = dict(checkpoint_tie_tolerance=1e-12, minimum_successful_updates=1500)
        best, selected, stale = float('inf'), None, 0
        for update in range(100, 2501, 100):
            path = directory / 'validations' / ('update_' + str(update).zfill(6) + '.npz')
            io.archive_prediction(path, self.output, self.pack)
            best, selected, stale, improved = update_selection(scores['full']['point_MAPE'],
                update, best, selected, stale, cfg)
            history.append(dict(update=update, source_validation=scores, selected=improved, stale=stale,
                validation_archive_path=path.relative_to(directory).as_posix(), validation_archive_sha256=c.sha(path)))
        c.write(directory / 'history.json', history)
        for update in range(1, 2501):
            path = directory / 'steps' / (str(update).zfill(7) + '.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}', encoding='utf-8')
        io.archive_prediction(directory / 'source_validation.npz', self.output, self.pack)
        initial = SyntheticHead(0.3)
        initial_hash = evaluate.state_hash(initial.state_dict())
        torch.save(dict(unit=unit, state=dict(update=selected), model=self.network.state_dict(),
                        initial_state_sha256=initial_hash), directory / 'selected.pt')
        fit = dict(status='COMPLETE', unit=unit,
            lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
            build=dict(initial_state_sha256=initial_hash), selected_update=selected,
            successful_updates=2500, attempts=2500, validation_count=25,
            selected_checkpoint_sha256=c.sha(directory / 'selected.pt'), configuration=cfg,
            history_sha256=c.sha(directory / 'history.json'), source_validation=scores,
            validation_archive_sha256=c.sha(directory / 'source_validation.npz'),
            cap_reached=False, patience_reached=True)
        c.write(c.PUBLIC / 'fits' / (unit['name'] + '.json'), fit)

        def initialize(request):
            self.assertEqual(request, unit)
            return SyntheticHead(0.3), dict(initial_state_sha256=initial_hash)

        def load(fold, role, **kwargs):
            if role == 'test':
                self.target_loads += 1
                c.verify_source_seal()
            return dict(self.pack)

        return fit, initialize, load

    def test_source_replay_full360_seal_and_target_gate(self):
        fit, initialize, load = self._source_fit_fixture()
        unit = self.units[0]
        with patch.object(train, 'initialized_model', initialize), patch.object(c, 'load_data', load):
            with self.assertRaises(FileNotFoundError):
                evaluate.evaluate_target(unit, device='cpu')
            self.assertEqual(self.target_loads, 0)
            replay = evaluate.replay_source(unit, device='cpu')
            self.assertEqual(replay['validation_candidates_replayed'], 25)
            self.assertTrue(replay['selected_source_restore_bitwise_equal'])
            self.assertEqual(replay['new_optimizer_updates'], 0)
            self.assertFalse(replay['target_scored'])
            self.assertEqual(self.target_loads, 0)
            self.assertEqual(evaluate.replay_source(unit, device='cpu'), replay)
            proof_file = c.PRIVATE / 'synthetic_A_artifact.json'
            c.write(proof_file, dict(fixture='source_only'))
            certificate = dict(status=evaluate.A_SOURCE_STATUS, probe_fits_completed=899,
                contexts=90, target_used_for_selection=False,
                artifact_sha256={proof_file.relative_to(c.ROOT).as_posix():c.sha(proof_file)})
            c.write(c.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json', certificate)
            with self.assertRaisesRegex(ValueError, 'ALL900_SOURCE_PROBE_FITS_REQUIRED'):
                evaluate.seal_source()
            certificate['probe_fits_completed'] = 900
            c.write(c.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json', certificate)
            with self.assertRaises(FileNotFoundError):
                evaluate.seal_source()
            self.assertEqual(self.target_loads, 0)
            source_bytes = (c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz').read_bytes()
            checkpoint_bytes = (c.PRIVATE / 'fits' / unit['name'] / 'selected.pt').read_bytes()
            for other in self.units[1:]:
                target = c.PRIVATE / 'fits' / other['name'] / 'selected.pt'
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(checkpoint_bytes)
                other_fit = dict(fit, unit=other, selected_checkpoint_sha256=c.sha(target))
                fit_path = c.PUBLIC / 'fits' / (other['name'] + '.json')
                c.write(fit_path, other_fit)
                source_path = c.PRIVATE / 'evaluations' / other['name'] / 'source.npz'
                source_path.parent.mkdir(parents=True, exist_ok=True)
                source_path.write_bytes(source_bytes)
                other_replay = dict(replay, unit=other, fit_receipt_sha256=c.sha(fit_path),
                                    selected_checkpoint_sha256=c.sha(target))
                c.write(c.PUBLIC / 'source_replay_receipts' / (other['name'] + '.json'), other_replay)
            seal_sha = evaluate.seal_source()
            seal = c.verify_source_seal()
            self.assertEqual(seal['status'], evaluate.SOURCE_SEAL_STATUS)
            self.assertEqual(len(seal['fit_receipt_sha256']), 360)
            self.assertEqual(seal['analytic_probe_fits'], 900)
            self.assertEqual(evaluate.seal_source(), seal_sha)
            target_receipt = evaluate.evaluate_target(unit, device='cpu')
            self.assertEqual(target_receipt['status'], 'COMPLETE')
            self.assertFalse(target_receipt['target_used_for_selection'])
            self.assertEqual(self.target_loads, 1)
            self.assertEqual(evaluate.evaluate_target(unit, device='cpu'), target_receipt)
            self.assertEqual(self.target_loads, 1)
            altered_receipt = dict(target_receipt, selected_update=target_receipt['selected_update'] + 100)
            c.write(c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json'), altered_receipt)
            with self.assertRaisesRegex(ValueError, 'EXISTING_TARGET_EVALUATION_BINDING_CHANGED'):
                evaluate.evaluate_target(unit, device='cpu')
            self.assertEqual(self.target_loads, 1)
            certificate['contexts'] = 89
            c.write(c.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json', certificate)
            with self.assertRaises(AssertionError):
                c.verify_source_seal()


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(IOEvaluationChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(status='PASS' if result.wasSuccessful() else 'FAIL',
        synthetic_tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        new_real_training_units=0, optimizer_updates=0, real_battery_arrays_read=0,
        real_target_labels_read=0, real_selected_checkpoints_read=0,
        synthetic_source_candidate_records=25, synthetic_declared_neural_seal_units=360,
        synthetic_declared_A_probe_fits=900, actual_analytic_probe_solutions=0,
        scope='temporary_synthetic_fixture_checks_only',
        io_sha256=hashlib.sha256(Path(io.__file__).read_bytes()).hexdigest(),
        evaluate_sha256=hashlib.sha256(Path(evaluate.__file__).read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    destination = Path(__file__).resolve().parents[2] / 'analysis' / 'IO_EVALUATE_SYNTHETIC_ACCEPTANCE.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
