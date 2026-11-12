"""Synthetic-only acceptance for the registered future/anchor scorer."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import score_mechanism_study as scoring


def write(path, payload):
    scoring.write_json(path, payload)
    return dict(path=path.name, sha256=scoring.sha256(path))


def synthetic_risks():
    values = {model: 5 + index * .1 for index, model in enumerate(scoring.E2E_MODELS)}
    for index, encoder in enumerate(scoring.ENCODERS):
        values.update({'B-' + encoder + '-FLOW': 1 + index * .5,
                       'B-' + encoder + '-DIRECT': 3 + index * .5,
                       'B-' + encoder + '-QUERY': 4 + index * .5})
    values.update({'D-RAW-LINEAR': 9, 'D-NORM-LINEAR': 7,
                   'D-FULL-LINEAR': 6, 'D-FULL-MLP': 8})
    rows = []
    for model in scoring.MODELS:
        for domain_index, domain in enumerate(scoring.DOMAINS):
            for identity_index, identity in enumerate(('synthetic_0', 'synthetic_1')):
                for seed_index, seed in enumerate(scoring.SEEDS):
                    value = values[model] + domain_index * .02 + identity_index * .01 + seed_index * .1
                    for window in scoring.WINDOWS:
                        if window == 'tail' and identity_index == 1:
                            continue
                        rows.append(dict(model=model, domain=domain, id=identity, seed=seed,
                            window=window, points=100, MAPE=value, MAE=value / 100,
                            RMSE=value / 90, bias=0., mse=(value / 90)**2))
    return rows


def full_manifest_fixture(folder):
    archive = folder / 'synthetic_archive_placeholder.npz'
    archive.write_bytes(b'synthetic_manifest_only_no_array_decode')
    archive_binding = dict(path=archive.name, sha256=scoring.sha256(archive))
    checkpoint = folder / 'synthetic_checkpoint_placeholder.pt'
    checkpoint.write_bytes(b'synthetic_manifest_only_no_tensor_restore')
    checkpoint_binding = dict(path=checkpoint.name, sha256=scoring.sha256(checkpoint))
    cohort = {'cells':{f'synthetic_{domain}_{index}':dict(domain=domain)
        for domain in scoring.DOMAINS for index in range(scoring.COUNTS[domain])}}
    cohort_binding = write(folder / 'cohort.json', cohort)
    support_binding = write(folder / 'support.json', dict(source_only=True,
        folds=[dict(fold=fold) for fold in scoring.DOMAINS]))
    fits, replays, new_units, models = {}, {}, [], []
    for model in scoring.MODELS:
        group = []
        for fold in scoring.DOMAINS:
            for seed in scoring.SEEDS:
                name = model + '__' + fold + '__seed' + str(seed)
                identity = dict(name=name, arm=model, fold=fold, seed=seed,
                    experiment=model.split('-')[0], action='new_train')
                unit = dict(fold=fold, seed=seed, archive=archive_binding, output_role='target')
                if model in scoring.NEW_MODELS:
                    fit = dict(status='COMPLETE', unit=identity,
                        selected_checkpoint_sha256=checkpoint_binding['sha256'], selected_update=100)
                    replay = dict(status='COMPLETE_SOURCE_ONLY', unit=identity,
                        selected_checkpoint_sha256=checkpoint_binding['sha256'], selected_update=100,
                        target_used_for_selection=False, new_optimizer_updates=0)
                    fit_binding = write(folder / (name + '_fit.json'), fit)
                    replay_binding = write(folder / (name + '_replay.json'), replay)
                    fits[name], replays[name] = fit_binding['sha256'], replay_binding['sha256']
                    unit.update(fit_receipt=fit_binding, source_replay_receipt=replay_binding,
                        source_selected_checkpoint=checkpoint_binding, source_name=name)
                    new_units.append((unit, identity))
                else:
                    receipt = dict(status='COMPLETE', unit=identity, target_used_for_selection=False,
                                   outputs=dict(target=dict(archive_sha256=archive_binding['sha256'])))
                    if model == 'E2E-FLOW' and fold == 'HUST' and seed == 2024:
                        receipt['linux_replay'] = dict(heldout=dict(archive_sha256=archive_binding['sha256']))
                        receipt.pop('outputs')
                        unit['receipt_output_path'] = ['linux_replay', 'heldout']
                    unit['receipt'] = write(folder / (name + '_target.json'), receipt)
                group.append(unit)
        models.append(dict(name=model, status='CERTIFIED_COMPLETE', units=group))
    seal_binding = write(folder / 'source_seal.json', dict(status=scoring.SOURCE_SEAL_STATUS,
        target_used_for_selection=False, target_scored=False, analytic_probe_fits=900,
        fit_receipt_sha256=fits, source_replay_sha256=replays))
    target_receipts = {}
    for unit, identity in new_units:
        receipt = dict(status='COMPLETE', unit=identity, target_used_for_selection=False,
            selected_checkpoint_sha256=checkpoint_binding['sha256'], selected_update=100,
            source_selection_seal_sha256=seal_binding['sha256'],
            outputs=dict(target=dict(archive_sha256=archive_binding['sha256'])))
        receipt_binding = write(folder / (identity['name'] + '_target.json'), receipt)
        unit['receipt'] = receipt_binding
        target_receipts[identity['name']] = receipt_binding['sha256']
    matrix_binding = write(folder / 'matrix.json', dict(status='COMPLETE', new_fits=360,
        reused_units=120, primary_evaluation_units=480, source_replays=360, target_evaluations=360,
        source_selection_seal_sha256=seal_binding['sha256'], target_receipt_sha256=target_receipts))
    manifest = dict(schema_version=1, domains=list(scoring.DOMAINS), seeds=list(scoring.SEEDS),
        final_candidate_pool_sealed=True, pending_artifacts=[], cohort_manifest=cohort_binding,
        source_query_support=support_binding, source_selection_seal=seal_binding,
        matrix_complete=matrix_binding, models=models)
    path = folder / 'manifest.json'
    scoring.write_json(path, manifest)
    return path, manifest


class ScoringAcceptance(unittest.TestCase):
    def test_native_conversion_and_legacy_core_identity(self):
        value = np.array([1.234567890123, -.75, 5.2])
        expected = (np.float32(.8) + np.float32(.2) * value.astype(np.float32)).astype(np.float64)
        np.testing.assert_array_equal(scoring.native_decode(value), expected)
        self.assertNotEqual(scoring.native_decode(value)[0], .8 + .2 * value[0])
        self.assertEqual(scoring.sha256(Path(scoring.__file__).with_name('legacy_head_anchor_score.py')),
                         scoring.LEGACY_CORE_SHA256)

    def test_future_and_anchor_decomposition_on_synthetic_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'synthetic.npz'
            query = np.full((2, 128), 1.5, dtype=np.float64)
            dense = np.stack([np.interp(np.arange(1, 5001), scoring.core.QUERY, row) for row in query])
            np.savez(path, queries=query, prediction=dense, query_records=scoring.core.QUERY,
                target_encoded=np.ones((2, 5000), dtype=np.float32),
                score_mask=np.ones((2, 5000), dtype=np.bool_), ids=np.array(['synthetic_b', 'synthetic_a']),
                domains=np.array(['HUST', 'HUST']), scaler_sha256=np.array('synthetic'),
                learned_anchor=np.full(2, .5, dtype=np.float32),
                anchor_label_encoded=np.ones(2, dtype=np.float32), anchor_capacity_state=np.array([1, 0]))
            data = scoring.load_archive(dict(archive_path=path, fold='HUST'), ['synthetic_a', 'synthetic_b'])
            rows, components = scoring.score_arrays(data, 'E2E-FLOW', 'HUST', 31415)
            self.assertEqual(len(rows), 12)
            self.assertEqual(len(components), 6)
            self.assertEqual(next(row for row in rows if row['window'] == 'full')['points'], 4900)
            for row in components:
                self.assertAlmostEqual(row['trajectory_mse'], row['anchor_squared_error'] + row['change_mse'] + row['anchor_change_cross_term'])
                self.assertAlmostEqual(row['trajectory_mse'], row['trajectory_level_MSE'] + row['trajectory_centered_MSE'])

    def test_anchor_global_rmse_uses_squared_errors(self):
        rows = [dict(model='synthetic_probe', domain='HUST', id='synthetic_' + str(index),
                     seed=seed, window='anchor', points=1, anchor_target=1., anchor_prediction=1. + error)
                for index, error in enumerate((0., 2.)) for seed in scoring.SEEDS]
        result = scoring.anchor_summaries(rows)
        for name in ('domain', 'domain_equal', 'global_cell_equal'):
            row = result[name][0]
            self.assertEqual(row['anchor_MAE'], 1.)
            self.assertEqual(row['anchor_MSE'], 2.)
            self.assertAlmostEqual(row['anchor_RMSE'], np.sqrt(2))
            self.assertNotEqual(row['anchor_MAE'], row['anchor_RMSE'])

    def test_registered_family_directions_corrections_and_seed_pairing(self):
        seed_rows = synthetic_risks()
        cell_rows = scoring.average_seeds(seed_rows)
        effects, domains, seeds, omissions = scoring.registered_contrasts(seed_rows, cell_rows)
        main = [row for row in effects if row['primary_test']]
        self.assertEqual(len(main), 9)
        expected = {name:2. if name.endswith('_direct') else 3. for name in scoring.CONTRASTS if name.startswith('B_')}
        expected.update(D_normalization_gain=2., D_scale_recovery_gain=1., D_linear_temporal_gain=2.)
        for row in main:
            self.assertAlmostEqual(row['effect'], expected[row['contrast']])
            self.assertAlmostEqual(row['lower_corrected'], expected[row['contrast']])
            self.assertAlmostEqual(row['upper_corrected'], expected[row['contrast']])
            self.assertEqual(row['family_comparisons'], 6 if row['family'] == 'B' else 3)
            self.assertAlmostEqual(row['corrected_confidence'], 1 - .05 / row['family_comparisons'])
        self.assertEqual(len(domains), 9 * 3 * 6 * 10)
        self.assertEqual(len(seeds), 9 * 3 * 6 * 11 * 3)
        self.assertEqual(len(omissions), 9 * 3 * 6 * 10)

    def test_near_tail_same_cell_support_and_e2e_descriptive_only(self):
        rows = scoring.average_seeds(synthetic_risks())
        paired, gains = scoring.paired_near_far(rows)
        self.assertEqual(len(paired), 16 * 10)
        self.assertEqual(len(gains), 9 * 10)
        self.assertTrue(all(row['id'] == 'synthetic_0' for row in paired))
        self.assertEqual(len(scoring.paired_global(gains, 'comparison')), 18)
        _, domains, overall = scoring.descriptive_e2e_differences(rows)
        self.assertTrue(all(row['descriptive_only'] and row['fresh_maps_and_optimization_changed'] for row in domains + overall))

    def test_missing_gate_stops_before_any_target_decode(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'incomplete.json'
            scoring.write_json(path, dict(schema_version=1, domains=list(scoring.DOMAINS), seeds=list(scoring.SEEDS),
                                         final_candidate_pool_sealed=True, pending_artifacts=[]))
            with patch.object(np, 'load', side_effect=AssertionError('EARLY_ARRAY_DECODE')) as loader:
                with self.assertRaisesRegex(ValueError, 'SOURCE_SEAL_AND_MATRIX'):
                    scoring.verify_manifest(path)
                loader.assert_not_called()

    def test_full480_authentication_and_legacy_nested_receipt_without_array_decode(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, manifest = full_manifest_fixture(Path(temporary))
            with patch.object(np, 'load', side_effect=AssertionError('AUTHENTICATION_MUST_NOT_DECODE_ARRAYS')) as loader:
                _, units, cohort_ids = scoring.verify_manifest(path)
                loader.assert_not_called()
            self.assertEqual(len(units), 480)
            self.assertEqual(sum(map(len, cohort_ids.values())), 576)
            altered = copy.deepcopy(manifest)
            altered['matrix_complete']['sha256'] = 'f' * 64
            bad = Path(temporary) / 'bad.json'
            scoring.write_json(bad, altered)
            with patch.object(np, 'load', side_effect=AssertionError('EARLY_ARRAY_DECODE')) as loader:
                with self.assertRaisesRegex(ValueError, 'ARTIFACT_SHA_MISMATCH'):
                    scoring.verify_manifest(bad)
                loader.assert_not_called()

    def test_new_unit_source_receipt_identity_changes_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, manifest = full_manifest_fixture(Path(temporary))
            unit = next(model['units'][0] for model in manifest['models'] if model['name'] == 'B-FLOW-FLOW')
            base = path.parent
            receipt = scoring.read_json(base / unit['receipt']['path'])
            seal = scoring.read_json(base / manifest['source_selection_seal']['path'])
            matrix = scoring.read_json(base / manifest['matrix_complete']['path'])
            receipt['unit']['action'] = 'synthetic_unregistered_action'
            with self.assertRaisesRegex(ValueError, 'EXECUTION_IDENTITY_CHANGED'):
                scoring.verify_new_unit(unit, receipt, 'B-FLOW-FLOW', seal, matrix, base,
                                        manifest['source_selection_seal']['sha256'])


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ScoringAcceptance))
    here = Path(__file__).resolve().parent
    receipt = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), synthetic_only=True,
        synthetic_manifest_units=480, synthetic_array_fixture_cells=2,
        real_battery_arrays_read=0, server_accesses=0, optimizer_updates=0,
        bootstrap_replicates=scoring.BOOTSTRAPS, bootstrap_seed=scoring.BOOTSTRAP_SEED,
        family_comparisons=scoring.FAMILIES,
        code_sha256={name:scoring.sha256(here / name) for name in
                     ('score_mechanism_study.py', 'legacy_head_anchor_score.py', 'test_score_mechanism_study.py')})
    scoring.write_json(here / 'SCORER_SYNTHETIC_ACCEPTANCE.json', receipt)
    raise SystemExit(not result.wasSuccessful())
