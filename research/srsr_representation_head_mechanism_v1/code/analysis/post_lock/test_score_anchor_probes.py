"""Small synthetic-array checks; no real study arrays are opened."""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest import mock

import numpy as np

import score_anchor_probes as s
from assemble_final_manifest import Assembly


def arrays():
    encoded = np.asarray([0.0, 0.25, -0.25], dtype=np.float64)
    labels = np.asarray([0.5, 0.5, np.nan], dtype=np.float32)
    support = np.asarray([True, True, False])
    label_native = np.full(3, np.nan)
    label_native[support] = s.native(labels[support])
    return dict(prediction_encoded=encoded, prediction_native=s.native(encoded),
        anchor_label_encoded=labels, anchor_label_native=label_native, anchor_capacity_state=np.asarray([1, 1, 0]),
        anchor_mask=support, MAPE_mask=support, ids=np.asarray(['x', 'y', 'z']), domains=np.asarray(['HUST'] * 3),
        frozen_anchor_encoded=np.zeros(3, dtype=np.float32))


def unit(seed=31415, encoder='FLOW'):
    return dict(seed=seed, encoder=encoder, fold='HUST')


class AnchorProbeTests(unittest.TestCase):
    def test_native_FP32_decode_and_unsupported_NaN(self):
        rows = s.rows_from_arrays(arrays(), unit(), 'ALL_SOURCE', 'target')
        self.assertEqual(len(rows), 3)
        self.assertIsNone(rows[-1]['absolute_error'])
        self.assertEqual(s.metrics(rows)['anchor_support'], 2)

    def test_RMSE_is_root_mean_square(self):
        rows = s.rows_from_arrays(arrays(), unit(), 'ALL_SOURCE', 'target')
        rows[0]['absolute_error'], rows[0]['squared_error'] = 0.0, 0.0
        rows[1]['absolute_error'], rows[1]['squared_error'] = 2.0, 4.0
        metrics = s.metrics(rows)
        self.assertAlmostEqual(metrics['native_MAE'], 1.0)
        self.assertAlmostEqual(metrics['native_RMSE'], np.sqrt(2))

    def test_seed_risks_average_not_prediction_ensemble(self):
        rows = []
        for seed, error in zip(s.SEEDS, (-1., 1., 2.)):
            pack = s.rows_from_arrays(arrays(), unit(seed), 'ALL_SOURCE', 'target')
            pack[0].update(signed_error=error, absolute_error=abs(error), squared_error=error ** 2)
            rows.extend(pack)
        cells = s.average_seeds(rows)
        first = next(row for row in cells if row['id'] == 'x')
        self.assertAlmostEqual(first['absolute_error'], 4 / 3)
        self.assertAlmostEqual(first['squared_error'], 2.0)

    def test_source_overlapping_contexts_remain_separate(self):
        rows = []
        for seed in s.SEEDS:
            for context in ('MATR', 'SNL'):
                u = dict(unit(seed), fold=context)
                rows.extend(s.rows_from_arrays(arrays(), u, 'ALL_SOURCE', 'source_validation'))
        cells = s.average_seeds(rows)
        self.assertEqual(len(cells), 6)
        self.assertEqual({row['context_fold'] for row in cells}, {'MATR', 'SNL'})

    def test_three_seed_support_mismatch_rejected(self):
        rows = []
        for seed in s.SEEDS:
            pack = s.rows_from_arrays(arrays(), unit(seed), 'ALL_SOURCE', 'target')
            if seed == 1234:
                pack[0]['anchor_support'] = 0
            rows.extend(pack)
        with self.assertRaisesRegex(ValueError, 'SUPPORT_CHANGED'):
            s.average_seeds(rows)

    def test_source_effect_positive_means_Flow_more_readable(self):
        rows = []
        for encoder, error in zip(s.ENCODERS, (.1, .2, .3)):
            for seed in s.SEEDS:
                pack = s.rows_from_arrays(arrays(), unit(seed, encoder), 'ALL_SOURCE', 'source_validation')
                for row in pack[:2]:
                    row.update(absolute_error=error, squared_error=error ** 2)
                rows.extend(pack)
        contrasts = s.source_contrasts(s.average_seeds(rows))
        self.assertAlmostEqual(contrasts[0]['effect'], .1)
        self.assertAlmostEqual(contrasts[1]['effect'], .2)

    def test_target_bootstrap_determinism_family_and_same_cell_matching(self):
        rows = []
        for domain in s.DOMAINS:
            for index in range(3):
                for encoder, error in zip(s.ENCODERS, (.1, .2, .3)):
                    rows.append(dict(encoder=encoder, domain=domain, id=f'{domain}_{index}',
                        anchor_support=1, label_native=.9, absolute_error=error,
                        squared_error=error ** 2))
        first = s.target_contrasts(rows)
        second = s.target_contrasts(rows)
        self.assertEqual(first, second)
        primary, domains, omissions = first
        self.assertEqual((len(primary), len(domains), len(omissions)), (2, 20, 20))
        self.assertAlmostEqual(primary[0]['effect'], .1)
        self.assertAlmostEqual(primary[1]['effect'], .2)
        self.assertEqual(primary[0]['bootstrap_replicates'], 10000)
        self.assertIn('lower97_5', primary[0])

    def test_non_native_prediction_units_rejected(self):
        pack = arrays()
        pack['prediction_native'] = pack['prediction_encoded'].copy()
        with self.assertRaises(AssertionError):
            s.rows_from_arrays(pack, unit(), 'ALL_SOURCE', 'target')

    def test_all90_synthetic_target_archives_and_reports(self):
        # Only the already separately tested global 360 gate is mocked here.
        # The 90 A receipts, arrays, support, hashes and summaries are real QA I/O.
        with tempfile.TemporaryDirectory(prefix='mock_A90_', dir=Path(__file__).resolve().parent) as temporary:
            assembly = Assembly(Path(temporary), '1' * 64)
            units = [dict(name=f'{encoder}__{domain}__seed{seed}', encoder=encoder, fold=domain, seed=seed)
                     for encoder in s.ENCODERS for domain in s.DOMAINS for seed in s.SEEDS]
            assembly.spec = dict(encoder_units=units)
            assembly.seal_entry = dict(path='mock-source-seal', sha256='2' * 64)
            source = dict(context_receipt_sha256={})
            source_entry = dict(path='mock-A900-seal', sha256='3' * 64)
            artifacts = {}
            for u in units:
                count = s.COUNTS[u['fold']]
                prediction = np.full(count, {'FLOW': .1, 'DIRECT': 0., 'QUERY': -.1}[u['encoder']])
                labels = np.full(count, .2, dtype=np.float32)
                support = np.ones(count, dtype=np.bool_)
                if u['fold'] == 'HUST':
                    support[:12] = False
                label_native = np.full(count, np.nan)
                label_native[support] = s.native(labels[support])
                pack = dict(prediction_encoded=prediction, prediction_native=s.native(prediction),
                    anchor_label_encoded=labels, anchor_label_native=label_native, anchor_capacity_state=support.astype(int),
                    anchor_mask=support, MAPE_mask=support, ids=np.asarray([u['fold'] + '_' + str(i) for i in range(count)]),
                    domains=np.asarray([u['fold']] * count), frozen_anchor_encoded=np.zeros(count, dtype=np.float32))
                path = assembly.private / 'anchor_probes' / u['name'] / 'target.npz'
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **pack)
                archive_relative = path.relative_to(assembly.root).as_posix()
                artifacts[archive_relative] = s.sha(path)
                source_context_path = assembly.public / 'anchor_probe_receipts' / (u['name'] + '.json')
                s.write_json(source_context_path, dict(fits=[dict(fit_name='ALL', coefficient_sha256='4' * 64,
                                                                 fit_identity_sha256='5' * 64)]))
                source['context_receipt_sha256'][u['name']] = s.sha(source_context_path)
                receipt_path = assembly.public / 'anchor_probe_target_receipts' / (u['name'] + '.json')
                s.write_json(receipt_path, dict(status='COMPLETE_TARGET_ANCHOR_PROBE', unit=u,
                    source_fit_name='ALL', source_readout_reselected=False, analytic_fits_performed=0,
                    new_optimizer_updates=0, target_used_for_selection=False,
                    source_selection_seal_sha256='2' * 64, a_source_probes_sha256='3' * 64,
                    source_context_receipt_sha256=source['context_receipt_sha256'][u['name']],
                    coefficient_sha256='4' * 64, coefficient_fit_identity_sha256='5' * 64,
                    artifact_sha256={archive_relative: artifacts[archive_relative]}))
                artifacts[receipt_path.relative_to(assembly.root).as_posix()] = s.sha(receipt_path)
            s.write_json(assembly.public / 'A_TARGET_PROBES_COMPLETE.json', dict(
                status='ALL90_TARGET_ANCHOR_PROBES_COMPLETE', contexts=90, analytic_fits_performed=0,
                target_used_for_selection=False, new_optimizer_updates=0,
                source_selection_seal_sha256='2' * 64, artifact_sha256=artifacts))
            public = assembly.root / 'public_synthetic_outputs'
            private = assembly.root / 'private_synthetic_outputs'
            with mock.patch.object(assembly, 'source_gate'), mock.patch.object(s, 'source_probe_gate', return_value=(source, source_entry)):
                receipt = s.run(assembly, 'target', public, private)
            self.assertEqual(receipt['seed_rows'], 576 * 3 * 3)
            self.assertEqual(receipt['cell_context_rows'], 576 * 3)
            summary = (public / 'A_TARGET_MODEL_SUMMARY.csv').read_text(encoding='utf-8-sig')
            self.assertIn('564', summary)
            seed_summary = (public / 'A_TARGET_MODEL_SEED_SUMMARY.csv').read_text(encoding='utf-8-sig')
            self.assertIn('single_fitted_seed_cell_risks', seed_summary)
            self.assertNotIn('three_seed_cell_risks', seed_summary)
            self.assertNotIn(str(assembly.root), (public / 'A_TARGET_ARRAY_REPLAY.json').read_text())


if __name__ == '__main__':
    unittest.main()
