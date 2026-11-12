"""Synthetic-only acceptance for local statistics, role isolation and cache identity."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from . import common as c
from . import data as d


class SourceContextChecks(unittest.TestCase):
    def setUp(self):
        self.base = Path(tempfile.mkdtemp(prefix='fdg_ds_', dir=Path(__file__).resolve().parent))
        self.root = self.base / 'project'
        self.root.mkdir()
        self.patches = [patch.object(c, 'ROOT', self.root),
                        patch.object(c, 'PRIVATE', self.root / '.cache' / c.STAGE),
                        patch.object(c, 'PUBLIC', self.root / 'results' / c.STAGE),
                        patch.object(c, 'REPORT', self.root / 'report' / c.STAGE),
                        patch.object(c, 'CONFIG', self.root / 'configs' / c.STAGE),
                        patch.object(d, 'DOMAIN_COUNTS', {name: 2 for name in d.DOMAIN_COUNTS})]
        for item in self.patches:
            item.start()
        self.sealed, self.seal_calls = False, 0
        def seal():
            self.seal_calls += 1
            if not self.sealed:
                raise ValueError('SYNTHETIC_SOURCE_SEAL_NOT_COMPLETE')
        self.patches.append(patch.object(c, 'verify_source_seal', seal))
        self.patches[-1].start()
        self.make_original_fixture()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        assert self.base.name.startswith('fdg_ds_')
        assert self.base.resolve().parent == Path(__file__).resolve().parent
        assert self.root.resolve().parent == self.base.resolve()
        shutil.rmtree(self.base)

    def make_original_fixture(self):
        domains = sorted(d.DOMAIN_COUNTS)
        self.domain_by_name = {}
        physical, masks, reference_rows = {}, {}, {}
        point = np.linspace(0., 1., 150, dtype=np.float32)
        record = np.arange(100, dtype=np.float32)
        for domain_index, domain in enumerate(domains):
            for role_index in (0, 1):
                name = domain + '_SYNTHETIC_' + str(role_index)
                self.domain_by_name[name] = domain
                value = np.empty((100, 2, 150, 3), np.float32)
                scale = 1. + domain_index * .2 + role_index * .02
                value[..., 0] = 3. + point[None, None, :] * .5 + record[:, None, None] * .0001
                value[..., 1] = scale * (1. + point[None, None, :])
                value[..., 2] = scale * point[None, None, :] * (1. - record[:, None, None] * .001)
                if domain == 'CALCE':
                    value[..., 2] = 0.
                mask = np.ones((100, 2, 150), bool)
                mask[:, 1, :3] = False
                value[~mask] = np.nan
                physical[name], masks[name] = value, mask
                token = __import__('hashlib').sha256(name.encode()).hexdigest()
                path = d.old_root() / 'data/physical_cells' / (token + '.npz')
                c.save_arrays(path, physical_viq=value, point_mask=mask)
                reference_rows[name] = dict(physical_cache=dict(path=path.relative_to(d.old_root()).as_posix(),
                                                               sha256=c.sha(path)))
        c.write(d.old_root() / 'data/REFERENCE_CELL_STATISTICS.json', dict(cells=reference_rows))
        artifacts = {}
        for fold in d.FOLDS:
            folder = d.old_root() / 'data/folds' / fold
            roles = dict(train=[name for name in sorted(physical) if self.domain_by_name[name] != fold and name.endswith('_0')],
                         val=[name for name in sorted(physical) if self.domain_by_name[name] != fold and name.endswith('_1')],
                         test=[name for name in sorted(physical) if self.domain_by_name[name] == fold])
            rows = [d.signal_statistics(physical[name], masks[name]) for name in roles['train']]
            raw_scaler = d.scaler_from_statistics(rows)
            ref_stats = []
            for name in roles['train']:
                info = d.reference_scale(physical[name], masks[name])
                if info['valid']:
                    quotient = np.where(masks[name][..., None], physical[name], 0.).astype(np.float64)
                    quotient[..., 1:3] /= info['scale']
                    ref_stats.append(d.signal_statistics(quotient, masks[name]))
            ref_scaler = d.scaler_from_statistics(ref_stats)
            c.write(folder / 'roles.json', roles)
            c.write(folder / 'scaler.json', raw_scaler)
            c.write(folder / 'reference_scaler.json', ref_scaler)
            for role, names in roles.items():
                views = [d.construct_views(physical[name], masks[name], raw_scaler, ref_scaler) for name in names]
                targets = np.repeat(np.linspace(1., -.1, 5000, dtype=np.float32)[None], len(names), axis=0)
                mask = np.ones_like(targets, bool)
                mask[:, :100] = False
                pack = dict(ids=np.asarray(names), domains=np.asarray([self.domain_by_name[name] for name in names]),
                    raw=np.stack([view[0] for view in views]), reference=np.stack([view[1] for view in views]),
                    point_mask=np.stack([masks[name] for name in names]), query_records=d.QUERY.copy(),
                    target_encoded=targets, loss_mask=mask, score_mask=mask.copy(),
                    anchor_label_encoded=targets[:, 99].copy(), anchor_capacity_state=np.ones(len(names), np.uint8),
                    capacity_state=np.ones_like(targets, np.uint8))
                path = folder / (role + '.npz')
                c.save_arrays(path, **pack)
                c.write(folder / (role + '.json'), dict(archive=dict(sha256=c.sha(path))))
                if role == 'test':
                    c.write(self.root / 'results' / d.F0_STAGE / 'evaluations' /
                            ('formal__SYNTHETIC__' + fold + '__seed2024.json'),
                            dict(fold=fold, target_archive_sha256=c.sha(path)))
            for filename in ('roles.json', 'scaler.json', 'reference_scaler.json',
                             'train.npz', 'train.json', 'val.npz', 'val.json'):
                path = folder / filename
                artifacts[path.relative_to(self.root).as_posix()] = c.sha(path)
        c.write(self.root / 'report' / d.F0_STAGE / 'EXPERIMENT_LOCK.json', dict(artifact_sha256=artifacts))

    def test_01_client_merge_preserves_between_cell_variance_and_server_summary_interface(self):
        first = np.asarray([[1.e6, 2., 3.], [1.e6 + .1, 2.1, 3.1]], np.float64)
        second = np.asarray([[1.e6 + 5., 4., 8.], [1.e6 + 6., 5., 9.]], np.float64)
        rows = [d.signal_statistics(x, np.ones(len(x), bool)) for x in (first, second)]
        merged = d.merge_statistics(rows)
        scaler = d.scaler_from_statistics([merged])
        observed = np.concatenate((first, second))
        np.testing.assert_allclose(scaler['mean'], observed.mean(0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scaler['scale'], observed.std(0), rtol=1e-10, atol=1e-10)
        with self.assertRaisesRegex(ValueError, 'NO_VALID_REFERENCE'):
            d.aggregate_client_statistics([dict(client='SYNTHETIC', raw=merged, normalized=None,
                reference_valid_batteries=0, train_batteries=2)])

    def test_02_proxy_excludes_four_domains_from_training_and_scalers(self):
        folder = d.directory('UL_PUR', 'proxy')
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'CONTEXT.json.incoming').write_bytes(b'SYNTHETIC_INTERRUPTED_ATOMIC_WRITE')
        proxy = d.prepare_context('UL_PUR', 'proxy')
        self.assertEqual(len(proxy['clients']), 5)
        self.assertFalse(set(proxy['clients']) & set(d.PROXY_HELDOUT))
        train = d.load_context('UL_PUR', 'proxy', 'train')
        unseen = d.load_context('UL_PUR', 'proxy', 'unseen')
        self.assertEqual(set(unseen['domains']), set(d.PROXY_HELDOUT))
        self.assertEqual(len(unseen['ids']), 8)
        self.assertFalse(set(train['ids']) & set(unseen['ids']))
        self.assertTrue(np.isfinite(train['raw']).all() and np.isfinite(unseen['reference']).all())
        self.assertEqual(self.seal_calls, 0)
        summary = c.read(d.directory('UL_PUR', 'proxy') / 'CLIENT_STATISTICS.json')
        self.assertFalse(summary['server_receives_raw_arrays'])
        self.assertTrue(all(row['client'] not in d.PROXY_HELDOUT for row in summary['clients']))
        self.assertEqual(sum(row['train_batteries'] for row in summary['clients']), len(train['ids']))
        old, _ = d.original_role('UL_PUR', 'train')
        lookup = {str(name): index for index, name in enumerate(old['ids'])}
        for index, name in enumerate(train['ids']):
            np.testing.assert_array_equal(train['target_encoded'][index], old['target_encoded'][lookup[str(name)]])
            np.testing.assert_array_equal(train['capacity_state'][index], old['capacity_state'][lookup[str(name)]])
        fallback = np.flatnonzero(train['domains'] == 'CALCE')
        self.assertEqual(len(fallback), 1)
        np.testing.assert_array_equal(train['raw'][fallback], train['reference'][fallback])
        np.testing.assert_array_equal(train['raw'][..., 0], train['reference'][..., 0])

    def test_03_full_roles_identity_target_gate_and_readonly_source_hash(self):
        receipt = d.prepare_context('UL_PUR', 'full')
        self.assertEqual(len(receipt['clients']), 9)
        train = d.load_context('UL_PUR', 'full', 'train')
        old, _ = d.original_role('UL_PUR', 'train')
        np.testing.assert_array_equal(train['ids'], old['ids'])
        np.testing.assert_array_equal(train['point_mask'], old['point_mask'])
        before = c.sha(d.directory('UL_PUR', 'full') / 'CONTEXT.json')
        with self.assertRaisesRegex(ValueError, 'SOURCE_SEAL_NOT_COMPLETE'):
            d.load_context('UL_PUR', 'full', 'test')
        self.assertFalse((d.directory('UL_PUR', 'full') / 'test.npz').exists())
        self.sealed = True
        target = d.load_context('UL_PUR', 'full', 'test')
        self.assertTrue((target['domains'] == 'UL_PUR').all())
        self.assertEqual(c.sha(d.directory('UL_PUR', 'full') / 'CONTEXT.json'), before)
        d.verify_context('UL_PUR', 'full')
        stats = d.directory('UL_PUR', 'full') / 'CLIENT_STATISTICS.json'
        stats.write_bytes(stats.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'FROZEN_SOURCE_CONTEXT_CHANGED'):
            d.load_context('UL_PUR', 'full', 'train')

    def test_04_reference_uses_only_twenty_slots_and_invalid_values_are_cleaned(self):
        name = 'HUST_SYNTHETIC_0'
        rows = c.read(d.old_root() / 'data/REFERENCE_CELL_STATISTICS.json')['cells']
        values, mask = d.physical_cell(name, rows)
        original = d.reference_scale(values, mask)
        values[20:, ..., 2] *= 1000.
        self.assertEqual(d.reference_scale(values, mask), original)
        scaler = d.scaler_from_statistics([d.signal_statistics(values, mask)])
        standardized = d.standardize(values, mask, scaler)
        self.assertTrue(np.isfinite(standardized).all())
        self.assertTrue((standardized[~mask] == 0).all())


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SourceContextChecks))
    receipt = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests_run=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), synthetic_only=True,
        real_battery_arrays_or_weights_opened=0, real_target_labels_read=0,
        optimizer_updates=0, source_sha256=c.sha(Path(d.__file__)), test_sha256=c.sha(Path(__file__)))
    destination = Path(__file__).resolve().parents[1] / 'private/DATA_SYNTHETIC_ACCEPTANCE.json'
    c.write(destination, receipt)
    raise SystemExit(0 if result.wasSuccessful() else 1)
