"""Synthetic byte fixtures only; no scientific arrays or server access."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import assemble_final_manifest as a


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding='utf-8')
    return a.sha(path)


class Fixtures:
    def __init__(self, root):
        self.root = root
        self.public = root / 'results' / a.STAGE
        self.private = root / '.cache' / a.STAGE
        self.lock_path = root / 'report' / a.STAGE / 'EXPERIMENT_LOCK.json'
        placeholder = root / 'private' / 'MOCK_BYTES_NOT_A_CHECKPOINT_OR_NPZ.bin'
        placeholder.parent.mkdir(parents=True)
        placeholder.write_bytes(b'SYNTHETIC_METADATA_FIXTURE_ONLY_NO_NUMERICAL_ARRAYS')
        self.placeholder = placeholder
        self.placeholder_sha = a.sha(placeholder)
        self.code_path = root / 'scripts' / 'viq10lodo_representation_head_mechanism_v1' / 'evaluate.py'
        self.code_path.parent.mkdir(parents=True)
        self.code_path.write_text('# synthetic fixture, never executed\n')
        self.code_sha = a.sha(self.code_path)
        self.units = [dict(name=f'{arm}__{fold}__seed{seed}', arm=arm, fold=fold, seed=seed)
                      for arm in a.NEW_MODELS for fold in a.DOMAINS for seed in a.SEEDS]
        self.contexts = [dict(name=f'{enc}__{fold}__seed{seed}', encoder=enc, fold=fold, seed=seed)
                         for enc in a.ENCODERS for fold in a.DOMAINS for seed in a.SEEDS]
        spec = dict(stage=a.STAGE, folds=a.DOMAINS, seeds=a.SEEDS, new_units=self.units, encoder_units=self.contexts)
        spec_path = root / 'configs' / a.STAGE / 'SPEC.json'
        spec_sha = dump(spec_path, spec)
        source_bindings = self.private / 'SOURCE_BINDINGS.json'
        bindings_sha = dump(source_bindings, dict(units=[dict(unit,
            selected_checkpoint_sha256=self.placeholder_sha) for unit in self.contexts]))
        lock = dict(status='FROZEN_BEFORE_FIRST_NEW_NEURAL_UPDATE', units=self.units, new_fits=360,
            analytic_probe_fits=900, reused_future_evaluation_units=120, forecast_main_units=480,
            target_used_for_selection=False, target_scored=False,
            code_sha256={self.code_path.relative_to(root).as_posix(): self.code_sha},
            artifact_sha256={spec_path.relative_to(root).as_posix(): spec_sha,
                             source_bindings.relative_to(root).as_posix(): bindings_sha})
        self.lock_sha = dump(self.lock_path, lock)
        self.a_source()
        self.source()
        self.targets()
        self.old()
        self.caches()

    def bytes_file(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.placeholder.read_bytes())
        return self.placeholder_sha

    def entry(self, path):
        return dict(path=str(path), sha256=a.sha(path))

    def a_source(self):
        artifacts = {self.placeholder.relative_to(self.root).as_posix(): self.placeholder_sha}
        receipts = {}
        for unit in self.contexts:
            fits = [dict(fit_name='ALL')] + [dict(fit_name='LEAVE_' + domain)
                    for domain in a.DOMAINS if domain != unit['fold']]
            payload = dict(status='COMPLETE_SOURCE_ANCHOR_PROBE_CONTEXT', unit=unit,
                probe_fits_completed=10, fits=fits, target_used_for_selection=False, target_arrays_decoded=0,
                artifact_sha256={self.placeholder.relative_to(self.root).as_posix(): self.placeholder_sha})
            path = self.public / 'anchor_probe_receipts' / (unit['name'] + '.json')
            receipts[unit['name']] = dump(path, payload)
            artifacts[path.relative_to(self.root).as_posix()] = receipts[unit['name']]
        payload = dict(status='ALL900_SOURCE_ANCHOR_PROBES_COMPLETE', contexts=90,
            probe_fits_completed=900, lock_sha256=self.lock_sha, target_used_for_selection=False,
            source_validation_used_for_hyperparameter_selection=False, new_optimizer_updates=0,
            target_scored=False, context_receipt_sha256=receipts, artifact_sha256=artifacts)
        self.probe_sha = dump(self.public / 'A_SOURCE_PROBES_COMPLETE.json', payload)

    def source(self):
        fit_shas, replay_shas = {}, {}
        for unit in self.units:
            name = unit['name']
            self.bytes_file(self.private / 'fits' / name / 'selected.pt')
            self.bytes_file(self.private / 'evaluations' / name / 'source.npz')
            fit = dict(status='COMPLETE', unit=unit, lock_sha256=self.lock_sha,
                selected_checkpoint_sha256=self.placeholder_sha, selected_update=100,
                successful_updates=2500, validation_count=25)
            fit_shas[name] = dump(self.public / 'fits' / (name + '.json'), fit)
            replay = dict(status='COMPLETE_SOURCE_ONLY', unit=unit, lock_sha256=self.lock_sha,
                fit_receipt_sha256=fit_shas[name], evaluator_sha256=self.code_sha,
                selected_checkpoint_sha256=self.placeholder_sha, selected_update=100,
                validation_candidates_replayed=25, independent_checks=1, target_scored=False,
                target_used_for_selection=False, new_optimizer_updates=0,
                selected_model_state_sha256='f' * 64,
                outputs=dict(source=dict(archive_sha256=self.placeholder_sha)))
            replay_shas[name] = dump(self.public / 'source_replay_receipts' / (name + '.json'), replay)
        seal = dict(status='ALL360_SOURCE_FITS_AND_A_PROBES_SEALED', lock_sha256=self.lock_sha,
            analytic_probe_fits=900, analytic_probe_contexts=90, new_source_fits=360,
            fit_receipt_sha256=fit_shas, source_replay_sha256=replay_shas,
            a_source_probes_sha256=self.probe_sha, target_used_for_selection=False,
            target_scored=False, new_optimizer_updates=0)
        self.seal_sha = dump(self.public / 'SOURCE_SELECTIONS_SEALED.json', seal)

    def targets(self):
        for unit in self.units:
            name = unit['name']
            self.bytes_file(self.private / 'evaluations' / name / 'target.npz')
            replay_path = self.public / 'source_replay_receipts' / (name + '.json')
            receipt = dict(status='COMPLETE', unit=unit, lock_sha256=self.lock_sha,
                source_selection_seal_sha256=self.seal_sha, source_replay_receipt_sha256=a.sha(replay_path),
                a_source_probes_sha256=self.probe_sha, selected_checkpoint_sha256=self.placeholder_sha,
                selected_update=100, selected_model_state_sha256='f' * 64,
                outputs=dict(target=dict(archive_sha256=self.placeholder_sha)), new_optimizer_updates=0,
                target_used_for_selection=False)
            dump(self.public / 'evaluation_receipts' / (name + '.json'), receipt)

    def old(self):
        cohort = {domain + '_' + str(index): dict(domain=domain)
                  for domain, count in zip(a.DOMAINS, (5, 44, 142, 103, 30, 48, 32, 101, 69, 2))
                  for index in range(count)}
        cohort_path = self.root / 'old' / 'cohort.json'
        dump(cohort_path, dict(cells=cohort))
        support_path = self.root / 'old' / 'support.json'
        dump(support_path, dict(source_only=True, folds=[dict(fold=domain) for domain in a.DOMAINS]))
        models = []
        for alias in a.REUSE_ALIASES.values():
            units = []
            for fold in a.DOMAINS:
                for seed in a.SEEDS:
                    path = self.root / 'old' / f'{alias}_{fold}_{seed}.json'
                    receipt = dict(status='COMPLETE', target_used_for_selection=False,
                        unit=dict(fold=fold, seed=seed), outputs=dict(target=dict(archive_sha256=self.placeholder_sha)))
                    if alias == 'SR111-FLOW' and seed == 2024:
                        receipt = dict(status='COMPLETE', target_used_for_selection=False,
                            linux_replay=dict(heldout=dict(archive_sha256=self.placeholder_sha)))
                    dump(path, receipt)
                    unit = dict(fold=fold, seed=seed, output_role='target', archive=self.entry(self.placeholder),
                        receipt=self.entry(path), private_legacy_metadata=dict(retained=True))
                    if 'linux_replay' in receipt:
                        unit['receipt_output_path'] = ['linux_replay', 'heldout']
                    units.append(unit)
            models.append(dict(name=alias, status='CERTIFIED_COMPLETE', units=units))
        value = dict(schema_version=1, domains=a.DOMAINS, seeds=a.SEEDS, cohort_manifest=self.entry(cohort_path),
            source_query_support=self.entry(support_path), models=models,
            final_candidate_pool_sealed=True, pending_artifacts=[])
        self.old_path = self.root / 'old' / 'BASE270_METADATA_MOCK.json'
        self.old_sha = dump(self.old_path, value)

    def caches(self):
        for unit in self.contexts:
            if unit['encoder'] != 'FLOW':
                continue
            for role, label in (('val', 'source'), ('test', 'target')):
                cache_path = self.private / 'flow_diagnostics' / unit['name'] / (label + '.npz')
                reference = self.private / 'references' / unit['name'] / (label + '.npz')
                self.bytes_file(cache_path)
                self.bytes_file(reference)
                cache = dict(status='COMPLETE_LABEL_FREE_FLOW_STATE_CACHE', role=role,
                    archive_sha256=self.placeholder_sha, reference_prediction_sha256=self.placeholder_sha,
                    labels_or_future_support_in_cache=False, optimizer_updates=0,
                    selected_checkpoint_sha256=self.placeholder_sha, selected_model_state_sha256='f' * 64)
                prediction = dict(status='COMPLETE_FROZEN_SELECTED_REFERENCE', encoder='FLOW',
                    fold=unit['fold'], seed=unit['seed'], role=role, optimizer_updates=0,
                    archive_sha256=self.placeholder_sha, selected_checkpoint_sha256=self.placeholder_sha,
                    selected_model_state_sha256='f' * 64,
                    source_selection_seal_sha256=self.seal_sha if role == 'test' else None)
                dump(cache_path.with_suffix('.json'), cache)
                dump(reference.with_suffix('.json'), prediction)


class AssemblerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='mock_manifest_', dir=Path(__file__).resolve().parent)
        cls.fixture = Fixtures(Path(cls.temp.name).resolve())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def assembler(self):
        return a.Assembly(self.fixture.root, self.fixture.lock_sha)

    def test_complete480_and_nested_legacy_preserved(self):
        result = self.assembler().assemble_future(self.fixture.old_path, self.fixture.old_sha)
        self.assertEqual(sum(len(group['units']) for group in result['models']), 480)
        self.assertEqual(len(result['models']), 16)
        flow = result['models'][0]['units']
        self.assertEqual(next(row for row in flow if row['seed'] == 2024)['receipt_output_path'], ['linux_replay', 'heldout'])
        self.assertEqual(result['assembly']['target_arrays_decoded'], 0)

    def test_idempotent(self):
        first = self.assembler().assemble_future(self.fixture.old_path, self.fixture.old_sha)
        second = self.assembler().assemble_future(self.fixture.old_path, self.fixture.old_sha)
        self.assertEqual(first, second)

    def test_frozen480_scorer_accepts_receipt_schema_without_array_decode(self):
        script = Path(__file__).resolve().parents[1] / 'analysis' / 'score_mechanism_study.py'
        loader = importlib.util.spec_from_file_location('frozen480_scorer_schema_test', script)
        scorer = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(scorer)
        result = self.assembler().assemble_future(self.fixture.old_path, self.fixture.old_sha)
        path = self.fixture.root / 'private' / 'FINAL480_METADATA_MOCK.json'
        a.write_immutable(path, result)
        _, units, cohort = scorer.verify_manifest(path)
        self.assertEqual(len(units), 480)
        self.assertEqual(sum(map(len, cohort.values())), 576)

    def test_wrong_lock_stops_before_target(self):
        with self.assertRaisesRegex(ValueError, 'ARTIFACT_SHA_CHANGED'):
            a.Assembly(self.fixture.root, '0' * 64).assemble_future(self.fixture.old_path, self.fixture.old_sha)

    def test_missing_source_gate_stops_before_target_access(self):
        source_seal = self.fixture.public / 'SOURCE_SELECTIONS_SEALED.json'
        renamed = source_seal.with_suffix('.saved')
        source_seal.rename(renamed)
        original_sha = a.sha
        def guarded(path):
            self.assertNotEqual(Path(path).name, 'target.npz')
            return original_sha(path)
        try:
            with mock.patch.object(a, 'sha', guarded), self.assertRaises(FileNotFoundError):
                self.assembler().assemble_future(self.fixture.old_path, self.fixture.old_sha)
        finally:
            renamed.rename(source_seal)

    def test_source_C_available_without_new_source_seal(self):
        seal = self.fixture.public / 'SOURCE_SELECTIONS_SEALED.json'
        renamed = seal.with_suffix('.saved')
        seal.rename(renamed)
        try:
            result = self.assembler().assemble_c('source')
            self.assertEqual(len(result['units']), 30)
            self.assertNotIn('source_selection_seal', result)
            with self.assertRaises(FileNotFoundError):
                self.assembler().assemble_c('target')
        finally:
            renamed.rename(seal)

    def test_target_C30_bound_to_new_seal(self):
        result = self.assembler().assemble_c('target')
        self.assertEqual(len(result['units']), 30)
        self.assertEqual(result['source_selection_seal']['sha256'], self.fixture.seal_sha)

    def test_path_mapping_preserves_SHA(self):
        assembly = a.Assembly(self.fixture.root, self.fixture.lock_sha,
            {'E:/old/private': str(self.fixture.placeholder.parent)})
        entry = assembly.authenticate_binding(dict(path='E:/old/private/' + self.fixture.placeholder.name,
            sha256=self.fixture.placeholder_sha))
        self.assertEqual(Path(entry['path']), self.fixture.placeholder)


if __name__ == '__main__':
    unittest.main()
