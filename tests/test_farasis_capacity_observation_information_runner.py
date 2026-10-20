"""V2 synthetic runner checks. core.fit is replaced: zero sklearn fits, no real cache.

Fixtures are retained in an isolated .cache namespace, never formal output paths.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import run_farasis_capacity_observation_information as runner


class SyntheticEstimator:
    def predict(self, matrix):
        return np.zeros(len(matrix), dtype=np.float64)


def input_record():
    return dict(constructible=True, capacity_history=[dict(capacity_valid=True,
        capacity_over_nominal=1.0, record_offset_from_reference_seconds=-60,
        available_offset_to_cutoff_seconds=-604800)], RAW_rpt_missing_rows=0,
        RAW_support_mask=False, RAW_valid_counts=dict(current=0, voltage=0, temperature=0),
        nominal_capacity_Ah=73.0, observed_age_seconds=604860,
        cutoff_offset_from_reference_seconds=604800, observed_absolute_charge_exposure=.4,
        integrated_coverage_seconds=50, unintegrated_observed_seconds=0,
        observed_tail_to_cutoff_seconds=0)


def empty_raw():
    return {name: np.empty(0, dtype=bool if name.endswith("valid") else np.float64) for name in
            ("offset_to_cutoff_seconds", "offset_from_reference_seconds", "current_A", "voltage_V",
             "temperature_C", "current_valid", "voltage_valid", "temperature_valid")}


class PrepareStore:
    def __init__(self, directory, units):
        self.units = {u["unit"]: u for u in units}

    def inputs(self, key):
        return input_record()

    def raw(self, key):
        return empty_raw()

    def support_certificate(self, key):
        return dict(valid_points=2, distinct_future_times=2, available_history_count=1)

    def targets(self, *args, **kwargs):
        raise AssertionError("PREPARE_MUST_NOT_DECODE_TARGETS")


class RunnerTests(unittest.TestCase):
    sklearn_fit_calls = 0
    mocked_fit_calls = 0

    def setUp(self):
        self.directory = ROOT / ".cache/autonomous_research_20261020/observation_information_v2_synthetic_tests" / uuid.uuid4().hex
        self.directory.mkdir(parents=True)
        self.private, self.public = self.directory / "private", self.directory / "public"
        for name, path in (("ORIGINAL_PRIVATE", self.directory / "original_private"),
                           ("ORIGINAL_PUBLIC", self.directory / "original_public")):
            guard_patch = patch.object(runner, name, path)
            guard_patch.start()
            self.addCleanup(guard_patch.stop)

    def test_support_certificate_uses_only_bound_counters(self):
        directory = self.directory / "F01"
        directory.mkdir()
        runner.write_json(directory / "DONE.json", dict(valid_future_records=3,
            valid_future_distinct_times=2, valid_available_history_count=1))
        (directory / "TARGETS.json").write_text("POISON_NOT_JSON", encoding="utf-8")
        store = runner.PrefixStore(self.directory, [dict(unit="F01")])
        self.assertEqual(store.support_certificate("F01"), dict(valid_points=3,
            distinct_future_times=2, available_history_count=1))

    def test_target_reader_refuses_heldout_before_open(self):
        store = runner.PrefixStore(self.directory, [dict(unit="F01")])
        with patch.object(runner, "read_json", side_effect=AssertionError("MUST_NOT_OPEN")):
            with self.assertRaisesRegex(runner.InformationBlocked, "TARGET_NOT_IN"):
                store.targets("F01", allowed={"F02"})

    def test_H_features_never_open_RAW(self):
        class Store:
            def inputs(self, key):
                return input_record()
            def raw(self, key):
                raise AssertionError("H_MUST_NOT_READ_RAW")
        names, _ = runner.core.prefix_features(input_record(), None, "H")
        lock = dict(feature_names={"H": list(names)}, metadata={"F01": dict(group="synthetic_group")})
        features = runner.features_for(Store(), lock, "H", ["F01"])
        self.assertNotIn("group", names)
        self.assertNotIn("cell_type", names)
        self.assertTrue(np.isfinite(features["F01"]["x"]).all())

    def test_prepare_has_12_units_192_budget_without_target_decode_or_fit(self):
        groups = [f"synthetic_group_{i}" for i in range(18)]
        folds = {g: i % 4 for i, g in enumerate(runner.group_order(groups))}
        units = [dict(unit=f"F{i+1:02}", fold=folds[groups[i % 18]],
                 record=dict(mapping=dict(group=groups[i % 18], cell_type="synthetic"))) for i in range(32)]
        class MissingGroupStore(PrepareStore):
            def inputs(self, key):
                record = input_record()
                if key == "F18":
                    record["constructible"] = False
                return record
        with patch.object(runner, "verify_prefix_stage", return_value=(units, dict(
                private_lock_sha256="a"*64, public_lock_sha256="b"*64))), \
             patch.object(runner, "qualification_binding", return_value=dict(synthetic_only=True)), \
             patch.object(runner, "acceptance_binding", return_value=dict(stage_total_synthetic_fit_attempts=2)), \
             patch.object(runner, "PrefixStore", MissingGroupStore), \
             patch.object(runner.core, "fit", side_effect=AssertionError("PREPARE_MUST_NOT_FIT")):
            result = runner.prepare(private=self.private, public=self.public,
                                    prefix_private=self.directory, prefix_public=self.directory)
        self.assertEqual(result["units"], 12)
        self.assertEqual(result["fit_budget"], 192)
        self.assertEqual(result["prepare_fits"], 0)
        lock = runner.read_json(self.private / "LOCK.json")
        self.assertEqual(len(lock["predictable"]), 31)
        self.assertNotIn("F18", lock["predictable"])
        for task in lock["tasks"]:
            self.assertFalse(set(task["training"]) & set(task["heldout"]))
            train_groups = {m["group"] for m in lock["metadata"].values() if m["fold"] != task["fold"]}
            self.assertEqual(set(task["inner_group_folds"]), train_groups)
            expected = {group: i % 3 for i, group in enumerate(runner.group_order(train_groups))}
            self.assertEqual(task["inner_group_folds"], expected)
            self.assertEqual(set(task["inner_group_folds"].values()), {0, 1, 2})

    def test_16_mocked_fits_tie_rule_replay_and_completed_hash_guard(self):
        training = [f"F{i:02}" for i in range(1, 7)]
        heldout = ["F07", "F08"]
        groups = {key: f"synthetic_g{i//2}" for i, key in enumerate(training)}
        inner = {g: i for i, g in enumerate(runner.group_order(groups.values()))}
        features = {key: dict(unit=key, group=groups.get(key, "synthetic_heldout"),
                     x=np.array([i, i/2], dtype=float), anchor=1.0) for i, key in enumerate(training + heldout)}
        task = dict(unit="H_F0", arm="H", fold=0, training=training, heldout=heldout,
                    inner_group_folds=inner, expected_fits=16)
        lock = dict(identity={"synthetic": True}, tasks=[task])
        self.private.mkdir()
        runner.write_json(self.private / "LOCK.json", lock)
        opens = []

        class Store:
            def targets(self, key, *, allowed):
                if key not in allowed or key in heldout:
                    raise AssertionError("HELDOUT_TARGET_OPEN")
                opens.append(key)
                return dict(provided_records=[dict(relative_calendar_day=h,
                    capacity_over_nominal=.99, query_support=True) for h in (10, 20)])

        def fake_fit(cells, candidate):
            RunnerTests.mocked_fit_calls += 1
            x = np.stack([c["x"] for c in cells])
            scale = x.std(axis=0); scale[scale == 0] = 1
            return dict(estimator=SyntheticEstimator(), mean=x.mean(axis=0), scale=scale,
                        family=candidate[1], candidate=candidate[0])

        with patch.object(runner, "load_locked", return_value=(lock, Store())), \
             patch.object(runner, "features_for", return_value=features), \
             patch.object(runner, "identity", return_value={"synthetic": True}), \
             patch.object(runner.core, "fit", side_effect=fake_fit) as fitting:
            result = runner.run_next(private=self.private, public=self.public,
                                     prefix_private=self.directory, prefix_public=self.directory)
            self.assertEqual(fitting.call_count, 16)
            self.assertEqual(result["selected_candidate"], "RIDGE_0.01")
            self.assertEqual(result["replay_models"], 16)
            self.assertFalse(set(opens) & set(heldout))
            self.assertIsNotNone(runner.verify_completed(task, self.private, self.public))
            with (self.private / task["unit"] / "FINAL_GRIDS.npz").open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaisesRegex(runner.InformationBlocked, "ARTIFACT_HASH_CHANGED"):
                runner.verify_completed(task, self.private, self.public)

    def test_global_halt_blocks_without_retry(self):
        self.private.mkdir()
        runner.write_json(self.private / "HALT.json", dict(automatic_retry=False))
        with patch.object(runner, "load_locked", side_effect=AssertionError("MUST_NOT_RESUME")):
            with self.assertRaisesRegex(runner.InformationBlocked, "PREVIOUS_FAILURE"):
                runner.run_next(private=self.private, public=self.public)

    def test_publication_flag_without_all_12_receipts_is_rejected(self):
        tasks = [dict(unit=f"H_F{i}") for i in range(12)]
        runner.write_json(self.public / "PREDICTION_BARRIER.json", dict(synthetic=True))
        with patch.object(runner, "verify_completed", return_value=None):
            with self.assertRaisesRegex(runner.InformationBlocked, "ALL_12"):
                runner.verify_publication(dict(tasks=tasks), self.private, self.public,
                                          self.directory / "NOT_OPENED.json")

    def test_claim_is_exclusive_and_failure_persists_halt(self):
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            with runner.exclusive(self.private, "synthetic"):
                with self.assertRaisesRegex(runner.InformationBlocked, "EXISTING_EXECUTION_CLAIM"):
                    with runner.exclusive(self.private, "synthetic_concurrent"):
                        self.fail("must not acquire second claim")
                raise RuntimeError("synthetic failure")
        self.assertTrue((self.private / "HALT.json").exists())
        self.assertTrue((self.private / "EXECUTION_CLAIM.json").exists())

    def test_core_historical_protocol_is_preserved_and_two_fits_accounted(self):
        core_receipt = self.directory / "CORE.json"
        runner_receipt = self.directory / "RUNNER.json"
        relative_protocol = runner.LEGACY_CORE_PROTOCOL.relative_to(ROOT).as_posix()
        current_protocol = runner.PROTOCOL.relative_to(ROOT).as_posix()
        root_core = Path(runner.core.__file__)
        core_evidence = dict(status="PASS_SYNTHETIC", tests_failed=0, real_training_fits=0,
            synthetic_sklearn_fit_attempts=2, synthetic_sklearn_fits_completed=2,
            source_sha256={relative_protocol: "a" * 64,
                           root_core.relative_to(ROOT).as_posix(): runner.sha(root_core)})
        runner.write_json(core_receipt, core_evidence)
        runner.write_json(runner_receipt, dict(status="PASS_SYNTHETIC", tests_failed=0,
            real_training_fits=0, synthetic_sklearn_fit_attempts=0, synthetic_sklearn_fits_completed=0,
            historical_core_acceptance_sha256=runner.sha(core_receipt),
            historical_core_protocol_sha256="a" * 64,
            source_sha256={current_protocol: runner.sha(runner.PROTOCOL)}))
        with patch.object(runner, "CORE_ACCEPTANCE", core_receipt), patch.object(runner, "RUNNER_ACCEPTANCE", runner_receipt):
            binding = runner.acceptance_binding()
        self.assertEqual(binding["stage_total_synthetic_fit_attempts"], 2)
        self.assertEqual(binding["runner_actual_sklearn_fits"], 0)
        self.assertEqual(binding["historical_core_protocol_sha256"], "a" * 64)
        self.assertEqual(binding["current_runner_protocol_sha256"], runner.sha(runner.PROTOCOL))

    def test_STOP_qualification_blocks_prepare_before_input_or_fit(self):
        from scripts import qualify_farasis_capacity_observations as qualifier
        runner.write_json(self.public / "observation_product_v2" / qualifier.CERTIFICATE, dict(status="STOP"))
        runner.write_json(self.public / "observation_product_v2" / qualifier.PUBLIC_LOCK, {})
        with patch.object(runner, "verify_prefix_stage", return_value=([], {})), \
             patch.object(runner.core, "fit", side_effect=AssertionError("MUST_NOT_FIT")), \
             patch.object(runner.PrefixStore, "inputs", side_effect=AssertionError("MUST_NOT_READ_INPUTS")):
            with self.assertRaises(qualifier.ObservationQualificationBlocked):
                runner.prepare(private=self.private, public=self.directory / "information_public",
                    prefix_private=self.directory, prefix_public=self.public)
        self.assertTrue((self.private / "HALT.json").exists())
        self.assertFalse((self.private / "LOCK.json").exists())

    def test_run_qualification_guard_hashes_only_without_requalification(self):
        from scripts import qualify_farasis_capacity_observations as qualifier
        paths = {key: self.directory / (key + ".json")
                 for key in runner.qualification_artifact_paths(self.public)}
        for path in paths.values():
            path.write_text("POISON_PRIVATE_JSON_MUST_NOT_DECODE", encoding="utf-8")
        binding = dict(namespace=qualifier.NAMESPACE, qualifier_identity={"synthetic": True},
            artifact_sha256={key: runner.sha(path) for key, path in paths.items()})
        with patch.object(qualifier, "verify_public_certificate_binding", side_effect=AssertionError("NO_REQUALIFICATION")), \
             patch.object(qualifier, "identity", return_value={"synthetic": True}), \
             patch.object(runner, "qualification_artifact_paths", return_value=paths), \
             patch.object(runner, "read_json", side_effect=AssertionError("NO_EVIDENCE_DECODING")):
            runner.verify_frozen_qualification(binding, self.public)
            paths["technical_v2_private_evidence"].write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(runner.InformationBlocked, "FROZEN_QUALIFICATION_IDENTITY_CHANGED"):
                runner.verify_frozen_qualification(binding, self.public)

    def test_original_formal_lock_or_ledger_blocks_before_inputs_and_fit(self):
        runner.write_json(runner.ORIGINAL_PUBLIC / "INFORMATION_LOCK.json", dict(synthetic=True))
        with patch.object(runner, "verify_prefix_stage", side_effect=AssertionError("MUST_NOT_OPEN_SOURCE")), \
             patch.object(runner.core, "fit", side_effect=AssertionError("MUST_NOT_FIT")):
            with self.assertRaisesRegex(runner.InformationBlocked, "ORIGINAL_192_FIT_PLAN"):
                runner.prepare(private=self.private, public=self.public,
                    prefix_private=self.directory, prefix_public=self.directory)
        self.assertFalse((self.private / "LOCK.json").exists())
        # Separate artificial metadata tree: never delete or alter a real lock.
        other_private, other_public = self.directory / "other_original_private", self.directory / "other_original_public"
        runner.write_json(other_private / "H_F0/TRAINING_LEDGER.json", dict(synthetic=True))
        with patch.object(runner, "ORIGINAL_PRIVATE", other_private), \
             patch.object(runner, "ORIGINAL_PUBLIC", other_public), \
             patch.object(runner, "read_json", side_effect=AssertionError("MUST_NOT_DECODE_ANY_LOCK_OR_INPUT")):
            with self.assertRaisesRegex(runner.InformationBlocked, "ORIGINAL_PLAN_TRAINING_LEDGER"):
                runner.load_locked(self.private, self.public, self.directory, self.directory)

    def test_prepared_qualification_without_actual_technical_proof_cannot_make_lock(self):
        from scripts import qualify_farasis_capacity_observations as qualifier
        certificate = dict(namespace=qualifier.NAMESPACE, identity={"synthetic": True},
            source_lock_sha="b"*64, source_private_lock_sha="a"*64,
            source_completion_sha="c"*64, unit_targets_sha256={}, unit_done_sha256={},
            original_192_fit_plan="NEVER_START", successor_cumulative_actual_fit_attempt_cap=192,
            training_matrix_generated=False, structural_proofs=[])
        paths = runner.qualification_artifact_paths(self.public)
        runner.write_json(paths["certificate"], certificate)
        binding = dict(public_lock_sha256="b"*64, private_lock_sha256="a"*64,
                       completion_sha256="c"*64, units={})
        with patch.object(runner, "verify_prefix_stage", return_value=([], binding)), \
             patch.object(qualifier, "verify_public_certificate_binding", return_value={}), \
             patch.object(qualifier, "identity", return_value={"synthetic": True}), \
             patch.object(runner.PrefixStore, "inputs", side_effect=AssertionError("MUST_NOT_READ_INPUTS")), \
             patch.object(runner.core, "fit", side_effect=AssertionError("MUST_NOT_FIT")):
            with self.assertRaisesRegex(runner.InformationBlocked, "ACTUAL_TECHNICAL_V2_PROOF_REQUIRED"):
                runner.prepare(private=self.private, public=self.directory / "information_public",
                               prefix_private=self.directory, prefix_public=self.public)
        self.assertFalse((self.private / "LOCK.json").exists())

    def test_score_uses_frozen_grids_only_after_full_publication_barrier(self):
        result = self._score_fixture()
        self.assertEqual(result["summary"]["ITV"]["full"]["overall"]["mae"], 0)
        self.assertTrue(result["qualification"]["qualifies_for_separately_registered_local_encoder_study"])
        for window in ("full", "near", "middle", "far"):
            shape = result["summary"]["ITV"][window]["shape_decomposition"]
            self.assertEqual(shape["centering_scope"], "each_cell_within_this_window")
            self.assertTrue(shape["full_curve_bias_not_reused"])
            self.assertTrue(shape["window_decompositions_are_not_additive"])

    def test_zero_best_control_is_inconclusive_not_ordinary_negative(self):
        result = self._score_fixture(zero_control=True)
        self.assertEqual(result["summary"]["IT"]["full"]["overall"]["mae"], 0)
        self.assertEqual(result["qualification"]["decision"], "INCONCLUSIVE_ZERO_CONTROL_RISK")
        self.assertIsNone(result["qualification"]["relative_gain_vs_strongest_control"])
        self.assertFalse(result["qualification"]["qualifies_for_separately_registered_local_encoder_study"])

    def test_window_shape_uses_own_bias_and_is_not_additive(self):
        target = dict(provided_records=[dict(relative_calendar_day=h, capacity_over_nominal=q,
                    query_support=True) for h, q in ((10, .9), (20, .8), (100, .7), (200, .6))])
        rows = {window: runner.core.score_grid(np.ones(366), target, "synthetic", "F01", window)
                for window in ("full", "near", "far")}
        self.assertAlmostEqual(rows["full"]["bias"], .25)
        self.assertAlmostEqual(rows["near"]["bias"], .15)
        self.assertAlmostEqual(rows["far"]["bias"], .35)
        self.assertNotAlmostEqual(rows["full"]["residual_mse"],
                                  rows["near"]["residual_mse"] + rows["far"]["residual_mse"])

    def _score_fixture(self, zero_control=False):
        self.private.mkdir()
        keys = [f"F{i+1:02}" for i in range(32)]
        metadata = {key: dict(group=f"synthetic_group_{i//2}", fold=(i//2) % 4,
                             cell_type="synthetic_type") for i, key in enumerate(keys)}
        tasks = [dict(unit=f"{arm}_F{fold}", arm=arm, fold=fold,
                      heldout=[k for k in keys if metadata[k]["fold"] == fold])
                 for fold in range(4) for arm in runner.core.ARMS]
        lock = dict(tasks=tasks, metadata=metadata, predictable=keys)
        runner.write_json(self.private / "LOCK.json", lock)
        runner.write_json(self.public / "INFORMATION_LOCK.json", dict(synthetic=True))
        np.savez_compressed(self.private / "DIRECT_GRIDS.npz", units=np.array(keys), grid=runner.core.GRID,
                            HOLD=np.ones((32, 366)), OLS=np.full((32, 366), .995))
        for task in tasks:
            directory = self.private / task["unit"]
            directory.mkdir()
            values = {"H": .99, "IT": .98, "ITV": .97}
            np.savez_compressed(directory / "FINAL_GRIDS.npz", units=np.array(task["heldout"]),
                grid=runner.core.GRID, predictions=np.full((len(task["heldout"]), 366), values[task["arm"]]))
            runner.write_json(self.public / "units" / (task["unit"] + ".json"), dict(synthetic=True))
        reads = []
        public = self.public
        target_q = .98 if zero_control else .97

        class Store:
            def targets(self, key, *, allowed):
                if key not in allowed or not (public / "PREDICTION_BARRIER.json").exists():
                    raise AssertionError("UNSCOPED_OR_PREBARRIER_TARGET_READ")
                reads.append(key)
                return dict(provided_records=[dict(relative_calendar_day=h,
                    capacity_over_nominal=target_q, query_support=True) for h in (10, 20, 100)])

        # Receipt integrity is covered by the complete-unit test above. Here it
        # is stubbed to isolate the scorer, which must never call an estimator.
        with patch.object(runner, "verify_completed", return_value={}), \
             patch.object(runner, "load_locked", return_value=(lock, Store())), \
             patch.object(runner.core, "fit", side_effect=AssertionError("SCORER_MUST_NOT_FIT")), \
             patch.object(runner.core, "predict_grid", side_effect=AssertionError("SCORER_MUST_NOT_FORWARD")):
            barrier = runner.prediction_barrier(lock, self.private, self.public)
            publication = self.directory / "PUBLICATION.json"
            runner.write_json(publication, dict(status="PUBLISHED", published_commit="a" * 40,
                prediction_barrier_sha256=runner.sha(self.public / "PREDICTION_BARRIER.json"),
                public_lock_sha256=barrier["public_lock_sha256"]))
            result = runner.score(publication_receipt=publication, private=self.private,
                public=self.public, prefix_private=self.directory, prefix_public=self.directory)
        self.assertEqual(set(reads), set(keys))
        self.assertEqual(result["scoring_fits"], 0)
        self.assertEqual(result["scoring_model_forward_calls"], 0)
        self.assertFalse(any(key in (self.public / "INFORMATION_RESULTS.json").read_text(encoding="utf-8") for key in keys))
        return result


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RunnerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"ACTUAL_SKLEARN_FITS={RunnerTests.sklearn_fit_calls}; SYNTHETIC_MOCK_FIT_CALLS={RunnerTests.mocked_fit_calls}")
    raise SystemExit(0 if result.wasSuccessful() else 1)
