"""Synthetic390-unit metadata fixture. No battery data or optimizer execution."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from final_identity import (
    ADAPTED_ARMS, MERGED_STAGE, SAMBA_STAGE, TIME_STAGE, V1_STAGE, entry,
    read_json, sha, validate_adapted_chain,
)
from prepare_final_manifest import build, REUSED_MODELS
from scoring import DOMAINS, DOMAIN_COUNTS, SEEDS, verify_manifest, write_json


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def unit(arm, fold, seed):
    return dict(name=arm.replace("-", "_") + "__outer_" + fold + "__seed_" + str(seed),
                arm=arm, fold=fold, seed=seed, action="new_train", reuse=False)


def write_binary(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("SYNTHETIC_NOT_AN_NPZ_" + value).encode())
    return sha(path)


def fixture(root):
    metadata, arrays, samba_arrays = root / "metadata", root / "adapted_arrays", root / "samba_arrays"
    result = metadata / "results"
    registrations = [dict(unit=unit(arm, domain, seed), execution_stage=TIME_STAGE if arm == "TimeMixerPP-VIQ" else V1_STAGE)
                     for arm in ADAPTED_ARMS for domain in DOMAINS for seed in SEEDS]
    lock_paths = {stage: metadata / "report" / stage / "EXPERIMENT_LOCK.json" for stage in (V1_STAGE, TIME_STAGE, MERGED_STAGE)}
    write_json(lock_paths[V1_STAGE], dict(status="SOURCE_ADAPTATION_LOCKED"))
    write_json(lock_paths[TIME_STAGE], dict(status="TIME_BATCHED_V2_LOCKED"))
    write_json(lock_paths[MERGED_STAGE], dict(status="MERGED_90_V1_30_TIME_V2_LOCKED", registrations=registrations,
        v1_lock_sha256=sha(lock_paths[V1_STAGE]), time_v2_lock_sha256=sha(lock_paths[TIME_STAGE])))
    source_rows, targets = {}, []
    for registration in registrations:
        identity, stage = registration["unit"], registration["execution_stage"]
        name = identity["name"]
        fit_path, replay_path = result / stage / "fits" / (name + ".json"), result / stage / "source_replay_receipts" / (name + ".json")
        selected_sha, state_sha, source_sha = digest(name + "selected"), digest(name + "state"), digest(name + "source")
        fit = dict(status="COMPLETE", unit=identity, new_fit=True, source_only=True, target_scored=False,
            update0_eligible=False, selected_update=100, global_denominator_preserved=True,
            lock_sha256=sha(lock_paths[stage]), selected_checkpoint_sha256=selected_sha,
            initial_state_sha256=digest(name + "initial"), validations_completed=25,
            build=dict(training_period_routing="official_batch_mean_per_microbatch8"))
        write_json(fit_path, fit)
        replay = dict(status="COMPLETE_SOURCE_ONLY", unit=identity, target_scored=False, target_used_for_selection=False,
            new_optimizer_updates=0, independent_checks=10, fit_receipt_sha256=sha(fit_path), lock_sha256=sha(lock_paths[stage]),
            validation_candidates_replayed=25, maximum_restored_all_prediction_encoded_difference=0.0,
            selected_checkpoint_sha256=selected_sha, selected_model_state_sha256=state_sha,
            evaluator_sha256=digest("V1evaluator"), outputs=dict(source=dict(archive_sha256=source_sha)))
        if stage == TIME_STAGE:
            replay["execution_adapter_sha256"] = digest("Time_adapter")
        write_json(replay_path, replay)
        source_rows[name] = dict(execution_stage=stage, lock_sha256=sha(lock_paths[stage]),
            fit_receipt_sha256=sha(fit_path), source_replay_receipt_sha256=sha(replay_path),
            selected_checkpoint_sha256=selected_sha, selected_model_state_sha256=state_sha,
            source_archive_sha256=source_sha, source_evaluator_sha256=replay["evaluator_sha256"],
            source_execution_adapter_sha256=replay.get("execution_adapter_sha256"))
        targets.append((identity, stage, fit, replay))
    merged_seal_path = result / MERGED_STAGE / "ALL_SOURCE_SELECTIONS_SEALED.json"
    seal = dict(status="ALL_90_V1_30_TIME_V2_SOURCE_SELECTED", units=source_rows,
        merged_matrix_lock_sha256=sha(lock_paths[MERGED_STAGE]), merged_evaluator_sha256=digest("merged_evaluator"),
        v1_lock_sha256=sha(lock_paths[V1_STAGE]), time_v2_lock_sha256=sha(lock_paths[TIME_STAGE]),
        source_units=120, source_v1_units=90, source_time_v2_units=30, target_scored=False, new_optimizer_updates=0)
    write_json(merged_seal_path, seal)
    for identity, stage, fit, replay in targets:
        name = identity["name"]
        archive_sha = write_binary(arrays / name / "target.npz", name)
        receipt = dict(status="COMPLETE", unit=identity, target_scored=True, target_used_for_selection=False,
            new_optimizer_updates=0, execution_stage=stage, source_selection_seal_sha256=sha(merged_seal_path),
            merged_source_matrix_lock_sha256=sha(lock_paths[MERGED_STAGE]), merged_evaluation_adapter_sha256=seal["merged_evaluator_sha256"],
            lock_sha256=fit["lock_sha256"], fit_receipt_sha256=source_rows[name]["fit_receipt_sha256"],
            selected_checkpoint_sha256=fit["selected_checkpoint_sha256"], selected_model_state_sha256=replay["selected_model_state_sha256"],
            initial_state_sha256=fit["initial_state_sha256"], evaluator_sha256=replay["evaluator_sha256"],
            outputs=dict(source=replay["outputs"]["source"], target=dict(archive_sha256=archive_sha)))
        if stage == TIME_STAGE:
            receipt["execution_adapter_sha256"] = replay["execution_adapter_sha256"]
        write_json(result / stage / "evaluation_receipts" / (name + ".json"), receipt)

    samba_public = result / SAMBA_STAGE
    samba_units = [unit("SambaMixer-VIQ", domain, seed) for domain in DOMAINS for seed in SEEDS]
    rule_sha = digest("Samba_FP64_rule")
    samba_lock_path = samba_public / "EXECUTION_LOCK.json"
    samba_lock = dict(status="FP64_SOURCE_EXECUTION_LOCKED", units=samba_units, rule_sha256=rule_sha,
        worker_code_sha256={"runtime.py": digest("runtime")}, selected_models={item["name"]: {
        "selected_checkpoint_sha256": digest(item["name"] + "selected"), "fit_receipt_sha256": digest(item["name"] + "fit")}
        for item in samba_units})
    write_json(samba_lock_path, samba_lock)
    samba_source_rows = {}
    matrix = dict(status="COMPLETE", eligible_for_main_table=True, source_units_complete=30, target_units_complete=30,
        new_optimizer_updates=0, rule_sha256=rule_sha, failures=[], units=dict(source={}, target={}))
    for item in samba_units:
        name = item["name"]
        receipt = dict(status="SOURCE_COMPLETE", unit=item, target_scored=False, new_optimizer_updates=0,
            all_registered_outputs_finite=True, execution_lock_sha256=sha(samba_lock_path), rule_sha256=rule_sha,
            selected_checkpoint_sha256=samba_lock["selected_models"][name]["selected_checkpoint_sha256"], archive_sha256=digest(name + "source"))
        path = samba_public / "source_receipts" / (name + ".json")
        write_json(path, receipt)
        row = dict(receipt_sha256=sha(path), archive_sha256=receipt["archive_sha256"], selected_checkpoint_sha256=receipt["selected_checkpoint_sha256"])
        samba_source_rows[name] = row
        matrix["units"]["source"][name] = row
    samba_seal_path = samba_public / "ALL_SOURCE_SELECTIONS_SEALED.json"
    write_json(samba_seal_path, dict(status="ALL_30_SOURCE_FP64_EVALUATIONS_SEALED", target_scored=False,
        execution_lock_sha256=sha(samba_lock_path), units=samba_source_rows))
    adapter_path = samba_public / "MERGED_TARGET_GATE_ADAPTER.json"
    adapter = dict(status="MERGED_SOURCE_GATE_ADAPTER_LOCKED", original_FP64_execution_lock_sha256=sha(samba_lock_path),
        original_samba30_source_seal_sha256=sha(samba_seal_path), merged_matrix_lock_sha256=sha(lock_paths[MERGED_STAGE]),
        adapter_sha256=digest("merged_launcher"))
    write_json(adapter_path, adapter)
    for item in samba_units:
        name = item["name"]
        archive_sha = write_binary(samba_arrays / name / "target.npz", name)
        receipt = dict(status="TARGET_COMPLETE", phase="target", unit=item, target_scored=True,
            target_used_for_selection=False, all_registered_outputs_finite=True, independent_checks=10,
            new_optimizer_updates=0, new_training_jobs=0, original_checkpoints_reselected=False,
            model_state_unchanged=True, selected_file_unchanged=True, rng_unchanged=True, encoded_conversion_count=1,
            compute_dtype="FP64", native_public_output_dtype="FP32", execution_lock_sha256=sha(samba_lock_path),
            rule_sha256=rule_sha, worker_code_sha256=samba_lock["worker_code_sha256"],
            merged_target_gate_adapter_sha256=sha(adapter_path), merged_target_launcher_sha256=adapter["adapter_sha256"],
            target_release_seals=dict(samba30_source_seal_sha256=sha(samba_seal_path), adapted120_source_seal_sha256=sha(merged_seal_path)),
            selected_checkpoint_sha256=samba_lock["selected_models"][name]["selected_checkpoint_sha256"],
            original_fit_receipt_sha256=samba_lock["selected_models"][name]["fit_receipt_sha256"], archive_sha256=archive_sha)
        path = samba_public / "target_receipts" / (name + ".json")
        write_json(path, receipt)
        matrix["units"]["target"][name] = dict(receipt_sha256=sha(path), archive_sha256=archive_sha)
    write_json(samba_public / "MATRIX_METADATA.json", matrix)

    cohort_path, support_path = root / "cohort.json", root / "source_support.json"
    write_json(cohort_path, dict(cells={domain + "_" + str(i): dict(domain=domain)
        for domain in DOMAINS for i in range(DOMAIN_COUNTS[domain])}))
    write_json(support_path, dict(source_only=True, folds=[dict(fold=domain, roles=dict(train=dict(max_supported_query=4884))) for domain in DOMAINS]))
    old_models, old_digest_map = [], {}
    certificate_path = root / "historical_certificate.json"
    for arm in (*REUSED_MODELS, *ADAPTED_ARMS):
        algorithm = digest(arm + "old_identity")
        rows = []
        for domain in DOMAINS:
            for seed in SEEDS:
                item = unit(arm, domain, seed)
                path = root / "historical" / item["name"] / "target.npz"
                archive_sha = write_binary(path, item["name"] + "OLD")
                receipt_path = path.with_suffix(".json")
                receipt = dict(status="COMPLETE", unit=item, target_used_for_selection=False, outputs=dict(target=dict(archive_sha256=archive_sha)))
                write_json(receipt_path, receipt)
                old_digest_map[item["name"]] = sha(receipt_path)
                rows.append(dict(fold=domain, seed=seed, receipt=entry(receipt_path), archive=entry(path),
                    source_selection_certificate=dict(path=str(certificate_path), sha256=None), algorithm_identity=algorithm))
        old_models.append(dict(name=arm, role="main" if arm == "SR-111" else "baseline", status="CERTIFIED_COMPLETE", algorithm_identity=algorithm, units=rows))
    write_json(certificate_path, dict(all_included_arrays_verified=True, target_used_for_selection=False, evaluation_receipt_sha256=old_digest_map))
    for model in old_models:
        for row in model["units"]:
            row["source_selection_certificate"] = entry(certificate_path)
    existing = root / "existing.json"
    write_json(existing, dict(schema_version=1, domains=list(DOMAINS), seeds=list(SEEDS), models=old_models,
        cohort_manifest=entry(cohort_path), source_query_support=entry(support_path)))
    return dict(existing=existing, metadata=metadata, arrays=arrays, samba_public=samba_public,
                samba_arrays=samba_arrays, certificate=root / "samba_final_certificate.json", merged_seal=merged_seal_path)


class FinalManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        cls.root = Path(cls.temporary.name)
        cls.paths = fixture(cls.root)
        p = cls.paths
        with patch("numpy.load", side_effect=AssertionError("TARGET_ARRAY_DECODE_FORBIDDEN")):
            cls.final, cls.historical = build(p["existing"], p["metadata"], p["arrays"], p["samba_public"], p["samba_arrays"], p["certificate"])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test390_full_metadata_verification_without_array_decode(self):
        path = self.root / "final.json"
        write_json(path, self.final)
        with patch("numpy.load", side_effect=AssertionError("TARGET_ARRAY_DECODE_FORBIDDEN")):
            _, models, excluded, ids, _ = verify_manifest(path)
        self.assertEqual((len(models), sum(len(model["units"]) for model in models)), (13, 390))
        self.assertEqual(excluded, [])
        self.assertEqual(sum(map(len, ids.values())), 576)

    def test_old_native_budget120_replaced_and_retained_separately(self):
        self.assertEqual(len(self.historical["models"]), 5)
        historical = {model["name"]: model for model in self.historical["models"]}
        self.assertEqual({model["name"] for model in self.final["models"]}, set(REUSED_MODELS) | set(ADAPTED_ARMS) | {"SambaMixer-VIQ"})
        for model in self.final["models"]:
            if model["name"] in ADAPTED_ARMS:
                self.assertNotEqual(model["units"][0]["archive"]["sha256"], historical[model["name"]]["units"][0]["archive"]["sha256"])
                self.assertTrue(all("source_adaptation_chain" in row for row in model["units"]))

    def test_source_gate_blocks_before_target_receipt_access(self):
        path = self.paths["merged_seal"]
        original = path.read_bytes()
        seal = read_json(path)
        seal["source_units"] = 119
        write_json(path, seal)
        try:
            with self.assertRaisesRegex(RuntimeError, "ALL90_V1_30_TIME_SOURCE_GATE"):
                p = self.paths
                build(p["existing"], p["metadata"], self.root / "ABSENT_TARGET", p["samba_public"], p["samba_arrays"], p["certificate"])
        finally:
            path.write_bytes(original)

    def test_selected_state_mismatch_rejected(self):
        model = next(model for model in self.final["models"] if model["name"] == "CPMLP-VIQ")
        row = model["units"][0]
        receipt = read_json(row["receipt"]["path"])
        receipt["selected_model_state_sha256"] = digest("WRONG_STATE")
        with self.assertRaisesRegex(RuntimeError, "SELECTED_IDENTITY_CHANGED"):
            validate_adapted_chain(row["source_adaptation_chain"], receipt, row, self.root)

    def test_Time_adapter_mismatch_rejected(self):
        model = next(model for model in self.final["models"] if model["name"] == "TimeMixerPP-VIQ")
        row = model["units"][0]
        receipt = read_json(row["receipt"]["path"])
        receipt["execution_adapter_sha256"] = digest("WRONG_ADAPTER")
        with self.assertRaisesRegex(RuntimeError, "TIME_V2_ADAPTER_CHANGED"):
            validate_adapted_chain(row["source_adaptation_chain"], receipt, row, self.root)

    def test_Samba29_cannot_enter_final_pool(self):
        path = self.paths["samba_public"] / "MATRIX_METADATA.json"
        original = path.read_bytes()
        matrix = read_json(path)
        matrix["target_units_complete"] = 29
        write_json(path, matrix)
        try:
            with self.assertRaisesRegex(RuntimeError, "SAMBA_FULL30_MATRIX"):
                p = self.paths
                build(p["existing"], p["metadata"], p["arrays"], p["samba_public"], p["samba_arrays"], p["certificate"])
        finally:
            path.write_bytes(original)

    def test_Samba_authorization_is_not_completed_acceptance(self):
        final = deepcopy(self.final)
        model = next(model for model in final["models"] if model["name"] == "SambaMixer-VIQ")
        path = self.root / "authorization_only.json"
        certificate = read_json(self.paths["certificate"])
        certificate["status"] = "APPROVED"
        write_json(path, certificate)
        model["numerical_compat_certificate"] = entry(path)
        manifest = self.root / "authorization_manifest.json"
        write_json(manifest, final)
        with self.assertRaisesRegex(RuntimeError, "AUTHORIZATION_ALONE_IS_NOT_ACCEPTANCE"):
            verify_manifest(manifest)

    def test_Samba_explicit_failure_excludes_entire_arm_keeps360(self):
        path = self.paths["samba_public"] / "MATRIX_METADATA.json"
        original = path.read_bytes()
        matrix = read_json(path)
        matrix.update(status="FAILED", eligible_for_main_table=False,
                      failures=[dict(numerical_nonfinite=True, new_optimizer_updates=0)])
        write_json(path, matrix)
        try:
            p = self.paths
            final, _ = build(p["existing"], p["metadata"], p["arrays"], p["samba_public"], p["samba_arrays"], p["certificate"])
            manifest = self.root / "explicit_failed_Samba.json"
            write_json(manifest, final)
            with patch("numpy.load", side_effect=AssertionError("TARGET_ARRAY_DECODE_FORBIDDEN")):
                _, models, excluded, _, _ = verify_manifest(manifest)
            self.assertEqual(sum(len(model["units"]) for model in models), 360)
            self.assertEqual([row["model"] for row in excluded], ["SambaMixer-VIQ"])
            self.assertFalse(final["final_assembly"]["registered_target_matrix_complete"])
        finally:
            path.write_bytes(original)

    def test_cross_model_receipt_relabeling_rejected(self):
        final = deepcopy(self.final)
        model = next(model for model in final["models"] if model["name"] == "iTransformer-VIQ")
        model["name"] = "InventedModel"
        manifest = self.root / "wrong_model.json"
        write_json(manifest, final)
        with self.assertRaisesRegex(RuntimeError, "COORDINATES_CHANGED"):
            verify_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
