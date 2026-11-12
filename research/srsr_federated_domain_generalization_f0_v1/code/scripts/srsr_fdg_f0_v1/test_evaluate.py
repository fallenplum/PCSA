"""Finite synthetic arrays and mocked 15-unit evaluation without real data."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
import numpy as np
import torch


TASK = Path(__file__).resolve().parents[1]
REFERENCE = (TASK.parent / "_srsr_representation_head_mechanism_v1" / "repository" /
             "research/srsr_representation_head_mechanism_v1/code")
sys.path.insert(0, str(REFERENCE))
PACKAGE = "fdg_evaluation_synthetic"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(TASK / "scripts")]
sys.modules[PACKAGE] = package
e = importlib.import_module(PACKAGE + ".evaluate")
train = importlib.import_module(PACKAGE + ".train")
from scripts.signal_only_4lodo_epo import metrics as original


OBSERVED = {}


def pack(fold, role="test", n=3):
    coordinates = np.arange(1, 5001)
    target = np.stack([.6 - coordinates / 10000 + .02 * index for index in range(n)]).astype(np.float32)
    mask = np.ones_like(target, dtype=bool)
    mask[:, :100] = False
    mask[0, 200:] = False
    if n > 1:
        mask[1, 320:350] = False
    prefix = "source-shared" if role == "val" else "synthetic-cell-" + fold
    domains = np.array([fold] * n if role == "test" else ["HUST"] * n)
    return dict(ids=np.array([prefix + "-" + str(index) for index in range(n)]), domains=domains,
                target_encoded=target, score_mask=mask, loss_mask=mask.copy(),
                anchor_label_encoded=np.full(n, .6, np.float32), anchor_capacity_state=np.ones(n, np.uint8),
                archive_sha256=hashlib.sha256((fold + role).encode()).hexdigest(), _role=role, _fold=fold)


def synthetic_predictions(model, data, device, state, arm, weights):
    del model, device
    if arm == "LOCAL":
        assert set(state["local_models"]) == set(weights)
    else:
        assert state["global"] is not None
    query = np.stack([.6 - e.c.QUERY / 10000 + .02 * index for index in range(len(data["ids"]))])
    offset = .01 * e.c.ARMS.index(arm)
    return query + offset, np.full(len(query), .6 + offset)


def original_score(query, data):
    return original.score(original.dense_from_queries(query), data["target_encoded"],
                          data["score_mask"], data["domains"], data["ids"])


class EvaluationTests(unittest.TestCase):
    def test_independent_six_windows_match_original_with_missing_support(self):
        data = pack("RWTH", n=4)
        data["domains"] = np.array(["A", "A", "A", "B"])
        data["target_encoded"][~data["score_mask"]] = np.nan
        query = np.stack([.7 - e.c.QUERY / 9000 + .03 * index for index in range(4)])
        independent = e.independent_score(query, data)
        expected = original_score(query, data)
        difference = max(e._crosscheck(independent[0], expected[0]), e._crosscheck(independent[1], expected[1]))
        self.assertLess(difference, 1e-11)
        self.assertEqual(independent[0]["full"]["cells"], 4)
        self.assertEqual(independent[0]["tail"]["cells"], 3)
        OBSERVED["independent_six_window_max_abs_difference"] = difference

    def test_native_fp32_and_per_cell_rmse_aggregation_are_preserved(self):
        data = pack("RWTH", n=4)
        data["target_encoded"][:] = .5
        data["score_mask"][:, 100:] = True
        data["domains"] = np.array(["A", "A", "A", "B"])
        query = np.array([[.6] * 128, [.7] * 128, [.8] * 128, [1.5] * 128])
        aggregates, rows = e.independent_score(query, data)
        full = [row for row in rows if row["window"] == "full"]
        correct = (np.mean([row["RMSE"] for row in full[:3]]) + full[3]["RMSE"]) / 2
        pooled = np.sqrt(np.mean([row["RMSE"] ** 2 for row in full]))
        self.assertEqual(aggregates["full"]["RMSE"], correct)
        self.assertGreater(abs(correct - pooled), .01)
        encoded = np.array([1 / 3, -.000123456789, 1e6], dtype=np.float64)
        expected_native = (np.float32(.8) + np.float32(.2) * encoded.astype(np.float32)).astype(np.float64)
        np.testing.assert_array_equal(e.native(encoded), expected_native)
        self.assertFalse(np.array_equal(e.native(encoded), .8 + .2 * encoded))

    def test_same_battery_near_tail_uses_intersection_and_retains_directions(self):
        results = []
        for fold in e.c.FOLDS:
            data = pack(fold)
            for arm in e.c.ARMS:
                query, _ = synthetic_predictions(None, data, "cpu", {"global": {}, "local_models": {}}, arm, {})
                scores, cells = e.independent_score(query, data)
                results.append(dict(receipt=dict(fold=fold, arm=arm), metrics=scores, cells=cells))
        private, public = e.paired_near_tail(results)
        self.assertEqual(len(public), 15)
        self.assertTrue(all(row["paired_cells"] == 2 for row in public))
        self.assertTrue(all(row["near_points"] == 200 for row in public))
        self.assertEqual(len(private), 30)
        self.assertTrue(all("battery_id" not in row for row in public))
        self.assertTrue(all(row["near_gain_MAE"] <= 0 for row in public))

    def test_communication_deployment_and_validation_costs_are_separate(self):
        base = dict(unit="synthetic", fold="RWTH", seed=2024, phase="formal", rounds=22, best_round=8,
                    gradient_equivalents=3960, optimizer_updates=3960, sample_presentations=126720,
                    label_presentations={}, training_seconds=1., max_cuda_allocated_bytes=100)
        avg = e.unit_cost(dict(base, arm="FEDAVG"), validation_cells=17)
        scaffold = e.unit_cost(dict(base, arm="SCAFFOLD"), validation_cells=17)
        local = e.unit_cost(dict(base, arm="LOCAL"), validation_cells=17)
        self.assertEqual(avg["total_parameter_and_control_communication_fp32_bytes"], 159231600)
        self.assertEqual(scaffold["total_parameter_and_control_communication_fp32_bytes"], 318463200)
        self.assertEqual(local["deployment_parameter_scalars"], 904725)
        self.assertEqual(local["deployment_parameter_fp32_bytes"], 3618900)
        self.assertEqual(local["total_parameter_and_control_communication_fp32_bytes"], 0)
        self.assertEqual(local["source_validation_microbatch_forward_calls"], 22 * 9 * 3)
        self.assertEqual(local["source_validation_actual_network_bytes"], 0)

    def test_target_loading_is_blocked_without_both_global_source_seals(self):
        with tempfile.TemporaryDirectory(dir=TASK) as temporary:
            with mock.patch.object(e.c, "PUBLIC", Path(temporary) / "public"), \
                 mock.patch.object(e.c, "verify_lock", return_value="synthetic-lock"), \
                 mock.patch.object(e.c, "load_role") as loader:
                with self.assertRaisesRegex(ValueError, "ALL_SOURCE_SELECTIONS_AND_ANALYSES_MUST_BE_SEALED"):
                    e.evaluate_all("cpu")
                loader.assert_not_called()

    def test_full_mocked_15_unit_pipeline_keeps_private_fields_and_source_first(self):
        with tempfile.TemporaryDirectory(dir=TASK) as temporary:
            root = Path(temporary)
            public, private, report = root / "public", root / "private", root / "report"
            patches = [mock.patch.object(e.c, "PUBLIC", public), mock.patch.object(e.c, "PRIVATE", private),
                       mock.patch.object(e.c, "REPORT", report),
                       mock.patch.object(e.c, "verify_lock", return_value="synthetic-lock")]
            with patches[0], patches[1], patches[2], patches[3]:
                roles = {(fold, role): pack(fold, role) for fold in e.c.FOLDS for role in ("val", "test")}
                weights = {"source" + str(index): 1 / 9 for index in range(9)}
                for fold in e.c.FOLDS:
                    for arm in e.c.ARMS:
                        unit = f"formal__{arm}__{fold}__seed2024__lr0.001__mu0"
                        data = roles[fold, "val"]
                        state = {"global": {}, "local_models": {name: {} for name in weights}}
                        query, anchor = synthetic_predictions(None, data, "cpu", state, arm, weights)
                        metrics, cells = original_score(query, data)
                        directory = private / "fits" / unit
                        checkpoint = dict(arm=arm, unit=unit, round=7, lock_sha256="synthetic-lock",
                            global_model=None if arm == "LOCAL" else {"weight": torch.zeros(1)},
                            local_models={name: {"weight": torch.zeros(1)} for name in weights} if arm == "LOCAL" else {},
                            client_weights=weights)
                        e.c.atomic_torch(directory / "selected.pt", checkpoint)
                        e.c.save_arrays(directory / "source_validation.npz", queries=query, anchors=anchor,
                            ids=data["ids"], domains=data["domains"], target_encoded=data["target_encoded"], score_mask=data["score_mask"])
                        e.c.write(directory / "source_scores.json", dict(metrics=metrics, cells=cells))
                        receipt = dict(status="COMPLETE", phase="formal", fold=fold, arm=arm, seed=2024,
                            unit=unit, rounds=22, local_steps=20, gradient_equivalents=3960,
                            optimizer_updates=440 if arm == "CENTRAL" else 3960,
                            target_labels_read=0, lock_sha256="synthetic-lock", best_round=7,
                            selected_sha256=e.c.sha(directory / "selected.pt"), client_weights=weights,
                            source_archive_sha256=e.c.sha(directory / "source_validation.npz"),
                            val_archive_sha256=data["archive_sha256"], selected_source_point_MAPE=metrics["full"]["point_MAPE"],
                            sample_presentations=126720, label_presentations={}, training_seconds=1.)
                        e.c.write(public / "fits" / (unit + ".json"), receipt)
                paths = sorted((public / "fits").glob("*.json"))
                e.c.write(public / "SOURCE_SELECTIONS_SEALED.json", dict(status="ALL15_FORMAL_SOURCE_SELECTIONS_SEALED",
                    target_used_for_selection=False, lock_sha256="synthetic-lock",
                    receipts={path.stem: e.c.sha(path) for path in paths}))
                e.c.write(public / "SOURCE_GRADIENT_DIAGNOSTICS.json", dict(status="SYNTHETIC_ONLY"))
                e.c.write(public / "SOURCE_ANALYSES_SEALED.json", dict(status="SOURCE_ANALYSES_COMPLETE_BEFORE_TARGET",
                    source_seal_sha256=e.c.sha(public / "SOURCE_SELECTIONS_SEALED.json"),
                    diagnostic_sha256=e.c.sha(public / "SOURCE_GRADIENT_DIAGNOSTICS.json")))
                accesses = []

                def loader(fold, role):
                    if role == "test":
                        self.assertTrue((public / "SOURCE_SCORE_REPLAY.json").exists())
                        source_replay = e.c.read(public / "SOURCE_SCORE_REPLAY.json")
                        self.assertEqual(len(source_replay["units"]), 15)
                        self.assertEqual(source_replay["target_data_reads"], 0)
                    accesses.append((fold, role))
                    return roles[fold, role]

                with mock.patch.object(e.c, "load_role", side_effect=loader), \
                     mock.patch.object(e.c, "build", return_value=(object(), {})), \
                     mock.patch.object(train, "predictions", side_effect=synthetic_predictions), \
                     mock.patch.object(train, "score_predictions", side_effect=original_score):
                    summary = e.evaluate_all("cpu")
                self.assertEqual(summary["target_units"], 15)
                self.assertEqual(summary["source_validation_unique_batteries"], 3)
                self.assertEqual(summary["source_validation_battery_contexts"], 9)
                self.assertEqual(summary["target_unique_batteries"], 9)
                self.assertEqual([role for _, role in accesses], ["val"] * 3 + ["test"] * 3)
                self.assertEqual(len(list((private / "evaluation").glob("*/source_predictions.npz"))), 15)
                self.assertEqual(len(list((private / "evaluation").glob("*/target_predictions.npz"))), 15)
                for path in (public / "evaluations").glob("*.json"):
                    self.assertNotIn("synthetic-cell", path.read_text(encoding="utf-8"))
                    self.assertNotIn("battery_id", path.read_text(encoding="utf-8"))
                self.assertNotIn("synthetic-cell", (public / "FINAL_RESULTS.json").read_text(encoding="utf-8"))
                self.assertTrue((report / "FINAL_REPORT_ZH.md").exists())
                self.assertIn("三域单种子", (report / "FINAL_REPORT_ZH.md").read_text(encoding="utf-8"))
                self.assertEqual(len(list((public / "evaluations").glob("*.json"))), 15)
                # A deleted global receipt invalidates readiness before test data.
                paths[0].unlink()
                with mock.patch.object(e.c, "load_role") as forbidden:
                    with self.assertRaisesRegex(ValueError, "ALL15_FORMAL_SOURCE_RECEIPTS_REQUIRED"):
                        e.evaluate_all("cpu")
                    forbidden.assert_not_called()
                OBSERVED["mocked_source_replays"] = 15
                OBSERVED["mocked_target_evaluations"] = 15
                OBSERVED["mocked_private_prediction_archives"] = 30

    def test_public_writer_and_scoring_reject_private_or_invalid_content(self):
        with tempfile.TemporaryDirectory(dir=TASK) as temporary:
            path = Path(temporary) / "forbidden.json"
            with self.assertRaisesRegex(ValueError, "PRIVATE_FIELDS_IN_PUBLIC_RESULT"):
                e._public_write(path, dict(battery_id="synthetic"))
            with self.assertRaisesRegex(ValueError, "PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_RESULT"):
                e._public_write(path, dict(path="/home/private/file"))
            self.assertFalse(path.exists())
        data = pack("RWTH")
        query = np.ones((3, 128))
        data["score_mask"][1, 101] = True
        data["target_encoded"][1, 101] = np.nan
        with self.assertRaisesRegex(ValueError, "FINITE_SUPPORTED_TARGET_REQUIRED"):
            e.independent_score(query, data)
        with self.assertRaisesRegex(ValueError, "FINITE_128_QUERY_ARRAY_REQUIRED"):
            e.interpolate_queries(np.ones((2, 127)))


if __name__ == "__main__":
    outcome = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EvaluationTests))
    report = dict(status="PASS" if outcome.wasSuccessful() else "FAIL", tests=outcome.testsRun,
        failures=len(outcome.failures), errors=len(outcome.errors), observations=OBSERVED,
        real_battery_inputs_read=0, real_labels_read=0, real_checkpoints_loaded=0,
        formal_optimizer_updates=0, server_calls=0,
        evaluation_code_sha256=hashlib.sha256((TASK / "scripts/evaluate.py").read_bytes()).hexdigest(),
        test_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    directory = TASK / "report"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "EVALUATE_SYNTHETIC_ACCEPTANCE.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    raise SystemExit(0 if outcome.wasSuccessful() else 1)
