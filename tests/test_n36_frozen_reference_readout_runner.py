"""Artificial feature/receipt tests. No optimizer is created or stepped."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
TEST_TEMP = ROOT / ".cache/n36_frozen_reference_readout/synthetic_tests"
TEST_TEMP.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_n36_frozen_reference_readout as run
import finalize_n36_frozen_reference_readout as final
from src.models.n36_frozen_reference_readout.model import build_head


def features(n=4):
    rng = np.random.default_rng(91)
    mask = np.ones((n, 5000), dtype=bool); mask[:, :100] = False
    return {"pooled": rng.normal(size=(n, 128)).astype(np.float32),
            "base_queries": rng.normal(0, .1, size=(n, 128)).astype(np.float32),
            "condition": rng.normal(size=(n, 53)).astype(np.float32),
            "target": np.zeros((n, 5000), dtype=np.float32), "mask": mask,
            "battery_id": np.asarray([f"synthetic{i}" for i in range(n)]),
            "dataset": np.asarray(["fake"] * n), "source_index": np.arange(n),
            "anchor_soh": np.zeros(n, dtype=np.float32), "cycle_mask": np.ones((n, 100), dtype=bool),
            "query_positions": np.linspace(100, 4999, 128).astype(np.float32),
            "role": np.asarray(["train"] * (n // 2) + ["val"] * (n - n // 2))}


class FrozenReadoutRunnerTests(unittest.TestCase):
    def test_source_feature_schema_and_channel_order(self):
        values = features()
        values["condition"][0] = np.arange(53)
        run.validate_features(values, source=True)
        row = run.FrozenFeatureDataset(values, "train")[0]
        np.testing.assert_array_equal(row["reference"][0], [0, 15, 30])
        np.testing.assert_array_equal(row["reference"][-1], [14, 29, 44])
        np.testing.assert_array_equal(row["soh"], np.arange(45, 53))
        self.assertNotIn("cycle_mask", row)
        self.assertNotIn("role", row)

    def test_feature_contract_rejects_history_mask_duplicate_and_bad_grid(self):
        for mutation in (lambda v: v["mask"].__setitem__((0, 99), True),
                         lambda v: v["source_index"].__setitem__(1, 0),
                         lambda v: v["query_positions"].__setitem__(1, 99)):
            values = features(); mutation(values)
            with self.assertRaises(RuntimeError):
                run.validate_features(values, source=True)

    def test_inner_and_source_roles_remain_disjoint(self):
        values = features(); values["role"][:] = "train"
        with self.assertRaisesRegex(RuntimeError, "ROLE"):
            run.validate_features(values, source=True)
        with self.assertRaisesRegex(RuntimeError, "SOURCE_ROWS"):
            run.validate_features(values, source=False)
        del values["role"]
        run.validate_features(values, source=False)

    def test_masked_loss_finite_nan_missing_and_exact_denominator(self):
        np.testing.assert_array_equal(np.rint(np.linspace(100, 4999, 128)).astype(np.int64), run.original.n6.QUERY_INDICES)
        target = torch.full((2, 5000), float("nan"))
        mask = torch.zeros((2, 5000), dtype=torch.bool)
        mask[0, 100] = True; mask[1, 4999] = True
        target[0, 100] = 2.; target[1, 4999] = 4.
        prediction = torch.zeros((2, 128), requires_grad=True)
        loss = run.masked_query_loss(prediction, target, mask)
        self.assertEqual(float(loss), 10.)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(int((prediction.grad != 0).sum()), 2)
        with self.assertRaisesRegex(RuntimeError, "ALL_MISSING"):
            run.masked_query_loss(prediction, target, torch.zeros_like(mask))

    def test_all_128_query_targets_and_loss_equal_original_helper(self):
        indices = torch.as_tensor(run.original.n6.QUERY_INDICES, dtype=torch.long)
        target = torch.arange(3 * 5000, dtype=torch.float32).reshape(3, 5000) / 5000.
        mask = (torch.arange(3 * 5000).reshape(3, 5000) % 3 != 0)
        mask[:, :100] = False
        old_target, old_mask = run.original.n1a.query_targets(target, mask, indices)
        self.assertEqual(tuple(old_target.shape), (3, 128))
        torch.testing.assert_close(old_target, target[:, indices], rtol=0, atol=0)
        torch.testing.assert_close(old_mask, mask[:, indices], rtol=0, atol=0)
        prediction = torch.arange(3 * 128, dtype=torch.float32).reshape(3, 128) / 1024.
        old_loss = (((prediction - old_target).square()) * old_mask.float()).sum() / old_mask.float().sum().clamp_min(1)
        torch.testing.assert_close(run.masked_query_loss(prediction, target, mask), old_loss, rtol=0, atol=0)

    def test_zero_initialized_head_keeps_complete_baseline_prediction(self):
        values = features()
        loader = run.make_loader(run.FrozenFeatureDataset(values, "val"), torch.device("cpu"))
        _, baseline_metrics, baseline = run.evaluate(None, loader, torch.device("cpu"), values["query_positions"])
        for arm in run.ARMS:
            head = build_head(arm, 42, values["query_positions"])
            _, metrics, prediction = run.evaluate(head, loader, torch.device("cpu"), values["query_positions"])
            np.testing.assert_array_equal(prediction, baseline)
            self.assertEqual(metrics, baseline_metrics)

    def test_head_only_checkpoint_and_replay_without_optimizer(self):
        values = features()
        head = build_head("R3", 42, values["query_positions"])
        with torch.no_grad():
            head.readout[-1].weight.fill_(.01)
        loader = run.make_loader(run.FrozenFeatureDataset(values, "val"), torch.device("cpu"))
        _, metrics, prediction = run.evaluate(head, loader, torch.device("cpu"), values["query_positions"])
        state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            selected = Path(temporary) / "selected.pt"
            run.save_checkpoint(selected, {"head": state, "head_state_sha256": run.original.thash(state), "lock_sha256": "fake"})
            unit = {"arm": "R3", "seed": 42}
            result = run.replay(unit, selected, "fake", loader, torch.device("cpu"), values["query_positions"], prediction, metrics, Path(temporary) / "replay.json")
            self.assertTrue(result["passed"])
            self.assertEqual(result["prediction_max_absolute_difference_encoded"], 0.)
            with self.assertRaisesRegex(RuntimeError, "IDENTITY"):
                run.load_checkpoint(selected, "different")

    def test_inner_access_refused_before_published_source_barrier(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary, patch.object(run, "PUBLIC", Path(temporary)), patch.object(run, "source_barrier"):
            with self.assertRaisesRegex(RuntimeError, "MUST_BE_PUSHED"):
                run.checked_features({}, "fake", {}, "inner")

    def test_readout_seed_independent_baseline_receipt_reuse_is_hash_checked(self):
        values = features()
        loader = run.make_loader(run.FrozenFeatureDataset(values, "val"), torch.device("cpu"))
        unit = {"arm": "R1", "task": run.TASKS[0], "seed": 42}
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            with patch.object(run, "PUBLIC", Path(temporary) / "public"), patch.object(run, "PRIVATE", Path(temporary) / "private"):
                feature = {"sha256": "feature", "base_checkpoint_sha256": "A"}
                first = run.ensure_baseline(unit, "lock", "source_validation", loader, torch.device("cpu"), values["query_positions"], feature)
                second = run.ensure_baseline({**unit, "arm": "R3"}, "lock", "source_validation", loader, torch.device("cpu"), values["query_positions"], feature)
                self.assertEqual(first, second)
                self.assertEqual(first["new_formal_training_units"], 0)
                baseline = {**unit, "arm": "A"}
                (run.private_run(baseline) / "source_validation/metrics.json").write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "PREDICTION_CHANGED"):
                    run.ensure_baseline(unit, "lock", "source_validation", loader, torch.device("cpu"), values["query_positions"], feature)


class FrozenReadoutFinalizerTests(unittest.TestCase):
    def test_level_shape_and_window_cross_term(self):
        values = features(2)
        prediction = np.zeros((2, 5000), dtype=np.float64)
        prediction[:, 100:150] = 2.
        prediction[:, 150:] = 1.
        rows = final.enrich_rows(prediction, values["target"], values["mask"], values["battery_id"], values["dataset"])
        for row in rows:
            self.assertAlmostEqual(row["mse"], row["level_mse"] + row["shape_mse"], places=14)
            self.assertAlmostEqual(row["window_100_150_mse"], row["level_mse"] + row["window_100_150_shape_mse"] + row["window_100_150_cross_mse"], places=14)
            self.assertAlmostEqual(row["window_100_150_mae"], .4)
            self.assertGreater(abs(row["window_100_150_cross_mse"]), .01)

    def test_missing_tau_support_not_zero_error(self):
        values = features(2); values["mask"][:, 499] = False
        rows = final.enrich_rows(np.zeros_like(values["target"]), values["target"], values["mask"], values["battery_id"], values["dataset"])
        summary = final.summarize(rows)
        self.assertEqual(summary["tau400_valid_battery_count"], 0)
        self.assertTrue(math_isnan(summary["tau400_mape_percent"]))

    def test_two_seed_square_before_average_and_paired_cell_support(self):
        values = features(2)
        inner = {}
        for arm in final.ARMS:
            for seed, sign in ((42, 1), (3407, -1)):
                prediction = np.full_like(values["target"], sign * (.5 if arm == "R3" else 1.))
                inner[(arm, seed)] = final.enrich_rows(prediction, values["target"], values["mask"], values["battery_id"], values["dataset"])
        rows, _ = final.paired_battery_summaries(inner)
        selected = next(r for r in rows if r["candidate"] == "R3" and r["control"] == "R1" and r["metric"] == "level_mse" and r["seed_pairing"] == "mean_two_seeds_same_battery" and r["domain"] == "ALL_FOUR_INNER_DOMAINS")
        self.assertEqual(selected["paired_battery_count"], 2)
        self.assertEqual(selected["improved_batteries"], 2)
        self.assertAlmostEqual(selected["mean_gain"], .03)

    def test_execution_accounting_preserves_amp_skips(self):
        unit = {"unit_id": "fake"}
        receipt = {"optimizer_step_attempts_total": 4, "effective_optimizer_step_attempts": 4,
                   "successful_optimizer_updates_total": 3, "optimizer_updates": 3, "amp_skipped_steps_total": 1,
                   "amp_skipped_steps_effective": 1, "discarded_or_replayed_step_attempts": 0, "attempt_count": 1,
                   "backbone_optimizer_updates": 0, "backbone_forward_during_training": 0}
        ledger = {"lock_sha256": "lock", "attempts": [{"status": "COMPLETE", "optimizer_step_attempts": 4,
                  "successful_optimizer_updates": 3, "amp_skipped_steps": 1}]}
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            path = Path(temporary); (path / "attempt_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
            with patch.object(run, "private_run", return_value=path):
                result = final.execution_accounting(run, {"units": [unit], "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0}, "lock", [receipt])
                self.assertEqual(result["actual_amp_skipped_steps"], 1)
                self.assertEqual(result["A_new_training_units"], 0)
                receipt["backbone_optimizer_updates"] = 1
                with self.assertRaisesRegex(RuntimeError, "ACCOUNTING"):
                    final.execution_accounting(run, {"units": [unit]}, "lock", [receipt])


def math_isnan(value):
    return float(value) != float(value)


if __name__ == "__main__":
    unittest.main()
