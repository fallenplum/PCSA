"""Synthetic finalization barriers, weighting and saved-array replay only."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.causal_delta_bridge import common as c, execution, finalize as f, metrics, ridge_runs


@contextmanager
def workspace():
    real_root = c.ROOT.resolve()
    parent = real_root / ".cache" / "fz"
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.resolve().is_relative_to(real_root):
        raise RuntimeError("SYNTHETIC_PARENT_ESCAPE")
    with tempfile.TemporaryDirectory(dir=parent) as name:
        root = Path(name).resolve()
        if not root.is_relative_to(parent.resolve()):
            raise RuntimeError("SYNTHETIC_DIRECTORY_ESCAPE")
        with patch.multiple(c, ROOT=root, PRIVATE=root / "p", PUBLIC=root / "r", REPORT=root / "report",
                            LOCK=root / "lock.json"):
            yield root


def pack(task, value=.1):
    n = 2
    target = np.zeros((n, 5000), dtype=np.float32)
    mask = np.zeros_like(target, dtype=bool)
    mask[:, 100:900] = True
    q = np.full((n, 128), value, dtype=np.float64)
    result = dict(ids=np.array(["synthetic_0", "synthetic_1"]),
                  domains=np.array([task.split("__inner_")[1]] * n),
                  anchor=np.zeros(n, dtype=np.float32), target_encoded=target, target_mask=mask,
                  provenance=np.full_like(target, 10, dtype=np.uint16),
                  origin_offset_group=np.array([0, 1], dtype=np.int8))
    return result, q


def archive_of(values, queries):
    return dict(queries=queries, prediction=metrics.dense_from_queries(queries),
                **{k: values[k] for k in ("ids", "domains", "anchor", "target_encoded", "target_mask", "provenance")},
                query_cycles=c.query_cycles(), query_indices=c.query_indices())


class BridgeFinalizationTests(unittest.TestCase):
    def test_failed_source_barrier_precedes_any_inner_accessor(self):
        with patch.object(execution, "checked_lock", return_value=({}, "a" * 64)), \
             patch.object(f.data, "_verify_source_barrier", side_effect=RuntimeError("missing complete barrier")), \
             patch.object(f.data, "load_pack") as prefix, patch.object(f.data, "load_inner_target") as target:
            with self.assertRaisesRegex(RuntimeError, "barrier"):
                f.finalize_stage("p1a")
            prefix.assert_not_called()
            target.assert_not_called()

    def test_independent_main_weights_domains_and_batteries_not_points(self):
        target = np.zeros((4, 5000), dtype=np.float32)
        pred = np.zeros((4, 5000), dtype=np.float64)
        mask = np.zeros_like(target, dtype=bool)
        mask[:, 100] = True
        pred[:3, 100] = 1.
        pred[3, 100] = 3.
        result = f.independent_full_metrics(dict(prediction=pred, target_encoded=target, target_mask=mask,
            ids=np.array(["s0", "s1", "s2", "s3"]), domains=np.array(["one"] * 3 + ["two"])))
        self.assertAlmostEqual(result["mae"], .4)
        self.assertAlmostEqual(result["rmse"], .4)
        self.assertAlmostEqual(result["mape"], 50.)
        self.assertNotAlmostEqual(result["mae"], .3)

    def test_saved_prediction_replay_rejects_changed_interpolation_or_mask(self):
        with workspace():
            values, q = pack(c.TASKS[0])
            path = c.PRIVATE / "s.npz"
            c.save_npz(path, **archive_of(values, q))
            summary, _, audit = f._archive(path, values, np.ones(128, dtype=np.int64))
            self.assertAlmostEqual(summary["full"]["mae"], .02)
            self.assertLess(audit["independent_native_main_metric_max_absolute_difference"], 1e-12)
            damaged = archive_of(values, q)
            damaged["prediction"][0, 200] += .01
            c.save_npz(path, **damaged)
            with self.assertRaisesRegex(RuntimeError, "INTERPOLATION"):
                f._archive(path, values, np.ones(128, dtype=np.int64))
            c.save_npz(path, **archive_of(values, q))
            wrong = dict(values, target_mask=values["target_mask"].copy())
            wrong["target_mask"][0, 200] = False
            with self.assertRaisesRegex(RuntimeError, "COHORT"):
                f._archive(path, wrong, np.ones(128, dtype=np.int64))

    def test_p1b_missing_old_inner_never_reconstructs_old_model(self):
        with workspace():
            c.write(c.LOCK, {"synthetic": True})
            unit = dict(unit_id="synthetic_old_unit", task=c.TASKS[0], arm="D", seed=42)
            with self.assertRaisesRegex(RuntimeError, "NO_OLD_SEED_REFORWARD"):
                f._neural_inner(unit, {}, {}, Path("unused"), {}, None, stage="p1b", resume=True)

    def test_pairing_averages_seed_risk_before_counting_batteries(self):
        records = []
        for model in ("NEURAL_N", "NEURAL_A", "NEURAL_D", "RIDGE_S", "RIDGE_A", "RIDGE_D"):
            seed_values = ((1., 1.), (3., 1.)) if model in ("NEURAL_N", "NEURAL_A") else \
                          ((1.5, .5), (2.5, .5)) if model == "NEURAL_D" else ((1., 1.),)
            for seed, values in enumerate(seed_values):
                rows = [dict(battery_id=f"s{i}", domain="domain", window="full", points=1,
                             mape=v, mae=v, rmse=v) for i, v in enumerate(values)]
                records.append(dict(model=model, task="task", seed=seed, rows=rows))
        paired = f._paired_table(records, "S")
        value = next(r for r in paired if r["candidate"] == "NEURAL_D" and r["reference"] == "NEURAL_N")
        self.assertEqual(value["paired_batteries"], 2)
        self.assertEqual(value["mae_improved_batteries"], 1)
        self.assertEqual(value["mae_improvement_fraction"], .5)

    def test_source_accounting_rejects_changed_bytes_or_unmatched_epoch_order(self):
        with workspace():
            items, receipts = [], []
            for index, arm in enumerate(("N", "D")):
                uid = "synthetic_" + arm
                directory = c.PRIVATE / "runs" / uid
                c.write(directory / "attempt_ledger.json", {"attempts": [{"status": "COMPLETE"}]})
                c.write(directory / "orders.json", [{"epoch": 1, "sample_order_sha256": str(index)}])
                c.write(directory / "history.json", [{"epoch": 1}])
                receipts.append(dict(unit_id=uid, completed_epochs=1, initial_state_sha256="initial",
                    shared_initial_sha256="common", private_artifact_sha256={n: c.sha(directory / n)
                        for n in ("attempt_ledger.json", "orders.json", "history.json")}))
                items.append(dict(unit_id=uid, task=c.TASKS[0], seed=42, arm=arm,
                                  receipt_path=(directory / "receipt.json").relative_to(c.PRIVATE).as_posix()))
            with self.assertRaisesRegex(RuntimeError, "SHUFFLE_DIFFERS"):
                f._execution_counts({"units": items}, receipts)
            directory = c.PRIVATE / "runs" / "synthetic_N"
            c.write(directory / "orders.json", [{"epoch": 1, "sample_order_sha256": "tampered"}])
            with self.assertRaisesRegex(RuntimeError, "ARTIFACT_CHANGED"):
                f._execution_counts({"units": items}, receipts)

    def test_synthetic_whole_stage_produces_decision_and_anonymous_outputs(self):
        with workspace():
            units = [dict(task=t, arm=a, seed=s, unit_id=f"{t}__{a}__seed{s}")
                     for t in c.TASKS for s in (42, 3407) for a in c.ARMS]
            lock = dict(units=units, device="cpu")
            c.write(c.LOCK, lock)
            lock_sha = c.sha(c.LOCK)
            barrier_path = c.PUBLIC / "P1A_SOURCE_COMPLETE.json"
            items = []
            for unit in units:
                path = c.PRIVATE / "runs" / unit["unit_id"] / "receipt.json"
                c.write(path, dict(effective_successful_updates=1))
                items.append(dict(unit, receipt_path=path.relative_to(c.PRIVATE).as_posix()))
            barrier = dict(stage="p1a", lock_sha256=lock_sha, expected_units=24, units=items)
            c.write(barrier_path, barrier)
            values = {task: pack(task)[0] for task in c.TASKS}

            def assessed(task, q):
                value = values[task]
                dense = metrics.dense_from_queries(q)
                sm, rows = metrics.score(dense, value["target_encoded"], value["target_mask"], value["ids"],
                    value["domains"], source_support=np.ones(128, dtype=np.int64),
                    provenance=value["provenance"], offset_group=value["origin_offset_group"])
                cohort = c.array_sha({k: value[k] for k in ("ids", "domains", "anchor", "target_encoded", "target_mask", "provenance")})
                return sm, rows, dict(cohort_sha256=cohort, independent_native_main_metric_max_absolute_difference=0.)

            def mocked_neural(unit, *args, **kwargs):
                q = np.full((2, 128), {"N": .1, "A": .09, "D": .08}[unit["arm"]])
                sm, rows, audit = assessed(unit["task"], q)
                return {}, sm, rows, audit, False

            def mocked_ridge(task, variant, *args, **kwargs):
                q = np.full((2, 128), {"S": .12, "A": .09, "D": .07}[variant])
                sm, _, _ = assessed(task, q)
                path = c.PRIVATE / "ridges" / task / variant / "inner.npz"
                c.save_npz(path, **archive_of(values[task], q))
                return dict(status="COMPLETE", lock_sha256=lock_sha, task=task, variant=variant,
                    summary=sm, predictions_path=path.relative_to(c.PRIVATE).as_posix(), predictions_sha256=c.sha(path))

            counts = dict(completed=24, training_fit_attempts=24, failed_or_interrupted_training_fit_attempt_records=0,
                checkpointed_effective_epochs=24, effective_successful_updates=24,
                physical_successful_updates_recorded=24, physical_AMP_skipped_steps_recorded=0, debug_optimizer_updates=0)
            manifests = {task: dict(source_query_support=[dict(query_cycle=int(q), battery_count=1,
                domain_count=1, by_domain={"source": 1}) for q in c.query_cycles()]) for task in c.TASKS}
            with patch.object(execution, "checked_lock", return_value=(lock, lock_sha)), \
                 patch.object(f, "_barrier", return_value=(barrier_path, barrier)), \
                 patch.object(f.data, "load_manifest", side_effect=lambda t: manifests[t]), \
                 patch.object(f.data, "load_pack", side_effect=lambda t, *a, **k: values[t]), \
                 patch.object(f.data, "load_inner_target", side_effect=lambda t, **k: values[t]), \
                 patch.object(f, "_neural_inner", side_effect=mocked_neural), \
                 patch.object(f, "_execution_counts", return_value=counts), \
                 patch.object(ridge_runs, "evaluate_inner", side_effect=mocked_ridge):
                result = f.finalize_stage("p1a")
            self.assertTrue(result["decision"]["extension_allowed"])
            self.assertTrue(result["decision"]["expand"])
            self.assertFalse(result["decision"]["p2_entry"]["all_four_conditions_met"])
            self.assertEqual(result["decision"]["recomputation_audit"]["saved_prediction_recomputations"], 36)
            self.assertEqual(len(result["public_paths"]), 8)
            for relative in result["public_paths"]:
                body = (c.ROOT / relative).read_text(encoding="utf-8")
                self.assertNotIn("synthetic_0", body)
                self.assertNotIn("battery_id", body)
                self.assertNotIn(str(c.PRIVATE), body)
            self.assertTrue((c.PRIVATE / "finalization/p1a/DONE.json").is_file())


if __name__ == "__main__":
    unittest.main()
