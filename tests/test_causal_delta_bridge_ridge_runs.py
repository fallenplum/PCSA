"""Mock Ridge orchestration: synthetic arrays, no real data, fits or network."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.causal_delta_bridge import ridge_runs as runs

c = runs.c


def prefix_pack(role, count, *, target=False):
    rng = np.random.default_rng({"train": 15, "val": 27, "inner": 34}[role])
    pack = dict(RAW=rng.normal(size=(count, 100, 2, 3, 150)).astype(np.float32),
        S=rng.normal(size=(count, 100)).astype(np.float32),
        soh_mask=np.ones((count, 100), dtype=np.bool_),
        point_mask=np.ones((count, 100, 2, 150), dtype=np.bool_),
        anchor=np.full(count, .7, dtype=np.float32), ids=np.array([f"synthetic_{role}_{i}" for i in range(count)]),
        domains=np.array(["ISU_ILCC"] * count if role == "inner" else ["MATR", "RWTH", "MATR"][:count]))
    if target:
        pack.update(target_encoded=np.zeros((count, 5000), dtype=np.float32),
                    target_mask=np.zeros((count, 5000), dtype=np.bool_),
                    provenance=np.zeros((count, 5000), dtype=np.uint8),
                    origin_offset_group=np.array(["middle"] * count))
        selected = c.query_indices()[:2]
        pack["target_encoded"][:, selected] = .8
        pack["target_mask"][:, selected] = True
        pack["provenance"][:, selected] = 2
    return pack


@contextmanager
def workspace(*, tie=False, fail_variant=None):
    real_root = c.ROOT.resolve()
    parent = real_root / ".cache" / "rr_tests"
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.resolve().is_relative_to(real_root):
        raise RuntimeError("SYNTHETIC_PARENT_ESCAPES_WORKSPACE")
    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        root = Path(temporary).resolve()
        if not root.is_relative_to(parent.resolve()):
            raise RuntimeError("SYNTHETIC_TARGET_ESCAPES_VERIFIED_PARENT")
        with patch.multiple(c, ROOT=root, PRIVATE=root / "p", PUBLIC=root / "r", LOCK=root / "lock.json"):
            task = c.TASKS[0]
            lock = {"units": [{"task": task}], "schema": "synthetic_only"}
            c.write(c.LOCK, lock)
            train, val = prefix_pack("train", 3, target=True), prefix_pack("val", 2, target=True)
            inner = prefix_pack("inner", 2)
            targets = prefix_pack("inner", 2, target=True)
            labels = {key: targets[key] for key in runs.TARGET_FIELDS}
            files = {}
            for role in ("train", "val"):
                path = c.PRIVATE / "data" / (role + ".npz")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic opaque source bytes\n")
                files[role] = {"path": path.relative_to(c.PRIVATE).as_posix(), "sha256": c.sha(path)}
            mask = train["target_mask"][:, c.query_indices()]
            rows = [{"query_cycle": int(cycle), "battery_count": int(mask[:, j].sum()),
                "domain_count": len(set(train["domains"][mask[:, j]]))}
                for j, cycle in enumerate(c.query_cycles())]
            manifest = {"source_query_support": rows, "files": files}

            def load_pack(_, role):
                if role == "train": return train
                if role == "val": return val
                raise AssertionError("Source accessed another role")

            def load_inner_target(_, *, source_barrier):
                c.require(c.read(source_barrier).get("authorized") is True, "MOCK_SOURCE_BARRIER_NOT_AUTHORIZED")
                return labels

            data = SimpleNamespace(load_pack=unittest.mock.Mock(side_effect=load_pack),
                load_manifest=unittest.mock.Mock(return_value=manifest),
                load_inner_target=unittest.mock.Mock(side_effect=load_inner_target))

            def fitted(features, target_encoded, target_mask, *, variant, scaler):
                if variant == fail_variant:
                    raise RuntimeError("SYNTHETIC_FIT_FAILURE")
                support = target_mask[:, c.query_indices()].sum(axis=0)
                return {"variant": variant, "scaler": scaler, "shared_scaler_sha256": runs.ridge.scaler_hash(scaler),
                    "source_support": support, "source_zero_query_count": int(np.sum(support == 0)),
                    "solver_groups": [{"synthetic": True}], "factorizations": 1,
                    "source_feature_dimension": 520 if variant == "S" else 880}

            def predict(fit, features, alpha):
                offset = .1 if tie or alpha == .1 else .11
                return features["anchor"][:, None] + offset * (fit["source_support"] > 0)[None]

            with patch.object(runs, "_data", return_value=data), \
                 patch.object(runs.ridge, "fit_alpha_grid", side_effect=fitted) as fit_mock, \
                 patch.object(runs.ridge, "predict_queries", side_effect=predict) as predict_mock, \
                 patch.object(runs.ridge, "fit_shared_scaler", wraps=runs.ridge.fit_shared_scaler) as scaler_mock:
                yield SimpleNamespace(root=root, task=task, lock=lock, data=data, train=train, val=val,
                    inner=inner, targets=labels, fit=fit_mock, predict=predict_mock, scaler=scaler_mock,
                    manifest=manifest)


class RidgeRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_source_selects_three_variants_one_shared_scaler_and_reuses_complete(self):
        with workspace() as x:
            receipts = runs.run_source(x.task, x.lock)
            self.assertEqual(len(receipts), 3)
            self.assertEqual([r["selected_alpha"] for r in receipts], [.1] * 3)
            self.assertEqual(x.scaler.call_count, 1)
            self.assertEqual(x.fit.call_count, 3)
            self.assertEqual(x.data.load_inner_target.call_count, 0)
            self.assertEqual(x.data.load_pack.call_count, 2)
            self.assertEqual(len({r["shared_scaler_sha256"] for r in receipts}), 1)
            for r in receipts:
                self.assertEqual(r["status"], "COMPLETE")
                self.assertEqual(r["source_zero_query_count"], 126)
                self.assertEqual(r["alpha_candidates"], 9)
                c.public_guard(r)
            calls = x.predict.call_count
            again = runs.run_source(x.task, x.lock)
            self.assertEqual(receipts, again)
            self.assertEqual(x.predict.call_count, calls)
            self.assertEqual(x.fit.call_count, 3)
            self.assertEqual(x.data.load_pack.call_count, 2)
            # Changing a retained source pack is detected even on the skip path.
            path = c.PRIVATE / x.manifest["files"]["train"]["path"]
            path.write_bytes(b"changed synthetic bytes\n")
            with self.assertRaisesRegex(RuntimeError, "RETAINED_RIDGE_SOURCE_PACK_CHANGED"):
                runs.run_source(x.task, x.lock)
            self.assertEqual(x.fit.call_count, 3)

    def test_source_ties_keep_first_grid_alpha_and_failure_is_not_refit(self):
        with workspace(tie=True) as x:
            receipts = runs.run_source(x.task, x.lock)
            self.assertTrue(all(r["selected_alpha"] == runs.ridge.ALPHA_GRID[0] for r in receipts))
        with workspace(fail_variant="A") as x:
            with self.assertRaisesRegex(RuntimeError, "SYNTHETIC_FIT_FAILURE"):
                runs.run_source(x.task, x.lock)
            self.assertTrue((runs._directory(x.task) / "SOURCE_FAILURE.json").exists())
            self.assertTrue((runs._variant_directory(x.task, "S") / "receipt.json").exists())
            with self.assertRaisesRegex(RuntimeError, "PARTIAL_OR_FAILED_RIDGE_TASK_NO_AUTOMATIC_REFIT"):
                runs.run_source(x.task, x.lock)
            self.assertEqual(x.fit.call_count, 2)
            self.assertEqual(x.data.load_inner_target.call_count, 0)

    def test_inner_requires_authorization_and_reuses_prior_stage_without_predict(self):
        with workspace() as x:
            runs.run_source(x.task, x.lock)
            calls = x.predict.call_count
            barrier = c.PUBLIC / "P1A_SOURCE_COMPLETE.json"
            c.write(barrier, {"authorized": False})
            with self.assertRaisesRegex(RuntimeError, "MOCK_SOURCE_BARRIER_NOT_AUTHORIZED"):
                runs.evaluate_inner(x.task, "S", x.inner, x.targets, x.lock, source_barrier=barrier)
            self.assertEqual(x.predict.call_count, calls)
            c.write(barrier, {"authorized": True})
            receipt = runs.evaluate_inner(x.task, "S", x.inner, x.targets, x.lock, source_barrier=barrier)
            self.assertEqual(receipt["status"], "COMPLETE")
            self.assertFalse(receipt["alpha_selection_repeated"])
            self.assertEqual(x.predict.call_count, calls + 2)
            self.assertTrue((c.PRIVATE / receipt["predictions_path"]).is_file())
            c.public_guard(receipt)
            second_barrier = c.PUBLIC / "P1B_SOURCE_COMPLETE.json"
            c.write(second_barrier, {"authorized": True})
            reused = runs.evaluate_inner(x.task, "S", x.inner, None, x.lock, source_barrier=second_barrier)
            self.assertEqual(reused, receipt)
            self.assertEqual(x.predict.call_count, calls + 2)
            self.assertEqual(x.fit.call_count, 3)

    def test_target_mismatch_and_changed_fit_rejected_before_inner_prediction(self):
        with workspace() as x:
            runs.run_source(x.task, x.lock)
            barrier = c.PUBLIC / "P1A_SOURCE_COMPLETE.json"
            c.write(barrier, {"authorized": True})
            bad = dict(x.targets)
            bad["target_encoded"] = bad["target_encoded"].copy()
            bad["target_encoded"][0, 100] += .1
            calls = x.predict.call_count
            with self.assertRaisesRegex(RuntimeError, "PASSED_INNER_TARGET_DIFFERS"):
                runs.evaluate_inner(x.task, "S", x.inner, bad, x.lock, source_barrier=barrier)
            self.assertEqual(x.predict.call_count, calls)
            path = runs._variant_directory(x.task, "S") / "fit.pkl"
            path.write_bytes(b"untrusted replacement, do not unpickle\n")
            with patch.object(runs.pickle, "load", side_effect=AssertionError("Should not decode changed pickle")):
                with self.assertRaisesRegex(RuntimeError, "RIDGE_SOURCE_ARTIFACT_CHANGED"):
                    runs.evaluate_inner(x.task, "S", x.inner, x.targets, x.lock, source_barrier=barrier)
            self.assertEqual(x.predict.call_count, calls)


if __name__ == "__main__":
    unittest.main()
