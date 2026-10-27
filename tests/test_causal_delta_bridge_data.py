"""Synthetic P0 role/target isolation and sealed-inner access checks."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.causal_delta_bridge import common as C
from scripts.causal_delta_bridge import data
from scripts.causal_delta_bridge import prefix
from tests.test_causal_delta_bridge_prefix import raw


@contextmanager
def workspace():
    real_root = C.ROOT.resolve()
    parent = real_root / ".cache" / "p0_data_tests"
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.resolve().is_relative_to(real_root):
        raise RuntimeError("SYNTHETIC_PARENT_ESCAPE")
    with tempfile.TemporaryDirectory(dir=parent) as name:
        root = Path(name).resolve()
        if not root.is_relative_to(parent.resolve()):
            raise RuntimeError("SYNTHETIC_TARGET_ESCAPE")
        with patch.multiple(C, PRIVATE=root / "p", PUBLIC=root / "r", LOCK=root / "lock.json"):
            yield root


def role_fixture(role):
    bid = "synthetic.pkl"
    arrays = prefix.build_prefix(raw([1, 100]))["arrays"]
    scaler = prefix.fit_source_scaler([arrays])
    label = {"target_encoded": np.zeros(5000, np.float32), "target_mask": np.r_[np.zeros(100, bool), np.ones(4900, bool)],
             "provenance": np.ones(5000, np.uint16)}
    pack = data._pack([bid], {bid: "synthetic_domain"}, {bid: data._minimal(arrays)}, scaler,
                      labels=None if role == "inner_prefix" else {bid: label})
    path = C.PRIVATE / (role + ".npz")
    C.save_npz(path, **pack)
    manifest = {"task": C.TASKS[0], "files": {role: data._file(path, count=1, keys=list(pack))},
                "eligible_ids": {"inner" if role == "inner_prefix" else role: [bid]},
                "eligible_ids_sha256": {"inner" if role == "inner_prefix" else role: C.ids_sha([bid])}}
    return pack, manifest


def sealed_barrier(stage="p1a"):
    C.write(C.LOCK, {"synthetic": "frozen protocol"})
    lock_sha = C.sha(C.LOCK)
    units = []
    seeds = (42, 3407) if stage == "p1a" else (42, 3407, 2024)
    for task in C.TASKS:
        for arm in C.ARMS:
            for seed in seeds:
                index = len(units)
                uid = f"{task}__{arm}__seed{seed}"
                selected = C.PRIVATE / "s" / f"{index:02}.pt"
                selected.parent.mkdir(parents=True, exist_ok=True)
                selected.write_bytes(b"opaque synthetic weight bytes, not a model")
                receipt = C.PRIVATE / "m" / f"{index:02}.json"
                external = C.PRIVATE / "e" / f"{index:02}.json"
                C.write(receipt, {"status": "COMPLETE", "unit_id": uid, "lock_sha256": lock_sha,
                                  "selected_checkpoint_sha256": C.sha(selected)})
                C.write(external, {"unit_id": uid, "actual_process_returncode": 0,
                                   "receipt_sha256": C.sha(receipt)})
                unit = {"unit_id": uid, "task": task, "arm": arm, "seed": seed}
                for name, path in (("selected", selected), ("receipt", receipt), ("external_receipt", external)):
                    unit[name + "_path"] = path.relative_to(C.PRIVATE).as_posix()
                    unit[name + "_sha256"] = C.sha(path)
                units.append(unit)
    result = {"status": "ALL_REGISTERED_SOURCE_SELECTIONS_COMPLETE", "stage": stage,
              "lock_sha256": lock_sha, "expected_units": len(units), "units": units}
    path = C.PUBLIC / ("P1A_SOURCE_COMPLETE.json" if stage == "p1a" else "P1B_SOURCE_COMPLETE.json")
    C.write(path, result)
    return path, result


class DataBoundaryTests(unittest.TestCase):
    def test_observed_cycle_trace_ignores_padding_and_no_capacity_arrays(self):
        trace = {"supplied_record": np.zeros(5000, bool), "supplied_cycle_number": np.full(5000, "", dtype="U12")}
        trace["supplied_record"][:3] = True
        trace["supplied_cycle_number"][:3] = ["2", "4.0", "100"]
        np.testing.assert_array_equal(data._observed_cycles(trace), [2, 4, 100])
        trace["target"] = np.zeros(5000)
        with self.assertRaises(RuntimeError): data._observed_cycles(trace)
        trace.pop("target"); trace["supplied_cycle_number"][1] = "2"
        with self.assertRaises(RuntimeError): data._observed_cycles(trace)

    def test_source_pack_and_inner_prefix_have_disjoint_target_allowlists(self):
        with workspace():
            source, source_manifest = role_fixture("train")
            with patch.object(data, "load_manifest", return_value=source_manifest):
                actual = data.load_pack(C.TASKS[0], "train")
                self.assertEqual(set(actual), set(data.COMMON_KEYS + data.TARGET_KEYS))
                self.assertTrue(actual["target_mask"].any())
            inner, inner_manifest = role_fixture("inner_prefix")
            with patch.object(data, "load_manifest", return_value=inner_manifest):
                with self.assertRaises(RuntimeError): data.load_pack(C.TASKS[0], "inner_prefix")
                actual = data.load_pack(C.TASKS[0], "inner_prefix", allow_inner=True)
                self.assertEqual(set(actual), set(data.COMMON_KEYS))
                self.assertFalse(set(data.TARGET_KEYS) & set(actual))
                self.assertNotIn("origin_offset", actual)
                self.assertNotIn("future_length", actual)
                self.assertNotIn("EOL", actual)

    def test_saved_pack_hash_and_model_field_allowlist_fail_closed(self):
        with workspace():
            pack, manifest = role_fixture("train")
            path = data._path(C.PRIVATE, manifest["files"]["train"]["path"])
            pack["future_length"] = np.asarray([5000])
            C.save_npz(path, **pack)
            with patch.object(data, "load_manifest", return_value=manifest):
                with self.assertRaises(RuntimeError): data.load_pack(C.TASKS[0], "train")
            manifest["files"]["train"]["sha256"] = C.sha(path)
            with patch.object(data, "load_manifest", return_value=manifest):
                with self.assertRaises(RuntimeError): data.load_pack(C.TASKS[0], "train")

    def test_source_support_counts_are_not_query_length_weighted(self):
        pack = {"domains": np.asarray(["a", "a", "b"]), "target_mask": np.zeros((3, 5000), bool)}
        pack["target_mask"][0, C.query_indices()[0]] = True
        pack["target_mask"][:, C.query_indices()[1]] = True
        summary = data.source_query_support(pack)
        self.assertEqual((summary[0]["battery_count"], summary[0]["domain_count"]), (1, 1))
        self.assertEqual((summary[1]["battery_count"], summary[1]["domain_count"]), (3, 2))
        self.assertEqual(summary[2]["battery_count"], 0)

    def test_same_early_reference_support_and_scale_no_delta_refit(self):
        arrays = prefix.build_prefix(raw([1, 100]))["arrays"]
        scaler = prefix.fit_source_scaler([arrays])
        summary = data.representation_summary([data._minimal(arrays)], scaler)
        self.assertFalse(summary["delta_specific_scaler"])
        self.assertGreater(summary["common_Mstar_points"], 0)
        self.assertTrue(np.allclose(summary["delta"]["RMS"], 0., atol=1e-7))
        self.assertEqual(summary["fit_role"], "source_train_only")

    def test_origin_groups_use_frozen_source_bounds_with_explicit_na(self):
        q = {"q25": -.02, "q75": .03}
        np.testing.assert_array_equal(data.origin_groups([np.nan, -.03, -.02, .02, .03, .04], q), [-1, 0, 0, 1, 1, 2])
        np.testing.assert_array_equal(data.origin_groups([0., .1], {"q25": None, "q75": None}), [-1, -1])

    def test_inner_targets_require_complete_matrix_real_exit_and_hashes(self):
        with workspace():
            path, barrier = sealed_barrier()
            checked = data._verify_source_barrier(path)
            self.assertEqual(len(checked["units"]), 24)
            corrupt = dict(barrier, units=barrier["units"][:-1])
            C.write(path, corrupt)
            with self.assertRaises(RuntimeError): data._verify_source_barrier(path)
            C.write(path, barrier)
            unit = barrier["units"][0]
            external_path = data._path(C.PRIVATE, unit["external_receipt_path"])
            external = C.read(external_path); external["actual_process_returncode"] = 7
            C.write(external_path, external)
            unit["external_receipt_sha256"] = C.sha(external_path); C.write(path, barrier)
            with self.assertRaises(RuntimeError): data._verify_source_barrier(path)

    def test_third_seed_barrier_requires_preregistered_expansion_gate(self):
        with workspace():
            path, _ = sealed_barrier("p1b")
            C.write(C.PUBLIC / "P1_DECISION_p1a.json", {"expand": False})
            with self.assertRaises(RuntimeError): data._verify_source_barrier(path)
            C.write(C.PUBLIC / "P1_DECISION_p1a.json", {"expand": True})
            self.assertEqual(data._verify_source_barrier(path)["expected_units"], 36)


if __name__ == "__main__":
    unittest.main()
