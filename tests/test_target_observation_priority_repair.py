"""Synthetic V1.1 priority checks; no real files or prediction arrays."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.target_observation_validity import correction as repair
from scripts.target_observation_validity.observation import RULE_CONFIG, classify_record
from scripts.target_observation_validity.observation_v2 import (
    classify_record_v1_1, REPAIR_REASON, REPAIRED_REASON,
)
from scripts.target_observation_validity.scanner import _classify_cell


def placeholder():
    return {"cycle_number": 101, "time_in_s": [0., 1., 2.],
            "voltage_in_V": [0., 0., 0.], "current_in_A": [0., 0., 0.],
            "charge_capacity_in_Ah": [0., 0., 0.],
            "discharge_capacity_in_Ah": [0., 0., 0.]}


class PriorityRepairTests(unittest.TestCase):
    def test_zero_placeholder_priority_repaired_with_incomplete_voltage_or_time(self):
        record = placeholder()
        old = classify_record(record, 1., 1.)
        self.assertEqual(old["reason"], REPAIR_REASON)
        new = classify_record_v1_1(record, 1., 1.)
        self.assertEqual(new["capacity_state"], 2)
        self.assertEqual(new["reason"], REPAIRED_REASON)
        self.assertEqual({k: v for k, v in old.items() if k not in ("capacity_state", "capacity_observation_state", "reason")},
                         {k: v for k, v in new.items() if k not in ("capacity_state", "capacity_observation_state", "reason")})
        record["time_in_s"][1] = float("nan")
        self.assertEqual(classify_record_v1_1(record, 1., 1.)["capacity_state"], 2)

    def test_missing_nonfinite_nonzero_or_unaligned_counters_stay_uncertain(self):
        for value in (None, [0., 1., 0.], [0., float("nan"), 0.], [], [0., 0.]):
            record = placeholder()
            if value is None:
                del record["charge_capacity_in_Ah"]
            else:
                record["charge_capacity_in_Ah"] = value
            self.assertEqual(classify_record_v1_1(record, 1., 1.), classify_record(record, 1., 1.))

    def test_supported_and_other_v1_states_are_unchanged(self):
        record = placeholder()
        record.update(voltage_in_V=[4., 3.9, 3.8], current_in_A=[-1., -1., -1.],
                      discharge_capacity_in_Ah=[0., .4, .9])
        self.assertEqual(classify_record_v1_1(record, 1., 1.), classify_record(record, 1., 1.))
        self.assertEqual(classify_record_v1_1(record, 1., 1.)["capacity_state"], 1)

    def test_repair_replays_all_arrays_and_changes_only_three_to_two(self):
        raw = {"cycle_data": [placeholder()], "nominal_capacity_in_Ah": 1., "SOC_interval": [0., 1.]}
        processed = {"cycle_numbers": [101], "SOH": [.9]}
        ordinal = np.full(5000, -1, np.int64); ordinal[100] = 0
        target = np.zeros(5000, np.float32); target[100] = (np.float32(.9)-np.float32(.8))/np.float32(.2)
        mask = np.zeros(5000, bool); mask[100] = True
        legacy = {"processed_ordinal_index": ordinal, "target_encoded": target,
                  "target_mask": mask, "raw_coordinate_support": mask}
        receipt = {"target": {"legacy_last_supplied_cycle": 101, "legacy_last_soh": .9}}
        old, summary = _classify_cell(raw, processed, legacy, receipt, config=RULE_CONFIG)
        new, updated, changes, dense = repair._apply_in_memory(raw, processed, legacy, receipt, old, summary, RULE_CONFIG)
        self.assertEqual(dense, 1); self.assertEqual(changes[0]["cycle"], 101)
        self.assertEqual(old["capacity_state"][100], 3); self.assertEqual(new["capacity_state"][100], 2)
        self.assertEqual(updated["endpoint"]["status"], "legacy_stop_at_invalid_record")
        for key in old:
            if key != "capacity_state":
                self.assertTrue(repair._array_equal_bits(old[key], new[key]))
        tampered = deepcopy(old); tampered["target_value_origin"][100] = 4
        with self.assertRaisesRegex(RuntimeError, "REPLAY_NOT_BITWISE"):
            repair._apply_in_memory(raw, processed, legacy, receipt, tampered, summary, RULE_CONFIG)

    def test_active_index_without_pass_uses_base_and_pass_hash_failure_is_not_hidden(self):
        root = Path(__file__).resolve().parents[1] / ".cache" / "synthetic_priority_repair"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as d:
            with patch.object(repair.c, "PRIVATE", Path(d)):
                self.assertEqual(repair.active_census_path(), Path(d)/"CENSUS_INDEX.json")
                repair.c.write(Path(d)/"priority_v1_1/REPAIR_RECEIPT.json", {"status": "PASS"})
                with patch.object(repair, "verify_priority_repair", side_effect=RuntimeError("tampered")):
                    with self.assertRaisesRegex(RuntimeError, "tampered"):
                        repair.active_census_path()


if __name__ == "__main__":
    unittest.main()
