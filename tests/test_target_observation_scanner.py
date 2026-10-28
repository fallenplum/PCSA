"""Synthetic scanner tests: no real data, checkpoint, or optimiser access."""
import hashlib
import pickle
import tempfile
from pathlib import Path
import unittest

import numpy as np

from scripts.target_observation_validity.scanner import (
    _read_pickle, _classify_cell, endpoint_summary, ORIGIN,
)
from scripts.target_observation_validity.observation import RULE_CONFIG


def obs(cycle, state, ratio):
    return {"cycle": cycle, "capacity_state": state, "record_local_capacity_ratio": ratio}


class ScannerTests(unittest.TestCase):
    def test_hash_includes_trailing_bytes_and_rejects_wrong_identity(self):
        root = Path(__file__).resolve().parents[1] / ".cache" / "synthetic_observation_scanner"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as d:
            path = Path(d) / "synthetic.pkl"
            raw = pickle.dumps({"signal": [1, 2]}, protocol=4) + b"trailing"
            path.write_bytes(raw)
            value, evidence = _read_pickle(path, hashlib.sha256(raw).hexdigest())
            self.assertEqual(value["signal"], [1, 2])
            self.assertEqual(evidence["bytes_after_pickle_stop"], 8)
            self.assertEqual(evidence["bytes_hashed"], len(raw))
            with self.assertRaisesRegex(RuntimeError, "SHA_CHANGED"):
                _read_pickle(path, "0"*64)

    def test_gap_crossing_recovery_not_last_value_rule(self):
        rows = [obs(101, 1, .9), obs(109, 1, .7), obs(110, 1, .95)]
        endpoint, post = endpoint_summary(rows, legacy_last_cycle=110, legacy_last_value=.95,
                                          legacy_target_present=np.ones(5000, dtype=bool))
        self.assertEqual(endpoint["status"], "endpoint_definition_unknown")
        self.assertEqual(endpoint["crossing_interval"], [101, 109])
        self.assertEqual(endpoint["supported_above_after_first_cross_count"], 1)
        self.assertFalse(endpoint["complete_80_percent_EOL_certified"])

    def test_invalid_endpoint_candidates_not_labels_and_beyond_scope(self):
        rows = [obs(101, 1, .9), obs(102, 2, 0.), obs(103, 1, .85), obs(5100, 1, .75)]
        present = np.zeros(5000, dtype=bool); present[100:102] = True
        endpoint, post = endpoint_summary(rows, legacy_last_cycle=102, legacy_last_value=0.,
                                          legacy_target_present=present)
        self.assertEqual(endpoint["status"], "legacy_stop_at_invalid_record")
        self.assertEqual(endpoint["first_supported_record_local_crossing_cycle"], 5100)
        self.assertEqual(post["recoverable_dense_candidate_cycles"], [103])
        self.assertEqual(post["beyond_fixed_query_range"]["supported"], 1)

    def test_current_agreement_and_unknown_origin_preserve_supported_state(self):
        record = {"cycle_number": 101, "time_in_s": [0., 1., 2.],
                  "voltage_in_V": [4., 3.8, 3.7], "current_in_A": [-1., -1., -1.],
                  "discharge_capacity_in_Ah": [0., .4, .9]}
        raw = {"cycle_data": [record], "nominal_capacity_in_Ah": 1., "SOC_interval": [0., 1.]}
        ordinal = np.full(5000, -1, dtype=np.int64); ordinal[100] = 0
        target = np.zeros(5000, np.float32); target[100] = (np.float32(.9)-np.float32(.8))/np.float32(.2)
        mask = np.zeros(5000, bool); mask[100] = True
        legacy = {"processed_ordinal_index": ordinal, "target_encoded": target,
                  "target_mask": mask, "raw_coordinate_support": mask}
        receipt = {"target": {"legacy_last_supplied_cycle": 101, "legacy_last_soh": .9}}
        arrays, _ = _classify_cell(raw, {"cycle_numbers": [101], "SOH": [.9]}, legacy, receipt, config=RULE_CONFIG)
        self.assertEqual(arrays["target_value_origin"][100], ORIGIN["current_record_local_consistency"])
        self.assertEqual(arrays["capacity_state"][100], 1)
        target[100] = (np.float32(.85)-np.float32(.8))/np.float32(.2)
        arrays, _ = _classify_cell(raw, {"cycle_numbers": [101], "SOH": [.85]}, legacy, receipt, config=RULE_CONFIG)
        self.assertEqual(arrays["target_value_origin"][100], ORIGIN["unknown"])
        self.assertEqual(arrays["capacity_state"][100], 1)
        with self.assertRaisesRegex(RuntimeError, "COORDINATE_NOT_UNIQUE"):
            _classify_cell({**raw, "cycle_data": [record, record]},
                           {"cycle_numbers": [101], "SOH": [.85]}, legacy, receipt, config=RULE_CONFIG)


if __name__ == "__main__":
    unittest.main()
