"""Synthetic access and privacy acceptance, with no real data or model."""
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scripts.query_objective_audit_20261027 import run


@contextmanager
def workspace_temp():
    parent = (run.ROOT / ".cache/query_objective_audit_20261027/synthetic_guard_tests").resolve()
    if not parent.is_relative_to(run.ROOT.resolve()):
        raise ValueError("SYNTHETIC_TEMP_MUST_STAY_IN_WORKTREE")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        if not Path(directory).resolve().is_relative_to(parent):
            raise ValueError("SYNTHETIC_TEMP_TARGET_MUST_STAY_IN_TEST_PARENT")
        yield directory


class SourceSupportGuards(unittest.TestCase):
    def entry(self, root, path):
        positions = np.linspace(100, 4999, 128).astype(np.float32)
        original = np.zeros((2, 5000), dtype=bool)
        original[0, 100:200] = True
        original[1, 100:300] = True
        # These payloads raise under allow_pickle=False if accessed. Their
        # presence must not make a mask-only support read deserialize them.
        forbidden = np.asarray([object()], dtype=object)
        np.savez(path, original_target_mask=original, ids=np.asarray(["synthetic_a", "synthetic_b"]),
                 domains=np.asarray(["synthetic_domain", "synthetic_domain"]),
                 query_positions=positions, target=forbidden, prediction=forbidden,
                 queries=forbidden, anchor_encoded=forbidden, mask=forbidden)
        return {"task": "synthetic_task", "pack_relative": path.relative_to(root).as_posix(),
                "sha256": run.sha(path), "count": 2, "expected_grid": positions.tolist(),
                "decoded_fields": ["original_target_mask", "ids", "domains", "query_positions"]}

    def test_mask_only_access_does_not_decode_labels_or_predictions(self):
        with workspace_temp() as directory:
            root = Path(directory)
            entry = self.entry(root, root / "support.npz")
            with patch.object(run, "SOURCE_ROOT", root):
                result = run.support_counts([entry])
            self.assertEqual(len(result["node_rows"]), 128)
            self.assertEqual(result["node_rows"][0]["train_supported"], 2)
            self.assertGreater(result["audit"][0]["zero_support_query_nodes"], 0)
            run.public_guard(result)

    def test_grid_drift_fails_before_support_results(self):
        with workspace_temp() as directory:
            root = Path(directory)
            entry = self.entry(root, root / "support.npz")
            entry["expected_grid"][1] += 1
            with patch.object(run, "SOURCE_ROOT", root):
                with self.assertRaisesRegex(ValueError, "TRAIN_QUERY_GRID_CHANGED"):
                    run.support_counts([entry])

    def test_content_drift_fails_closed(self):
        with workspace_temp() as directory:
            root = Path(directory)
            entry = self.entry(root, root / "support.npz")
            entry["sha256"] = "0" * 64
            with patch.object(run, "SOURCE_ROOT", root):
                with self.assertRaisesRegex(ValueError, "TRAIN_MASK_PACK_CHANGED"):
                    run.support_counts([entry])

    def test_public_output_rejects_nested_individual_arrays(self):
        with self.assertRaisesRegex(ValueError, "PRIVATE_PAYLOAD"):
            run.public_guard({"safe": [{"ids": ["synthetic_only"]}]})
        run.public_guard({"unique_battery_count": 2, "support": 4, "domain": "synthetic_domain"})

    def test_train_target_injected_into_allowlist_is_rejected_before_access(self):
        with patch.object(np, "load") as load:
            with self.assertRaisesRegex(ValueError, "EXACT_TRAIN_MASK_FIELD_ALLOWLIST"):
                run.support_counts([{"decoded_fields": [*run.TRAIN_KEYS, "target"]}])
            load.assert_not_called()

    def test_public_output_rejects_arrays_paths_and_other_private_keys(self):
        for value in ({"safe": np.zeros(4)}, {"original_target_mask": [[True]]},
                      {"anchor_encoded": [1.]}, {"safe": "Z" + chr(58) + "/synthetic/selected.pt"}):
            with self.subTest(type=type(value).__name__):
                with self.assertRaises(ValueError):
                    run.public_guard(value)

    def test_exact_role_matrix_rejects_inner_prediction_path(self):
        entries = []
        for objective, folder in run.OBJECTIVES.items():
            for task in run.TASKS:
                for seed in run.SEEDS:
                    unit = f"{task}__BS_MLP__seed{seed}"
                    entries.append({"objective": objective, "task": task, "seed": seed, "unit_id": unit,
                        "pack_relative": ".cache/" + run.PREFIX + folder + "/" + unit + "/" + run.VAL_FILE})
        training = [{"task": task, "decoded_fields": list(run.TRAIN_KEYS),
            "pack_relative": ".cache/" + run.PREFIX + "baselines/" + task + "__BS_MLP__seed42/" + run.TRAIN_FILE}
            for task in run.TASKS]
        payload = {"entries": entries, "training_support_entries": training}
        run.validate_matrix(payload)
        entries[0]["pack_relative"] = entries[0]["pack_relative"].replace(run.VAL_FILE, "scored_inner_predictions.npz")
        with self.assertRaisesRegex(ValueError, "VALIDATION_ROLE_PATH_CHANGED"):
            run.validate_matrix(payload)

    def test_endpoint_support_does_not_imply_continuous_interval_support(self):
        with workspace_temp() as directory:
            root = Path(directory)
            path = root / "support.npz"
            entry = self.entry(root, path)
            with np.load(path, allow_pickle=False) as archive:
                values = {key: archive[key] for key in run.TRAIN_KEYS}
            values["original_target_mask"][:, 110] = False
            np.savez(path, **values)
            entry["sha256"] = run.sha(path)
            with patch.object(run, "SOURCE_ROOT", root):
                row = run.support_counts([entry])["node_rows"][0]
            self.assertEqual(row["joint_next_node_supported"], 2)
            self.assertEqual(row["continuous_next_interval_supported"], 0)

    def test_wrong_remote_publication_fails_before_any_numeric_decode(self):
        with workspace_temp() as directory:
            path = Path(directory) / "lock.json"
            path.write_text("{}", encoding="utf-8")
            commit = "a" * 40
            lock = {"status": run.STATUS, "branch": run.BRANCH, "source_code_sha256": {},
                "environment": {"python": run.sys.version, "numpy": run.importlib.metadata.version("numpy"), "blas_threads": 1}}
            publication = {"status": "PUSHED_REMOTE_SHA_AND_EXACT_BLOBS_VERIFIED", "commit": commit, "remote_ref_sha": commit}
            def reader(value):
                return lock if Path(value) == path else publication
            def git(*arguments):
                if arguments[0] == "show":
                    return path.read_bytes()
                if arguments[0] == "ls-remote":
                    return (("b" * 40) + " refs/heads/" + run.BRANCH).encode()
                return b""
            with patch.object(run, "LOCK", path), patch.object(run, "sha", return_value="mock_hash"), \
                 patch.object(run, "read", side_effect=reader), patch.object(run, "git", side_effect=git), \
                 patch.object(run, "code_files", return_value=[]), patch.object(run, "support_counts") as support, \
                 patch.object(np, "load") as numeric:
                with self.assertRaisesRegex(ValueError, "PUBLISHED_REMOTE_SHA_REQUIRED_BEFORE_DECODE"):
                    run.run("mock_hash", commit)
                support.assert_not_called()
                numeric.assert_not_called()


if __name__ == "__main__":
    unittest.main()
