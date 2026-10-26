"""Mock orchestration only: zero real arrays, fits, optimizers, Git or network."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from scripts.c_v1_head_controls_20261027 import run


@contextmanager
def workspace():
    original_root = run.ROOT.resolve()
    parent = original_root / ".cache" / run.STAGE / "driver_synthetic_tests"
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.resolve().is_relative_to(original_root):
        raise ValueError("SYNTHETIC_PARENT_ESCAPES_WORKSPACE")
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        root = Path(directory).resolve()
        if not root.is_relative_to(parent.resolve()):
            raise ValueError("SYNTHETIC_TARGET_ESCAPES_VERIFIED_PARENT")
        # Keep mocked private paths short enough for Windows MAX_PATH while
        # the entire unique fixture remains under the verified stage cache.
        private, public = root / "p", root / "results" / run.STAGE
        with patch.multiple(run, ROOT=root, PRIVATE=private, PUBLIC=public,
            QUAL_ROOT=private / "qualification", SOURCE_ROOT=root / "old_source", DATA_ROOT=root / "old_data",
            READ_LOCK=root / "configs" / run.STAGE / "read_lock.json",
            FORMAL_LOCK=root / "configs" / run.STAGE / "execution_lock.json"):
            yield root


def units():
    return [{"unit_id": f"{task}__{arm}__seed{seed}", "task": task, "seed": seed, "arm": arm,
        "initial_state_sha256": "a" * 64, "parameter_count": run.PARAMETERS[arm],
        "trainfeature_sha256": "b" * 64, "valfeature_sha256": "c" * 64,
        "encoder_identity": {"task": task, "seed": seed, "selected_model_state_sha256": "d" * 64}}
        for task in run.TASKS for seed in run.SEEDS for arm in run.ARMS]


def fake_fit_artifacts(unit, lock_sha):
    directory = run.unit_paths(unit)["output"]
    directory.mkdir(parents=True)
    names = ("selected.pt", "last.pt", "history.json", "attempt.json", "run_manifest.json", "replay.json",
        "selected_source_val_predictions_labels_masks.npz", "selected_source_train_predictions_labels_masks.npz")
    for name in names:
        if name == "attempt.json": run.write(directory / name, {"synthetic_optimizer_updates": 0})
        else: (directory / name).write_bytes(("synthetic opaque artifact " + name + "\n").encode())
    receipt = {"status": "COMPLETE", **{k: unit[k] for k in ("unit_id", "arm", "task", "seed")},
        "lock_sha256": lock_sha, "initial_state_sha256": unit["initial_state_sha256"],
        "trainable_parameters": unit["parameter_count"], "encoder_identity": unit["encoder_identity"],
        "selected_epoch": 40, "completed_epochs": 40, "checkpoint_replay_max_query_difference": 0.,
        "frozen_encoder_parameters_updated": 0, "inner_evaluations": 0, "outer_evaluations": 0,
        "automatic_retries": 0, "external_process_success_asserted": False,
        "runtime": {"device": "cpu", "dtype": "float32", "amp": False, "torch_threads": 1},
        "attempt": {"formal_fit_attempts": 1, "debug_optimizer_updates": 0,
            "synthetic_optimizer_updates": 0, "automatic_retries": 0, "completed_epochs": 40},
        "private_artifact_sha256": {name: run.sha(directory / name) for name in names}}
    receipt["selected_checkpoint_sha256"] = receipt["private_artifact_sha256"]["selected.pt"]
    run.write(directory / "receipt.json", receipt)
    run.write(directory / "DONE.json", {"status": "COMPLETE_HEAD_SOURCE_FIT", "unit_id": unit["unit_id"],
        "lock_sha256": lock_sha, "receipt_sha256": run.sha(directory / "receipt.json"),
        "selected_checkpoint_sha256": receipt["selected_checkpoint_sha256"],
        "last_checkpoint_sha256": receipt["private_artifact_sha256"]["last.pt"], "external_process_success_asserted": False})
    return receipt


@contextmanager
def mock_pipeline(*, nonzero_first=False, fail_first_publication=False, bad_done_first=False):
    lock_sha, code_commit = "1" * 64, "2" * 40
    final_paths = [f"results/{run.STAGE}/SYNTHETIC_FINAL.json", f"report/{run.STAGE}/SYNTHETIC_REPORT.md"]
    lock = {"units": units(), "final_public_paths": final_paths}
    launched, publications, finalized = [], [], []
    def child(command, **kwargs):
        assert command[:5] == [__import__("sys").executable, "-B", "-m", f"scripts.{run.STAGE}.run", "worker"]
        uid = command[command.index("--unit") + 1]
        assert uid not in launched
        unit = next(u for u in lock["units"] if u["unit_id"] == uid)
        permit = run.read(run.unit_paths(unit)["permit"])
        assert permit["published_code_commit"] == code_commit and permit["protocol_lock_sha256"] == lock_sha
        launched.append(uid)
        # A synthetic DONE does not override a real nonzero external exit.
        fake_fit_artifacts(unit, lock_sha)
        if bad_done_first and len(launched) == 1:
            path = run.unit_paths(unit)["output"] / "DONE.json"
            value = run.read(path)
            value["receipt_sha256"] = "0" * 64
            path.write_text(__import__("json").dumps(value), encoding="utf-8")
        return SimpleNamespace(returncode=7 if nonzero_first and len(launched) == 1 else 0)
    def publish(paths, receipt_path, message):
        if fail_first_publication and not publications:
            raise ValueError("synthetic publication interruption")
        publications.append(list(paths))
        result = {"status": "PUSHED_REMOTE_SHA_AND_EXACT_BLOBS_VERIFIED", "commit": "3" * 40,
            "remote_ref_sha": "3" * 40, "files": [{"path": p, "sha256": run.sha(run.ROOT / p)} for p in paths]}
        run.write(receipt_path, result)
        return result
    def finalize(locked, *, private_root, public_root):
        assert locked is lock and len(launched) == 24
        assert len(publications) == 25  # 24 units and a separate one-file barrier.
        assert publications[-1] == [f"results/{run.STAGE}/TRAINING_COMPLETION.json"]
        barrier = run.read(private_root / "publication/barrier.json")
        assert len(barrier["files"]) == 1
        for unit in lock["units"]:
            receipt = run.read(run.unit_paths(unit)["receipt"])
            assert receipt["returncode"] == 0
            run.verify_completed(unit, receipt, lock_sha)
        finalized.append(True)
        for name in final_paths:
            path = run.ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic anonymous final artifact\n")
        return {"public_paths": final_paths}
    finalizer = SimpleNamespace(PUBLIC_PATHS=final_paths, finalize=finalize)
    with patch.object(run, "checked_formal", return_value=(lock, lock_sha)), \
         patch.object(run, "verified_formal_gate", return_value={"commit": code_commit}), \
         patch.object(run, "verify_publication", return_value={"commit": code_commit}), \
         patch.object(run, "publish", side_effect=publish), \
         patch.object(run, "_finalizer", return_value=finalizer), \
         patch.object(run.subprocess, "run", side_effect=child):
        yield SimpleNamespace(lock=lock, sha=lock_sha, launched=launched, publications=publications, finalized=finalized)


class BoundedHeadDriver(unittest.TestCase):
    def test_exact_twenty_four_workers_publish_before_one_barrier_then_finalizer(self):
        with workspace(), mock_pipeline() as state:
            done = run.pipeline(state.sha)
            self.assertEqual(state.launched, [u["unit_id"] for u in state.lock["units"]])
            self.assertEqual(len(set(state.launched)), 24)
            self.assertEqual(len(state.publications), 26)
            self.assertEqual(state.finalized, [True])
            self.assertEqual(done["completed"], 24)
            self.assertEqual(done["outer_evaluations"], 0)
            with self.assertRaisesRegex(ValueError, "NO_RESUME"):
                run.pipeline(state.sha)
            self.assertEqual(len(state.launched), 24)

    def test_nonzero_worker_stops_with_actual_receipt_even_with_synthetic_done(self):
        with workspace(), mock_pipeline(nonzero_first=True) as state:
            with self.assertRaisesRegex(ValueError, "ACTUAL_SUCCESSFUL_EXTERNAL_EXIT"):
                run.pipeline(state.sha)
            self.assertEqual(len(state.launched), 1)
            self.assertFalse(state.publications)
            self.assertFalse(state.finalized)
            external = run.read(run.PRIVATE / "receipts" / (state.launched[0] + ".json"))
            self.assertEqual(external["returncode"], 7)
            failure = run.read(run.PRIVATE / "PIPELINE_FAILED.json")
            self.assertEqual(failure["completed_formal_fits"], 0)
            self.assertEqual(failure["not_started_formal_fits"], 23)
            self.assertFalse((run.PUBLIC / "TRAINING_COMPLETION.json").exists())

    def test_publication_failure_does_not_start_next_fit_or_erase_finished_fit(self):
        with workspace(), mock_pipeline(fail_first_publication=True) as state:
            with self.assertRaisesRegex(ValueError, "publication interruption"):
                run.pipeline(state.sha)
            self.assertEqual(len(state.launched), 1)
            failure = run.read(run.PRIVATE / "PIPELINE_FAILED.json")
            self.assertEqual(failure["completed_formal_fits"], 1)
            self.assertEqual(failure["published_formal_fits"], 0)
            self.assertEqual(failure["failed_or_unconfirmed_started"], 0)
            with self.assertRaisesRegex(ValueError, "NO_RESUME"):
                run.pipeline(state.sha)

    def test_zero_exit_with_wrong_done_cannot_count_or_publish(self):
        with workspace(), mock_pipeline(bad_done_first=True) as state:
            with self.assertRaisesRegex(ValueError, "DONE_RECEIPT_OR_CHECKPOINT"):
                run.pipeline(state.sha)
            self.assertEqual(len(state.launched), 1)
            self.assertFalse(state.publications)
            self.assertFalse(state.finalized)
            self.assertEqual(run.read(run.PRIVATE / "PIPELINE_FAILED.json")["completed_formal_fits"], 0)

    def test_missing_or_consumed_permit_rejects_before_feature_decode(self):
        with workspace():
            unit, lock_sha = units()[0], "1" * 64
            data = SimpleNamespace(load_qualified_feature_packs=MagicMock())
            with patch.object(run, "checked_formal", return_value=({"units": [unit]}, lock_sha)), \
                 patch.object(run, "verified_formal_gate", return_value={"commit": "2" * 40}), \
                 patch.object(run, "_data", return_value=data):
                with self.assertRaises(FileNotFoundError): run.worker(unit["unit_id"], lock_sha)
                paths = run.unit_paths(unit)
                run.write(paths["permit"], {"unit_id": unit["unit_id"], "protocol_lock_sha256": lock_sha,
                    "published_code_commit": "2" * 40})
                run.write(run.PRIVATE / "PIPELINE_CLAIM.json", {"protocol_lock_sha256": lock_sha,
                    "published_code_commit": "2" * 40})
                run.write(paths["consumed"], {"synthetic": "already consumed"})
                with self.assertRaises(FileExistsError): run.worker(unit["unit_id"], lock_sha)
                data.load_qualified_feature_packs.assert_not_called()

    def test_qualification_never_decodes_before_verified_read_publication(self):
        with workspace():
            data = SimpleNamespace(qualify=MagicMock())
            with patch.object(run, "checked_read", return_value={"source_code_sha256": {}}), \
                 patch.object(run, "_data", return_value=data), \
                 patch.object(run, "verify_publication", side_effect=ValueError("remote not verified")):
                with self.assertRaisesRegex(ValueError, "remote not verified"): run.qualify()
                data.qualify.assert_not_called()

    def test_public_guard_and_path_reject_private_payloads_and_cross_stage_paths(self):
        synthetic_absolute = "Q" + ":" + "/private/synthetic.pt"
        for payload in ({"safe": object()}, {"ids": ["synthetic"]}, {"H": [[0.]]},
                        {"safe": synthetic_absolute}, {"safe": "ghp_" + "x" * 25}):
            with self.subTest(payload_type=type(payload).__name__):
                with self.assertRaises(ValueError): run.public_guard(payload)
        with workspace():
            with self.assertRaisesRegex(ValueError, "ALLOWLIST"):
                run.safe_public_file("src/models/autonomous_capacity_baselines/model.py")
            with self.assertRaisesRegex(ValueError, "SAFE_RELATIVE"):
                run.inside(run.PRIVATE, "../other/data.npz")

    def test_exact_publication_mock_checks_parent_blobs_remote_and_no_force(self):
        with workspace():
            name = f"report/{run.STAGE}/SYNTHETIC_REPORT.md"
            path = run.ROOT / name
            path.parent.mkdir(parents=True)
            path.write_bytes(b"synthetic aggregate only\n")
            state = {"head": "a" * 40, "remote": "a" * 40, "staged": [], "calls": []}
            def git(*args):
                state["calls"].append(args)
                if args[:2] == ("branch", "--show-current"): return run.BRANCH.encode()
                if args[:2] == ("rev-parse", "HEAD"): return state["head"].encode()
                if args[0] == "ls-remote": return (state["remote"] + "\trefs/heads/" + run.BRANCH).encode()
                if args[:3] == ("diff", "--cached", "--name-only"): return "\n".join(state["staged"]).encode()
                if args[:2] == ("diff", "--name-only"): return b""
                if args[0] == "add":
                    self.assertEqual(args, ("add", "--", name));state["staged"] = [name];return b""
                if args[0] == "show": return path.read_bytes()
                if args[0] == "commit": state["head"] = "b" * 40;return b""
                if args[0] == "rev-list": return ("b" * 40 + " " + "a" * 40).encode()
                if args[0] == "diff-tree": return name.encode()
                if args[0] == "push":
                    self.assertNotIn("--force", args);state["remote"] = state["head"];return b""
                raise AssertionError("Unexpected fake Git operation")
            receipt = run.PRIVATE / "publication/synthetic.json"
            with patch.object(run, "git", side_effect=git):
                value = run.publish([name], receipt, "synthetic exact publication")
                self.assertEqual(value["commit"], "b" * 40)
                self.assertEqual(value["remote_ref_sha"], value["commit"])
                self.assertEqual(value["files"][0]["sha256"], run.sha(path))
                with self.assertRaisesRegex(ValueError, "NO_RETRY"):
                    run.publish([name], receipt, "must not retry")


if __name__ == "__main__":
    unittest.main()
