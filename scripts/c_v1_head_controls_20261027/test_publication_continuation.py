"""Three synthetic orchestration guards; no real data, fit, Git or network."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts.c_v1_head_controls_20261027 import continue_after_publication_failure as continuation

base = continuation.base


@contextmanager
def fixture(*, fail_publication=False, fail_external=False):
    real_root = base.ROOT.resolve()
    parent = real_root / ".cache" / base.STAGE / "continuation_mock"
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.resolve().is_relative_to(real_root):
        raise ValueError("SYNTHETIC_PARENT_ESCAPE")
    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        root = Path(temporary).resolve()
        if not root.is_relative_to(parent.resolve()):
            raise ValueError("SYNTHETIC_TARGET_ESCAPE")
        with patch.multiple(base, ROOT=root, PRIVATE=root / "p", PUBLIC=root / "results" / base.STAGE):
            units = [{"unit_id": f"synthetic_unit_{i:02}", "task": "synthetic_task", "seed": 42,
                "arm": "POOL_NODES"} for i in range(24)]
            finals = [f"results/{base.STAGE}/SYNTHETIC_FINAL.json"]
            lock = {"units": units, "training_contract": {"max_epochs": 40, "patience": 10}, "final_public_paths": finals}
            for name in (continuation.SCRIPT, continuation.TEST):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic source only\n")
            old_failure = continuation.private("PIPELINE_FAILED.json")
            base.write(old_failure, {"status": "original failure retained"})
            preserved = {"PIPELINE_FAILED.json": base.sha(old_failure)}
            first_paths = base.unit_paths(units[0])
            base.write(first_paths["receipt"], {"status": "COMPLETED_EXTERNAL_PROCESS", "returncode": 0,
                "unit_id": units[0]["unit_id"], "protocol_lock_sha256": continuation.LOCK_SHA})
            plan = {"status": "FROZEN_PUBLICATION_FAILURE_ONLY_CONTINUATION", "stage": base.STAGE,
                "original_protocol_lock_sha256": continuation.LOCK_SHA,
                "original_pipeline_failure_sha256": continuation.FAILURE_SHA,
                "original_formal_publication_commit": continuation.FORMAL_COMMIT,
                "first_publication_commit": continuation.FIRST_COMMIT,
                "first_completed_unit_id": units[0]["unit_id"], "remaining_units": units[1:],
                "remaining_formal_fits": 23, "total_formal_fit_limit": 24,
                "same_training_contract": lock["training_contract"], "same_final_public_paths": finals,
                "first_fit_retrained": False, "original_worker_unchanged": True,
                "automatic_retries": 0, "inner_evaluations": 0, "outer_evaluations": 0,
                "operational_source_sha256": {n: base.sha(root / n) for n in (continuation.SCRIPT, continuation.TEST)},
                "preserved_private_sha256": preserved}
            base.write(root / continuation.PLAN, plan)
            launched, published, finalized = [], [], []
            operation_commit = "e" * 40

            def verify_completed(unit, external, lock_sha):
                base.require(type(external.get("returncode")) is int and external["returncode"] == 0,
                             "ACTUAL_SUCCESSFUL_EXTERNAL_EXIT_REQUIRED")
                return base.read(base.unit_paths(unit)["output"] / "receipt.json")

            def child(command, **kwargs):
                expected_prefix = [__import__("sys").executable, "-B", "-m", f"scripts.{base.STAGE}.run", "worker"]
                assert command[:5] == expected_prefix
                uid = command[command.index("--unit") + 1]
                assert uid != units[0]["unit_id"] and uid not in launched
                unit = next(u for u in units if u["unit_id"] == uid)
                permit = base.read(base.unit_paths(unit)["permit"])
                assert permit["published_code_commit"] == continuation.FORMAL_COMMIT
                assert permit["protocol_lock_sha256"] == continuation.LOCK_SHA
                launched.append(uid)
                base.write(base.unit_paths(unit)["output"] / "receipt.json", {"status": "COMPLETE", "unit_id": uid})
                return SimpleNamespace(returncode=7 if fail_external else 0)

            def publication(paths, receipt_path, message):
                if fail_publication:
                    raise ValueError("synthetic publication failure")
                published.append(list(paths))
                result = {"status": "PUSHED_REMOTE_SHA_AND_EXACT_BLOBS_VERIFIED", "commit": operation_commit,
                    "remote_ref_sha": operation_commit, "files": [{"path": n, "sha256": base.sha(root / n)} for n in paths]}
                base.write(receipt_path, result)
                return result

            def finalize(locked, *, private_root, public_root):
                assert locked is lock and len(launched) == 23
                assert len(published) == 24 and published[-1] == [f"results/{base.STAGE}/TRAINING_COMPLETION.json"]
                assert base.read(private_root / "publication/barrier.json")["files"][0]["path"] == published[-1][0]
                assert len(list((private_root / "receipts").glob("*.json"))) == 24
                finalized.append(True)
                base.write(root / finals[0], {"status": "synthetic aggregate"})
                return {"public_paths": finals}

            base.write(first_paths["output"] / "receipt.json", {"status": "COMPLETE", "unit_id": units[0]["unit_id"]})
            with patch.object(continuation, "operational_io", side_effect=nullcontext), \
                 patch.object(continuation, "original_state", return_value=(lock, base.read(first_paths["receipt"]), {})), \
                 patch.object(continuation, "preserved_files", return_value=preserved), \
                 patch.object(base, "verify_completed", side_effect=verify_completed), \
                 patch.object(base, "verify_publication", return_value={"commit": operation_commit}), \
                 patch.object(base, "git", return_value=operation_commit.encode()), \
                 patch.object(base, "publish", side_effect=publication), \
                 patch.object(base, "_finalizer", return_value=SimpleNamespace(finalize=finalize)), \
                 patch.object(continuation.subprocess, "run", side_effect=child):
                yield SimpleNamespace(root=root, plan=plan, lock=lock, launched=launched, published=published,
                    finalized=finalized, original_failure_sha=base.sha(old_failure))


class PublicationOnlyContinuation(unittest.TestCase):
    def test_exact_twenty_three_new_workers_then_all_twenty_four_barrier(self):
        with fixture() as state:
            done = continuation.execute()
            self.assertEqual(state.launched, [u["unit_id"] for u in state.lock["units"]][1:])
            self.assertEqual(len(state.published), 25)
            self.assertEqual(state.finalized, [True])
            self.assertEqual(done["completed"], 24)
            self.assertEqual(done["continued_formal_fits"], 23)
            self.assertEqual(base.sha(continuation.private("PIPELINE_FAILED.json")), state.original_failure_sha)
            self.assertFalse(continuation.private("PIPELINE_DONE.json").exists())
            with self.assertRaisesRegex(ValueError, "ALREADY_ATTEMPTED"):
                continuation.execute()
            self.assertEqual(len(state.launched), 23)

    def test_new_publication_or_actual_external_failure_stops_next_unit(self):
        for publication_failure in (True, False):
            with self.subTest(publication_failure=publication_failure), \
                 fixture(fail_publication=publication_failure, fail_external=not publication_failure) as state:
                with self.assertRaises(ValueError):
                    continuation.execute()
                self.assertEqual(len(state.launched), 1)
                self.assertFalse(state.finalized)
                self.assertFalse((base.PUBLIC / "TRAINING_COMPLETION.json").exists())
                self.assertEqual(base.sha(continuation.private("PIPELINE_FAILED.json")), state.original_failure_sha)
                failure = base.read(continuation.private("CONTINUATION_FAILED.json"))
                self.assertEqual(failure["completed_formal_fits"], 2 if publication_failure else 1)
                external = base.read(base.unit_paths(state.lock["units"][1])["receipt"])
                self.assertEqual(external["returncode"], 0 if publication_failure else 7)
                with self.assertRaisesRegex(ValueError, "ALREADY_ATTEMPTED"):
                    continuation.execute()

    def test_touched_suffix_or_changed_code_rejected_before_launch_and_git_stderr_retained(self):
        for touched in (True, False):
            with self.subTest(touched=touched), fixture() as state:
                if touched:
                    base.write(base.unit_paths(state.lock["units"][1])["consumed"], {"synthetic": True})
                else:
                    (state.root / continuation.SCRIPT).write_bytes(b"changed synthetic code\n")
                with self.assertRaises(ValueError):
                    continuation.execute()
                self.assertFalse(state.launched)
                self.assertFalse(continuation.private("CONTINUATION_CLAIM.json").exists())
        with fixture():
            failed = SimpleNamespace(returncode=128, stdout=b"synthetic output", stderr=b"synthetic transport detail")
            with patch.object(continuation.subprocess, "run", return_value=failed) as process:
                with self.assertRaisesRegex(ValueError, "GIT_FAILED_push_128"):
                    continuation.captured_git("push", base.REMOTE, "HEAD:refs/heads/" + base.BRANCH)
                self.assertEqual(process.call_count, 1)
            logs = list(continuation.private("continuation_git_errors").glob("*.json"))
            self.assertEqual(len(logs), 1)
            self.assertEqual(base.read(logs[0])["stderr"], "synthetic transport detail")


if __name__ == "__main__":
    unittest.main()
