"""Synthetic files, fake Git/processes and no optimizer updates or real labels."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts.hcr_v1 import pipeline, train


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def units():
    return [{"unit_id": f"{fold}__{arm}__seed{seed}", "fold": fold, "arm": arm, "seed": seed,
             "output": f"outputs/hcr_v1/P2/{fold}__{arm}__seed{seed}"}
            for fold in train.FOLDS for arm in train.ARMS for seed in train.SEEDS]


def context(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "PRIVATE", tmp_path / "outputs/hcr_v1/P2")
    monkeypatch.setattr(pipeline, "PUBLIC", tmp_path / "results/hcr_v1/P2")
    lock_path = tmp_path / pipeline.LOCK_RELATIVE
    names = set(train.REQUIRED_SOURCE_FILES) | {
        "scripts/hcr_v1/pipeline.py", "scripts/hcr_v1/frozen_diagnostics.py",
        "scripts/hcr_v1/finalize.py", "scripts/hcr_v1/prepare_formal.py",
        "scripts/hcr_v1/analysis.py"}
    for name in names:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# synthetic frozen source\n", encoding="utf-8")
    lock = {"status": "FROZEN_HCR_P2_SOURCE_ONLY", "base_sha": train.BASE_SHA,
            "max_formal_fits": 20, "source_only": True, "outer_allowed": False,
            "p1_status": "PASS", "units": units(),
            "runtime": asdict(train.TrainingOptions(microbatch=32)),
            "source_sha256": {name: pipeline.sha(tmp_path / name) for name in names}}
    write_json(lock_path, lock)
    return lock_path, lock


class FakeGit:
    """Byte-level staged/commit/ref mock, never invokes an actual git command."""
    def __init__(self, root):
        self.root = root
        self.calls = []
        self.head = self.remote = "a" * 40
        self.staged = set()
        self.committed = set()
        self.tracked_changes = set()
        self.extra_staged = set()
        self.index_body = None
        self.push_changes_remote = True

    def __call__(self, *args):
        self.calls.append(args)
        if args == ("branch", "--show-current"):
            return (pipeline.BRANCH + "\n").encode()
        if args == ("rev-parse", "HEAD"):
            return (self.head + "\n").encode()
        if args[0] == "ls-remote":
            return f"{self.remote}\trefs/heads/{pipeline.BRANCH}\n".encode()
        if args == ("diff", "--cached", "--name-only"):
            return ("\n".join(sorted(self.staged)) + ("\n" if self.staged else "")).encode()
        if args == ("diff", "--name-only"):
            return ("\n".join(sorted(self.tracked_changes)) + ("\n" if self.tracked_changes else "")).encode()
        if args[:2] == ("add", "--"):
            self.staged = set(args[2:]) | self.extra_staged
            return b""
        if args[0] == "show":
            ref, relative = args[1].split(":", 1)
            if not ref and self.index_body is not None:
                return self.index_body
            return (self.root / relative).read_bytes()
        if args[:2] == ("commit", "-m"):
            self.committed = set(self.staged)
            self.staged.clear()
            self.head = "b" * 40
            return b"synthetic commit\n"
        if args[0] == "diff-tree":
            return ("\n".join(sorted(self.committed)) + "\n").encode()
        if args[0] == "push":
            assert args == ("push", pipeline.REMOTE, "HEAD:refs/heads/" + pipeline.BRANCH)
            if self.push_changes_remote:
                self.remote = self.head
            return b"synthetic push\n"
        if args[0] == "merge-base":
            return b""
        raise AssertionError(f"Unexpected fake Git command: {args!r}")


def test_publisher_exact_stage_commit_bytes_and_remote_ref(tmp_path, monkeypatch):
    context(tmp_path, monkeypatch)
    fake = FakeGit(tmp_path)
    monkeypatch.setattr(pipeline, "git", fake)
    relative = "scripts/hcr_v1/synthetic_public.py"
    (tmp_path / relative).write_text("VALUE = 1\n", encoding="utf-8")
    receipt_path = pipeline.PRIVATE / "publication/safe.json"
    receipt = pipeline.publish([relative], receipt_path=receipt_path, message="synthetic")
    assert receipt["commit"] == receipt["remote_ref_sha"] == fake.remote == "b" * 40
    assert [item["path"] for item in receipt["files"]] == [relative]
    assert fake.committed == {relative}
    assert json.loads(receipt_path.read_text())["status"] == "PUSHED_REMOTE_SHA_AND_EXACT_PHASE_BLOBS_VERIFIED"
    assert ("add", "--", relative) in fake.calls


@pytest.mark.parametrize("relative", [
    "results/hcr_v1/../../outputs/hcr_v1/private.json",
    "scripts/hcr_v1/../../outputs/hcr_v1/private.py",
    "../outside.json", "results/hcr_v1//secret.json", "./results/hcr_v1/secret.json",
])
def test_private_traversal_is_rejected_before_any_git_or_staging(tmp_path, monkeypatch, relative):
    context(tmp_path, monkeypatch)
    private = tmp_path / "outputs/hcr_v1/private.json"
    write_json(private, {"private": "synthetic"})
    p = tmp_path / "outputs/hcr_v1/private.py"
    p.write_text("PRIVATE = 1", encoding="utf-8")
    calls = []
    def forbidden(*args):
        calls.append(args)
        raise AssertionError("Path guard must precede every Git call")
    monkeypatch.setattr(pipeline, "git", forbidden)
    with pytest.raises(ValueError):
        pipeline.publish([relative], receipt_path=pipeline.PRIVATE / "publication/path.json", message="synthetic")
    assert not calls


def test_symlink_to_private_content_is_rejected_before_staging(tmp_path, monkeypatch):
    context(tmp_path, monkeypatch)
    private = tmp_path / "outputs/hcr_v1/private.json"
    write_json(private, {"private": "synthetic"})
    link = tmp_path / "results/hcr_v1/link.json"
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(private)
    except OSError:
        pytest.skip("Platform does not permit synthetic symlink creation")
    def forbidden(*args):
        raise AssertionError("Symlink escape must not reach Git")
    monkeypatch.setattr(pipeline, "git", forbidden)
    with pytest.raises(ValueError):
        pipeline.publish(["results/hcr_v1/link.json"], receipt_path=pipeline.PRIVATE / "publication/link.json", message="synthetic")


@pytest.mark.parametrize("kind", ["private_json", "private_csv", "token", "posix", "windows"])
def test_private_content_fails_before_git_and_https_remains_legal(tmp_path, monkeypatch, kind):
    context(tmp_path, monkeypatch)
    relative = "results/hcr_v1/synthetic.json"
    if kind == "private_json":
        body = json.dumps({"nested": [{"battery_id": "synthetic_private", "target_native": [0.9]}]})
    elif kind == "private_csv":
        relative = "results/hcr_v1/synthetic.csv"
        body = "battery_id,target_native,mask\nsynthetic_private,0.9,1\n"
    elif kind == "token":
        body = json.dumps({"note": "ghp_" + "x" * 36})
    elif kind == "posix":
        body = json.dumps({"note": "/" + "home" + "/private/source.npy"})
    else:
        body = json.dumps({"note": "Z" + ":/" + "private/source.npy"})
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    def forbidden(*args):
        raise AssertionError("Private content must not reach Git")
    monkeypatch.setattr(pipeline, "git", forbidden)
    with pytest.raises(ValueError):
        pipeline.publish([relative], receipt_path=pipeline.PRIVATE / "publication/private.json", message="synthetic")
    path = tmp_path / "research/hcr_v1/SAFE.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("Primary source: https://example.org/paper\n", encoding="utf-8")
    fake = FakeGit(tmp_path)
    monkeypatch.setattr(pipeline, "git", fake)
    assert pipeline.publish(["research/hcr_v1/SAFE.md"], receipt_path=pipeline.PRIVATE / "publication/url.json",
                            message="synthetic")["remote_ref_sha"] == "b" * 40


@pytest.mark.parametrize("mutation,expected", [
    ("preexisting_stage", "STAGED_CHANGES"), ("unrelated_tracked", "UNRELATED_TRACKED"),
    ("extra_after_add", "STAGED_PATH_SET"), ("wrong_index_bytes", "INDEX_BYTES"),
    ("remote_not_updated", "REMOTE_SHA"),
])
def test_publisher_stops_on_index_or_remote_inconsistency(tmp_path, monkeypatch, mutation, expected):
    context(tmp_path, monkeypatch)
    relative = "scripts/hcr_v1/synthetic_public.py"
    (tmp_path / relative).write_text("VALUE = 1\n", encoding="utf-8")
    fake = FakeGit(tmp_path)
    if mutation == "preexisting_stage": fake.staged = {"unrelated.txt"}
    if mutation == "unrelated_tracked": fake.tracked_changes = {"unrelated.txt"}
    if mutation == "extra_after_add": fake.extra_staged = {"unrelated.txt"}
    if mutation == "wrong_index_bytes": fake.index_body = b"DIFFERENT = 1\n"
    if mutation == "remote_not_updated": fake.push_changes_remote = False
    monkeypatch.setattr(pipeline, "git", fake)
    receipt_path = pipeline.PRIVATE / "publication/inconsistent.json"
    with pytest.raises(ValueError, match=expected):
        pipeline.publish([relative], receipt_path=receipt_path, message="synthetic")
    assert not receipt_path.exists()
    if mutation != "remote_not_updated":
        assert not any(call[0] in ("commit", "push") for call in fake.calls)


@pytest.mark.parametrize("mutation", ["p1", "outer", "matrix", "unsafe_id", "public_output", "missing_sources"])
def test_driver_lock_rejects_unsafe_matrix_paths_and_unbound_code(tmp_path, monkeypatch, mutation):
    lock_path, lock = context(tmp_path, monkeypatch)
    if mutation == "p1": lock["p1_status"] = "NOT_RUN"
    if mutation == "outer": lock["outer_allowed"] = True
    if mutation == "matrix":
        lock["units"][1].update({key: lock["units"][0][key] for key in ("fold", "arm", "seed")})
    if mutation == "unsafe_id": lock["units"][0]["unit_id"] = "../../outside"
    if mutation == "public_output": lock["units"][0]["output"] = "results/hcr_v1/private"
    if mutation == "missing_sources": lock["source_sha256"] = {}
    write_json(lock_path, lock)
    with pytest.raises(ValueError):
        pipeline.checked_lock(lock_path)


def worker_context(tmp_path, monkeypatch):
    lock_path, lock = context(tmp_path, monkeypatch)
    lock_hash = pipeline.sha(lock_path)
    monkeypatch.setattr(pipeline, "checked_lock", lambda path: (lock, lock_hash))
    unit = lock["units"][0]
    permit = {"unit_id": unit["unit_id"], "protocol_lock_sha256": lock_hash,
              "published_code_commit": "a" * 40}
    calls = {"load": 0, "fit": 0}
    def load(*args, **kwargs):
        calls["load"] += 1
        return "synthetic_arrays", "synthetic_roles"
    def fit(*args, **kwargs):
        calls["fit"] += 1
        return {"synthetic": "fit not performed"}
    monkeypatch.setitem(sys.modules, "scripts.hcr_v1.prepare_formal", SimpleNamespace(load_prepared_fold=load))
    monkeypatch.setattr(pipeline, "fit_unit", fit)
    fake = FakeGit(tmp_path)
    monkeypatch.setattr(pipeline, "git", fake)
    return lock_path, lock, unit, permit, calls, fake


def test_worker_requires_permit_and_driver_publication_before_source_load(tmp_path, monkeypatch):
    lock_path, lock, unit, permit, calls, fake = worker_context(tmp_path, monkeypatch)
    with pytest.raises((FileNotFoundError, ValueError)):
        pipeline.run_worker(lock_path, unit["unit_id"])
    assert calls == {"load": 0, "fit": 0}
    write_json(pipeline.PRIVATE / "permits" / (unit["unit_id"] + ".json"), permit)
    write_json(pipeline.PRIVATE / "PIPELINE_CLAIM.json", {"protocol_lock_sha256": permit["protocol_lock_sha256"],
               "published_code_commit": "b" * 40})
    with pytest.raises(ValueError, match="PUBLICATION_IDENTITY"):
        pipeline.run_worker(lock_path, unit["unit_id"])
    assert calls == {"load": 0, "fit": 0}


def test_worker_consumes_permit_once_and_cannot_retry_before_or_after_fit(tmp_path, monkeypatch):
    lock_path, lock, unit, permit, calls, fake = worker_context(tmp_path, monkeypatch)
    write_json(pipeline.PRIVATE / "permits" / (unit["unit_id"] + ".json"), permit)
    write_json(pipeline.PRIVATE / "PIPELINE_CLAIM.json", {"protocol_lock_sha256": permit["protocol_lock_sha256"],
               "published_code_commit": permit["published_code_commit"]})
    assert pipeline.run_worker(lock_path, unit["unit_id"])["synthetic"] == "fit not performed"
    assert calls == {"load": 1, "fit": 1}
    assert (pipeline.PRIVATE / "permits" / (unit["unit_id"] + ".consumed.json")).exists()
    with pytest.raises((FileExistsError, ValueError)):
        pipeline.run_worker(lock_path, unit["unit_id"])
    assert calls == {"load": 1, "fit": 1}


def complete_files(root, unit, lock_hash):
    directory = root / unit["output"]
    directory.mkdir(parents=True, exist_ok=False)
    # Deliberately not a torch archive: only an opaque synthetic hash fixture.
    (directory / "selected_checkpoint.pt").write_bytes(b"synthetic opaque checkpoint identity; not executable")
    write_json(directory / "history.json", [{"epoch": 1}])
    manifest = {"status": pipeline.COMPLETE, "unit": unit, "protocol_lock_sha256": lock_hash,
        "outer_evaluated": False, "K100_gate_evaluated": False, "checkpoint_restore_matches_selection": True,
        "counters": {"successful_optimizer_updates": 1, "actual_optimizer_step_calls_completed": 1},
        "completed_epochs": 1, "best_epoch": 1, "early_stopped": False,
        "selection_all_K": {"mape_percent": 10}, "parameters": 2,
        "flops_estimate": {"status": "synthetic"}, "runtime": {"microbatch": 32},
        "initial_state_hash": "i" * 64, "common_history_initial_state_hash": "h" * 64,
        "sample_order_hash": "s" * 64, "walltime_seconds": 1., "peak_allocated_bytes": 0,
        "peak_reserved_bytes": 0, "selected_checkpoint_sha256": pipeline.sha(directory / "selected_checkpoint.pt")}
    write_json(directory / "run_manifest.json", manifest)
    write_json(directory / "DONE.json", {"status": pipeline.COMPLETE, "unit_id": unit["unit_id"],
        "protocol_lock_sha256": lock_hash, "manifest_sha256": pipeline.sha(directory / "run_manifest.json"),
        "history_sha256": pipeline.sha(directory / "history.json"),
        "checkpoint_sha256": pipeline.sha(directory / "selected_checkpoint.pt")})
    return manifest


@pytest.mark.parametrize("mutation", ["nonzero_exit", "failed_marker", "changed_checkpoint"])
def test_done_alone_never_overrides_failed_process_or_changed_artifacts(tmp_path, monkeypatch, mutation):
    lock_path, lock = context(tmp_path, monkeypatch)
    unit, lock_hash = lock["units"][0], pipeline.sha(lock_path)
    complete_files(tmp_path, unit, lock_hash)
    directory = tmp_path / unit["output"]
    receipt = {"status": "COMPLETED_EXTERNAL_PROCESS", "returncode": 0, "unit_id": unit["unit_id"],
               "output": unit["output"], "protocol_lock_sha256": lock_hash,
               "done_sha256": pipeline.sha(directory / "DONE.json")}
    if mutation == "nonzero_exit": receipt["returncode"] = 7
    if mutation == "failed_marker": write_json(directory / "FAILED.json", {"synthetic": True})
    if mutation == "changed_checkpoint": (directory / "selected_checkpoint.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        pipeline.verify_completed(unit, receipt, lock_hash)


@pytest.mark.parametrize("first_returncode", [0, 7])
def test_driver_20_exit_zero_barrier_or_immediate_stop_without_retry(tmp_path, monkeypatch, first_returncode):
    lock_path, lock = context(tmp_path, monkeypatch)
    lock_hash = pipeline.sha(lock_path)
    monkeypatch.setattr(pipeline, "checked_lock", lambda path: (lock, lock_hash))
    monkeypatch.setattr(pipeline, "verify_published_lock", lambda path: "a" * 40)
    launched, published, finalized = [], [], []
    def process(command, **kwargs):
        assert command[:3] == [sys.executable, "-m", "scripts.hcr_v1.pipeline"]
        unit_id = command[command.index("--unit") + 1]
        unit = next(item for item in lock["units"] if item["unit_id"] == unit_id)
        launched.append(unit_id)
        complete_files(tmp_path, unit, lock_hash)
        return SimpleNamespace(returncode=first_returncode if len(launched) == 1 else 0)
    monkeypatch.setattr(pipeline.subprocess, "run", process)
    def publish(paths, **kwargs):
        published.append(list(paths))
        return {"status": "synthetic_publication_only", "commit": "a" * 40}
    monkeypatch.setattr(pipeline, "publish", publish)
    def finalize(root, path, *, receipts, folds):
        finalized.append(True)
        assert len(receipts) == 20 and all(r["returncode"] == 0 for r in receipts.values())
        assert ["results/hcr_v1/P2/TRAINING_COMPLETION.json"] in published
        assert len(launched) == 20
        write_json(tmp_path / "results/hcr_v1/P2/RESULTS.json", {"status": "synthetic"})
        return {"public_paths": ["results/hcr_v1/P2/RESULTS.json"]}
    monkeypatch.setitem(sys.modules, "scripts.hcr_v1.finalize", SimpleNamespace(finalize=finalize))
    write_json(tmp_path / "outputs/hcr_v1/P2_PREPARATION/finalization_folds.json", {"synthetic": "no labels"})
    if first_returncode:
        with pytest.raises(ValueError, match="SUCCESSFUL_PROCESS"):
            pipeline.run_pipeline(lock_path)
        assert len(launched) == 1 and not finalized and not published
        assert not (pipeline.PUBLIC / "TRAINING_COMPLETION.json").exists()
        assert (pipeline.PRIVATE / "PIPELINE_FAILED.json").exists()
    else:
        pipeline.run_pipeline(lock_path)
        assert len(launched) == 20 and len(finalized) == 1 and len(published) == 22
        assert json.loads((pipeline.PRIVATE / "PIPELINE_DONE.json").read_text())["completed"] == 20
    before = len(launched)
    with pytest.raises((FileExistsError, ValueError)):
        pipeline.run_pipeline(lock_path)
    assert len(launched) == before


def test_state_hash_binds_active_initial_values_but_not_mode_flag():
    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.intra_embed = torch.nn.Linear(2, 2)
            self.head = torch.nn.Linear(2, 1)
            self.mode = "static"
    first = FakeModel()
    second = deepcopy(first)
    second.mode = "dynamic"
    assert train.state_fingerprint(first) == train.state_fingerprint(second)
    common = train.state_fingerprint(first, common_history=True)
    with torch.no_grad(): second.head.weight.add_(1)
    assert train.state_fingerprint(first) != train.state_fingerprint(second)
    assert common == train.state_fingerprint(second, common_history=True)


def test_gradient_observation_unscales_without_mutating_gradient():
    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.blocks[0].state_projection = torch.nn.Linear(2, 1)
    model = FakeModel()
    model.blocks[0].state_projection.weight.grad = torch.tensor([[48., 64.]])
    model.blocks[0].state_projection.bias.grad = None
    original = model.blocks[0].state_projection.weight.grad.clone()
    result = train._gradient_observation(model, SimpleNamespace(get_scale=lambda: 16.))
    assert result["blocks.0.state_projection.weight"]["unscaled_l2"] == 5
    assert result["blocks.0.state_projection.weight"]["unscaled_maxabs"] == 4
    assert result["blocks.0.state_projection.bias"] is None
    torch.testing.assert_close(model.blocks[0].state_projection.weight.grad, original, rtol=0, atol=0)


def test_actual_step_observer_counts_only_completed_fake_calls_and_scaler_skips():
    class FakeOptimizer:
        def __init__(self): self.calls = 0; self.fail = False
        def step(self):
            if self.fail: raise RuntimeError("synthetic failed fake step")
            self.calls += 1
            return "fake completed"
    class FakeScaler:
        def __init__(self, skipped): self.scale = 16.; self.skipped = skipped
        def get_scale(self): return self.scale
        def step(self, optimizer):
            if not self.skipped: return optimizer.step()
        def update(self):
            if self.skipped: self.scale /= 2
    optimizer = FakeOptimizer()
    counters = {"actual_optimizer_step_calls_completed": 0}
    observation = train.observe_optimizer_steps(optimizer, counters)
    assert observation["completed"] == counters["actual_optimizer_step_calls_completed"] == 0
    assert not train._scaled_optimizer_step(FakeScaler(True), optimizer)
    assert observation["completed"] == optimizer.calls == 0
    assert train._scaled_optimizer_step(FakeScaler(False), optimizer)
    assert observation["completed"] == counters["actual_optimizer_step_calls_completed"] == optimizer.calls == 1
    optimizer.fail = True
    with pytest.raises(RuntimeError, match="synthetic failed"):
        optimizer.step()
    assert observation["completed"] == counters["actual_optimizer_step_calls_completed"] == optimizer.calls == 1
