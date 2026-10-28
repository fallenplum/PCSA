"""Necessary same-feature and recovery risks, using synthetic inputs only."""
import numpy as np
import pytest
import torch

from src.models.causal_delta_bridge.model import state_hash
from scripts.train_zero_column_repair.model import ARMS, build


@pytest.fixture(autouse=True)
def single_cpu_thread_for_small_synthetic_models():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_paired_graph_initialization_and_exact_anchor_start():
    identities = []
    x = torch.linspace(-2, 2, 3 * 882).reshape(3, 882)
    anchor = torch.tensor([.8, 1., -1.])
    for arm in ARMS:
        model, identity = build(arm, 42)
        model.eval()
        assert identity["registered_parameters"] == identity["forward_active_parameters"] == 68992
        assert torch.count_nonzero(model.output.weight) == torch.count_nonzero(model.output.bias) == 0
        own = x.clone()
        if arm.endswith("-NM"):
            own[:, 520:880] = 0
        with torch.no_grad():
            out, _ = model(own, anchor)
        assert torch.equal(out, anchor[:, None].expand(-1, 128))
        identities.append(identity)
    assert identities[0] == identities[1]
    before_state, before_parameters = state_hash(model), state_hash(dict(model.named_parameters()))
    model.query_cycles[0] += 1
    assert state_hash(model) != before_state
    assert state_hash(dict(model.named_parameters())) == before_parameters


def test_graph_and_initialization_are_historical_byte_identical():
    from scripts.raw_signal_strong_baseline.model import build as historical_build
    for arm in ARMS:
        for seed in (42, 3407):
            old, old_identity = historical_build(arm, seed)
            guarded, guarded_identity = build(arm, seed)
            assert old_identity == guarded_identity
            assert state_hash(old) == state_hash(guarded)
            assert list(old.state_dict()) == list(guarded.state_dict())
            assert not any("guard" in name for name in guarded.state_dict())


def test_zero_output_initialization_unlocks_hidden_gradient_then_raw_affects_output():
    # This is a synthetic mechanism test, not a data-backed optimization smoke.
    model, _ = build("Summary-MLP-AM", 42)
    model.train()
    x = torch.linspace(-2, 2, 4 * 882).reshape(4, 882)
    anchor = torch.zeros(4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    out, _ = model(x, anchor)
    out.sub(.5).square().mean().backward()
    assert torch.count_nonzero(model.output.weight.grad)
    assert not torch.count_nonzero(model.hidden[0].weight.grad)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    out, _ = model(x, anchor)
    out.sub(.5).square().mean().backward()
    assert torch.count_nonzero(model.hidden[0].weight.grad)
    model.eval()
    altered = x.clone()
    altered[:, 520:880] = 0
    with torch.no_grad():
        original, _ = model(x, anchor)
        zeroed, _ = model(altered, anchor)
    assert not torch.equal(original, zeroed)


def test_nm_rejects_raw_values_and_transport_does_not_modify_shared_features():
    from scripts.train_zero_column_repair import train
    pack = {"features": np.arange(2 * 882, dtype=np.float64).reshape(2, 882),
            "anchor": np.asarray([1., 2.], np.float32), "guard_zero_columns": np.asarray([], np.int64)}
    original = pack["features"].copy()
    x, _ = train.to_device(pack, slice(None), torch.device("cpu"), "Summary-MLP-NM")
    assert not x[:, 520:880].count_nonzero()
    np.testing.assert_array_equal(x[:, :520], original[:, :520].astype(np.float32))
    np.testing.assert_array_equal(x[:, 880:], original[:, 880:].astype(np.float32))
    np.testing.assert_array_equal(pack["features"], original)
    model, _ = build("Summary-MLP-NM", 42)
    with pytest.raises(ValueError, match="NONZERO_RAW"):
        model(torch.ones(2, 882), torch.zeros(2))


def test_guard_is_assignment_before_fp32_and_nm_mask_without_mutating_cache():
    from scripts.train_zero_column_repair import train
    features = np.arange(2 * 882, dtype=np.float64).reshape(2, 882)
    features[:, 20] = np.asarray([1e100, -1e100])
    old = features.copy()
    pack = {"features": features, "anchor": np.asarray([1., 2.], np.float32),
        "guard_zero_columns": np.asarray([20, 555, 881], np.int64)}
    for arm in ARMS:
        x, anchor = train.to_device(pack, slice(None), torch.device("cpu"), arm)
        expected = old.copy()
        expected[:, pack["guard_zero_columns"]] = 0
        expected = expected.astype(np.float32)
        if arm.endswith("-NM"):
            expected[:, 520:880] = 0
        np.testing.assert_array_equal(x.numpy(), expected)
        np.testing.assert_array_equal(anchor.numpy(), pack["anchor"])
        np.testing.assert_array_equal(features, old)
        assert torch.isfinite(x).all()
    features[0, 20] = np.nan
    with pytest.raises(ValueError, match="NONFINITE_ORIGINAL"):
        train.to_device(pack, slice(None), torch.device("cpu"), ARMS[1])


def test_checkpoint_retries_replace_only_and_preserves_rng(tmp_path, monkeypatch):
    from scripts.train_zero_column_repair import train
    path = tmp_path / "state.pt"
    original_replace = type(path).replace
    original_save = torch.save
    calls = {"save": 0, "replace": 0, "sleep": 0}

    def saving(*args, **kwargs):
        calls["save"] += 1
        return original_save(*args, **kwargs)

    def replacing(self, other):
        calls["replace"] += 1
        if calls["replace"] < 3:
            raise PermissionError("synthetic Windows reader")
        return original_replace(self, other)

    monkeypatch.setattr(torch, "save", saving)
    monkeypatch.setattr(type(path), "replace", replacing)
    monkeypatch.setattr(train.time, "sleep", lambda delay: calls.__setitem__("sleep", calls["sleep"] + 1))
    before = torch.get_rng_state().clone()
    train.save_checkpoint(path, {"weight": torch.ones(2)})
    assert torch.equal(before, torch.get_rng_state())
    assert calls == {"save": 1, "replace": 3, "sleep": 2}
    assert torch.equal(torch.load(path, weights_only=False)["weight"], torch.ones(2))


def test_budget_does_not_reset_abandoned_cost_or_overflow_recovery_pool(tmp_path):
    from scripts.train_zero_column_repair.train import UpdateBudget
    budget = UpdateBudget(tmp_path / "updates.jsonl", "frozen", ["one"])
    assert budget.identity["max_effective_updates"] == 800
    assert budget.identity["max_actual_updates"] == 1000
    a, _ = budget.reserve("one", 1)
    budget.settle(a, True)
    lost, _ = budget.reserve("one", 2)
    skip, _ = budget.reserve("one", 2)
    budget.settle(skip, False)
    restored = UpdateBudget(tmp_path / "updates.jsonl", "frozen", ["one"])
    restored.reconcile("one", {"pending_budget_token": a, "pending_budget_successful": True})
    assert restored.reservations[lost]["outcome"] == "ABANDONED"
    assert restored.unit_counts("one") == {"attempted": 3, "successful": 1, "amp_skipped": 1,
        "uncertain_or_abandoned": 1, "charged_updates": 2}
    restored._charged_updates = 1000
    token, reason = restored.reserve("one", 2)
    assert token is None and reason == "GLOBAL_ACTUAL_UPDATE_LIMIT"


@pytest.mark.parametrize("count,effective,actual", ((0, 0, 200), (4, 3200, 3400), (8, 6400, 6600)))
def test_dynamic_budget_counts_only_rebuilt_configurations(tmp_path, count, effective, actual):
    from scripts.train_zero_column_repair.train import UpdateBudget
    budget = UpdateBudget(tmp_path / "updates.jsonl", "frozen", [str(i) for i in range(count)])
    assert budget.identity["max_effective_updates"] == effective
    assert budget.identity["max_actual_updates"] == actual
    with pytest.raises(RuntimeError, match="MATRIX_LIMIT"):
        UpdateBudget(tmp_path / "bad.jsonl", "frozen", [str(i) for i in range(9)])


@pytest.mark.parametrize("interruption_step", (1, 25))
def test_synthetic_mid_epoch_resume_including_due_validation(tmp_path, monkeypatch, interruption_step):
    from scripts.train_zero_column_repair import common as c, data, train

    class ScalarModel(torch.nn.Module):
        arm = "Summary-MLP-AM"
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
        def forward(self, features, anchor):
            value = torch.nn.functional.dropout(features[:, :1], p=.2, training=self.training)
            return (self.weight + .01 * value + anchor[:, None]).expand(-1, 128), {}

    def synthetic_build(arm, seed, device="cpu"):
        torch.manual_seed(seed)
        model = ScalarModel().to(device)
        return model, {"initial_state_sha256": state_hash(model),
                       "shared_initial_sha256": state_hash(dict(model.named_parameters()))}

    def pack(n, prefix):
        x = np.zeros((n, 882), np.float64)
        x[:, 0] = np.arange(n) / max(n, 1)
        mask = np.ones((n, 5000), bool)
        mask[:, :100] = False
        return {"features": x, "anchor": np.zeros(n, np.float32), "guard_zero_columns": np.asarray([], np.int64),
            "ids": np.asarray([prefix + str(i) for i in range(n)]),
            "sources": np.repeat("source", n), "split_groups": np.repeat("group", n),
            "target_encoded": np.ones((n, 5000), np.float32), "target_mask": mask}

    packs = {"train": pack(65, "train"), "val": pack(2, "val")}
    monkeypatch.setattr(data, "load_pack", lambda split, role: packs[role])
    monkeypatch.setattr(train, "build", synthetic_build)
    _, hashes = synthetic_build("Summary-MLP-AM", 42)
    unit = {"unit_id": "synthetic", "split": "G1", "arm": "Summary-MLP-AM", "seed": 42, **hashes}
    lock = {"device": "cpu", "units": [unit]}
    lock_path = tmp_path / "lock.json"
    c.write(lock_path, lock)
    monkeypatch.setattr(c, "LOCK", lock_path)

    class LimitedBudget(train.UpdateBudget):
        def reserve(self, unit_id, next_update):
            if self.unit_counts(unit_id)["successful"] >= interruption_step + 1:
                return None, "GLOBAL_ACTUAL_UPDATE_LIMIT"
            return super().reserve(unit_id, next_update)

    class InterruptedBudget(LimitedBudget):
        def settle(self, token, successful):
            super().settle(token, successful)
            if self.unit_counts("synthetic")["successful"] == interruption_step:
                raise KeyboardInterrupt("synthetic durable interruption")

    states = []
    for name, interrupted in (("resumed", True), ("uninterrupted", False)):
        folder = tmp_path / name
        monkeypatch.setattr(c, "PRIVATE", folder)
        journal = folder / "updates.jsonl"
        if interrupted:
            with pytest.raises(KeyboardInterrupt):
                train.fit(unit, lock, budget=InterruptedBudget(journal, c.sha(lock_path), ["synthetic"]))
        result = train.fit(unit, lock, budget=LimitedBudget(journal, c.sha(lock_path), ["synthetic"]))
        assert result["effective_successful_updates"] == result["physical_step_attempts"] == interruption_step + 1
        assert result["validation_checkpoints_complete"]
        assert len(result["validation_checkpoints"]) == (2 if interruption_step == 25 else 1)
        for point in result["validation_checkpoints"]:
            checkpoint = torch.load(c.authenticated(folder, point), weights_only=False)
            assert checkpoint["successful_updates"] == point["step"]
            train._validate_state(checkpoint, train._identity(unit, c.sha(lock_path)))
        states.append(torch.load(folder / "runs/synthetic/last.pt", weights_only=False))
    for key in ("model_state_sha256", "optimizer_state_sha256", "rng_state_sha256", "validation_history",
                "batch_order", "next_batch_offset"):
        if isinstance(states[0][key], np.ndarray):
            np.testing.assert_array_equal(states[0][key], states[1][key])
        else:
            assert states[0][key] == states[1][key]
