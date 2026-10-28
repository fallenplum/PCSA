"""Only information-control and durable-update risks; all inputs synthetic."""
import numpy as np
import pytest
import torch

from src.models.causal_delta_bridge.model import state_hash
from src.models.condition_generalization.model import ARMS, build


def test_all_arms_share_every_parameter_and_complete_initial_state():
    hashes = []
    for arm in ARMS:
        model, identity = build(arm, 42, 7)
        assert model.metadata_projection.bias is None
        assert torch.count_nonzero(model.metadata_projection.weight) == 0
        assert identity["registered_parameters"] == 803204 + 7 * 128
        assert identity["forward_active_parameters"] == 686336 + 7 * 128
        assert identity["shared_initial_sha256"] == state_hash(dict(model.named_parameters()))
        hashes.append(identity)
    assert len({row["initial_state_sha256"] for row in hashes}) == 1
    assert len({row["shared_initial_sha256"] for row in hashes}) == 1
    before_shared = state_hash(dict(model.named_parameters()))
    before_state = state_hash(model)
    model.query_cycles[0] += 1
    assert state_hash(model) != before_state
    assert state_hash(dict(model.named_parameters())) == before_shared
    with torch.no_grad():
        model.metadata_projection.weight[0, 0] = 1
    assert state_hash(dict(model.named_parameters())) != before_shared


def test_m0_projection_zero_and_rejects_hidden_presence():
    model, _ = build("N", 42, 4)
    with torch.no_grad():
        model.metadata_projection.weight.fill_(.75)
    assert torch.equal(model.condition_embedding(torch.zeros(2, 4)), torch.zeros(2, 128))
    with pytest.raises(ValueError, match="NONZERO_METADATA_IN_M0"):
        model.condition_embedding(torch.tensor([[0., 0., 0., 1.]]))


def test_empty_legal_metadata_schema_keeps_registered_zero_interface():
    model, hashes = build("N", 42, 0)
    assert model.metadata_projection.weight.shape == (128, 0)
    assert hashes["registered_parameters"] == 803204
    assert hashes["forward_active_parameters"] == 686336
    assert torch.equal(model.condition_embedding(torch.zeros(2, 0)), torch.zeros(2, 128))


def test_metadata_is_added_only_at_supported_history_tokens():
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model, _ = build("A+M", 42, 2)
        model.eval()
        raw = torch.zeros(1, 100, 2, 3, 150)
        point_mask = torch.ones(1, 100, 2, 150, dtype=torch.bool)
        physical = torch.zeros(1, 100, 3)
        mask = torch.ones(1, 100, dtype=torch.bool)
        mask[0, 7] = False
        metadata = torch.tensor([[1., 2.]])
        with torch.no_grad():
            original = model.representations(raw, physical, mask, point_mask=point_mask, metadata=metadata)
            model.metadata_projection.weight.fill_(.25)
            changed = model.representations(raw, physical, mask, point_mask=point_mask, metadata=metadata)
        expected = torch.full((1, 100, 128), .75) * mask[:, :, None]
        torch.testing.assert_close(changed["fused"] - original["fused"], expected)
        assert torch.equal(changed["fused"][:, 7], original["fused"][:, 7])
    finally:
        torch.set_num_threads(prior_threads)


def test_budget_recovery_never_erases_cost_and_attempts(tmp_path):
    from scripts.condition_generalization.train import UpdateBudget
    path = tmp_path / "updates.jsonl"
    budget = UpdateBudget(path, "frozen", ["unit"])
    token, _ = budget.reserve("unit", 1)
    budget.settle(token, True)
    lost, _ = budget.reserve("unit", 2)
    skipped, _ = budget.reserve("unit", 2)
    budget.settle(skipped, False)
    recovered = UpdateBudget(path, "frozen", ["unit"])
    recovered.reconcile("unit", {"pending_budget_token": token, "pending_budget_successful": True})
    assert recovered.reservations[lost]["outcome"] == "ABANDONED"
    assert recovered.unit_counts("unit") == {"attempted": 3, "successful": 1, "amp_skipped": 1,
        "uncertain_or_abandoned": 1, "charged_updates": 2}
    assert recovered.charged_updates == 2
    with pytest.raises(RuntimeError, match="BUDGET_JOURNAL_IDENTITY_CHANGED"):
        UpdateBudget(path, "different-scaler-or-code", ["unit"])


def test_mid_epoch_actual_order_and_next_offset_are_preserved(tmp_path):
    from scripts.condition_generalization.train import next_batch, save_checkpoint
    generator = torch.Generator().manual_seed(42)
    state = {"batch_order": None, "next_batch_offset": 0, "epoch": 1,
        "successful_updates": 25, "last_eval_step": 25, "stale_count": 3,
        "best_validation_event_id": "event1"}
    first = next_batch(state, 79, generator).copy()
    state["next_batch_offset"] = len(first)
    path = tmp_path / "resume.pt"
    save_checkpoint(path, state)
    restored = torch.load(path, weights_only=False)
    second = next_batch(restored, 79, torch.Generator().manual_seed(999)).copy()
    np.testing.assert_array_equal(second, state["batch_order"][32:64])
    assert not set(first) & set(second)
    assert restored["last_eval_step"] == restored["successful_updates"] == 25
    assert restored["stale_count"] == 3 and restored["best_validation_event_id"] == "event1"


def test_evaluation_restores_training_mode_and_m0_zeroes_entire_vector(monkeypatch):
    from scripts.condition_generalization import train

    class SyntheticModel(torch.nn.Module):
        arm = "N"
        def forward(self, raw, physical, mask, anchor, points, metadata):
            assert not self.training
            assert torch.count_nonzero(metadata) == 0
            return torch.ones(len(raw), 128), {}

    model = SyntheticModel()
    model.train()
    pack = {key: np.ones((2, 3), np.float32) for key in train.FEATURE_KEYS}
    pack.update(ids=np.asarray(["a", "b"]), sources=np.asarray(["s", "s"]),
        split_groups=np.asarray(["g", "g"]), target_encoded=np.zeros((2, 5000)),
        target_mask=np.ones((2, 5000), dtype=bool))
    monkeypatch.setattr(train.metrics, "dense_from_queries", lambda q: q)
    monkeypatch.setattr(train.metrics, "score", lambda *a: ({"full": {"mae": 1.}}, []))
    train.evaluate_model(model, pack, torch.device("cpu"))
    assert model.training
    monkeypatch.setattr(train.metrics, "score", lambda *a: (_ for _ in ()).throw(RuntimeError("synthetic-failure")))
    with pytest.raises(RuntimeError, match="synthetic-failure"):
        train.evaluate_model(model, pack, torch.device("cpu"))
    assert model.training


@pytest.mark.parametrize("interruption_step", (1, 25))
def test_synthetic_training_mid_epoch_resume_matches_uninterrupted(tmp_path, monkeypatch, interruption_step):
    """Synthetic scalar-model resume, including a durable step with a due val."""
    from scripts.condition_generalization import common as c, data, train

    class ScalarModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = "N"
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def forward(self, raw, physical, mask, anchor, points, metadata):
            value = torch.nn.functional.dropout(raw[:, :1], p=.2, training=self.training)
            return (self.weight + .01 * value + anchor[:, None]).expand(-1, 128), {}

    def synthetic_build(arm, seed, metadata_dim, device="cpu"):
        torch.manual_seed(seed)
        model = ScalarModel().to(device)
        return model, {"initial_state_sha256": state_hash(model),
            "shared_initial_sha256": state_hash(dict(model.named_parameters()))}

    def pack(size, prefix):
        return {"RAW": np.arange(size, dtype=np.float32)[:, None] / max(size, 1),
            "physical": np.zeros((size, 1), np.float32), "soh_mask": np.ones((size, 1), bool),
            "anchor": np.zeros(size, np.float32), "point_mask": np.ones((size, 1), bool),
            "metadata": np.ones((size, 2), np.float32),
            "ids": np.asarray([prefix + str(i) for i in range(size)]),
            "sources": np.repeat("source", size), "split_groups": np.repeat("group", size),
            "target_encoded": np.ones((size, 5000), np.float32),
            "target_mask": np.ones((size, 5000), bool)}

    packs = {"train": pack(65, "train"), "val": pack(2, "val")}
    for value in packs.values():
        value["target_mask"][:, :100] = False
    monkeypatch.setattr(data, "load_pack", lambda split, role: packs[role])
    monkeypatch.setattr(train, "build", synthetic_build)
    _, hashes = synthetic_build("N", 42, 2)
    unit = {"unit_id": "synthetic", "split": "G1", "arm": "N", "seed": 42,
        "metadata_dim": 2, **hashes}
    lock = {"device": "cpu", "metadata_dim": 2, "units": [unit]}
    lock_path = tmp_path / "lock.json"
    c.write(lock_path, lock)
    monkeypatch.setattr(c, "LOCK", lock_path)

    class TwoUpdateBudget(train.UpdateBudget):
        def reserve(self, unit_id, next_update):
            if self.unit_counts(unit_id)["successful"] >= interruption_step + 1:
                return None, "GLOBAL_ACTUAL_UPDATE_LIMIT"
            return super().reserve(unit_id, next_update)

    class InterruptedBudget(TwoUpdateBudget):
        def settle(self, token, successful):
            super().settle(token, successful)
            if self.unit_counts("synthetic")["successful"] == interruption_step:
                raise KeyboardInterrupt("synthetic interruption after durable update")

    resumed_dir = tmp_path / "resumed"
    monkeypatch.setattr(c, "PRIVATE", resumed_dir)
    path = resumed_dir / "updates.jsonl"
    with pytest.raises(KeyboardInterrupt):
        train.fit(unit, lock, budget=InterruptedBudget(path, c.sha(lock_path), ["synthetic"]))
    first = torch.load(resumed_dir / "runs/synthetic/resume.pt", weights_only=False)
    assert first["successful_updates"] == interruption_step and first["next_batch_offset"] == 32
    resumed = train.fit(unit, lock, budget=TwoUpdateBudget(path, c.sha(lock_path), ["synthetic"]))
    resumed_state = torch.load(resumed_dir / "runs/synthetic/resume.pt", weights_only=False)
    assert resumed["physical_step_attempts"] == resumed["effective_successful_updates"] == interruption_step + 1
    assert resumed_state["next_batch_offset"] == 64

    uninterrupted_dir = tmp_path / "uninterrupted"
    monkeypatch.setattr(c, "PRIVATE", uninterrupted_dir)
    baseline = train.fit(unit, lock, budget=TwoUpdateBudget(uninterrupted_dir / "updates.jsonl",
                                                         c.sha(lock_path), ["synthetic"]))
    baseline_state = torch.load(uninterrupted_dir / "runs/synthetic/resume.pt", weights_only=False)
    assert baseline["physical_step_attempts"] == interruption_step + 1
    assert resumed_state["model_state_sha256"] == baseline_state["model_state_sha256"]
    assert resumed_state["optimizer_state_sha256"] == baseline_state["optimizer_state_sha256"]
    assert resumed_state["rng_state_sha256"] == baseline_state["rng_state_sha256"]
    assert resumed_state["validation_history"] == baseline_state["validation_history"]
