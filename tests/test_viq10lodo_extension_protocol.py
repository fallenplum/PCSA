"""Synthetic extension registration and combined source-seal regressions."""
import pytest

from scripts.viq10lodo_extension import common as c
from scripts.viq10lodo_extension import protocol


def test_eighty_units_keep_fixed_seed_fold_arm_interleave():
    units = protocol.registered_units()
    assert len(units) == len({unit["name"] for unit in units}) == 80
    assert [(unit["seed"], unit["fold"], unit["arm"]) for unit in units] == [
        (seed, fold, arm) for seed in c.SEEDS for fold in c.FOLDS for arm in c.ARMS]
    assert all(unit["action"] == "new_train" and unit["reuse"] is False for unit in units)
    assert c.ARMS == ("PatchTST-VIQ", "iTransformer-VIQ", "CPMLP-VIQ", "TimeMixerPP-VIQ")
    assert c.PRIVATE.is_relative_to(c.base.PRIVATE)
    assert c.STAGE != c.base.STAGE


def test_fixed_native_budgets_and_sole_main_supervision():
    configurations = protocol.configurations()
    expected = {"PatchTST-VIQ": (0.001, 32, 16), "iTransformer-VIQ": (0.001, 64, 32),
                "CPMLP-VIQ": (0.00005, 32, 16), "TimeMixerPP-VIQ": (0.001, 512, 1)}
    for arm, (learning_rate, batch, microbatch) in expected.items():
        config = configurations[arm]
        assert config["learning_rate"] == learning_rate
        assert config["effective_batch"] == batch and config["microbatch"] == microbatch
        assert config["optimizer"] == "Adam" and config["weight_decay"] == 0.0
        assert config["precision"] == "FP32" and config["scheduler"] == "constant"
        assert config["train_epochs"] == 100 and config["patience"] == config["least_epochs"] == 5
        assert config["native_auxiliary_objectives"] == config["auxiliary_cutoffs"] == []
        assert config["public_future_weight"] == config["public_anchor_weight"] == 1.0
        assert config["query_loss_scale"] == config["anchor_loss_scale"] == "native_soh"
        assert config["initial_state_eligible_for_selection"] is False


def test_registry_rejects_omission_or_reordering(monkeypatch):
    units = protocol.registered_units()
    monkeypatch.setattr(c, "read", lambda path: {"units": units})
    assert c.units() == units
    units[0], units[1] = units[1], units[0]
    with pytest.raises(RuntimeError, match="REGISTRY_CHANGED"):
        c.units()


@pytest.fixture
def synthetic_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "PUBLIC", tmp_path / "p")
    monkeypatch.setattr(c, "REPORT", tmp_path / "r")
    monkeypatch.setattr(c.base, "PUBLIC", tmp_path / "b")
    units = protocol.registered_units()
    monkeypatch.setattr(c, "units", lambda: units)
    events = []
    monkeypatch.setattr(c, "verify_lock", lambda: events.append("extension_lock"))
    monkeypatch.setattr(c, "verify_base_source_seal", lambda: events.append("old_84_and_16_seal"))
    c.write(c.REPORT / "EXPERIMENT_LOCK.json", {"synthetic_extension_lock": True})
    c.write(c.base.PUBLIC / "SOURCE_SELECTIONS_SEALED.json", {"synthetic_base_seal": True})
    audit_path = c.PUBLIC / "OLD_NATIVE_UPDATE0_SOURCE_HISTORY_AUDIT.json"
    c.write(audit_path, {"complete": True, "synthetic_only": True})
    lock_sha = c.sha(c.REPORT / "EXPERIMENT_LOCK.json")
    receipts = {}
    for unit in units:
        path = c.PUBLIC / "fits" / (unit["name"] + ".json")
        c.write(path, dict(status="COMPLETE", unit=unit, new_fit=True, selected_update=1,
                           lock_sha256=lock_sha, target_scored=False))
        receipts[unit["name"]] = c.sha(path)
    seal = dict(status=c.SOURCE_SEAL_STATUS, lock_sha256=lock_sha,
        base_lock_sha256=c.BASE_LOCK_SHA256,
        base_source_selection_seal_sha256=c.sha(c.base.PUBLIC / "SOURCE_SELECTIONS_SEALED.json"),
        base_update0_source_policy_audit_sha256=c.sha(audit_path),
        fit_receipt_sha256=receipts)
    c.write(c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json", seal)
    return units, seal, events


def test_combined_seal_checks_old_selection_before_new_receipts(synthetic_seal):
    units, seal, events = synthetic_seal
    assert c.verify_source_seal() == seal
    assert events == ["extension_lock", "old_84_and_16_seal"]
    assert len(seal["fit_receipt_sha256"]) == len(units) == 80


def test_combined_seal_refuses_any_missing_extension_unit(synthetic_seal):
    units, seal, events = synthetic_seal
    del seal["fit_receipt_sha256"][units[-1]["name"]]
    c.write(c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json", seal)
    with pytest.raises(RuntimeError, match="EIGHTY_EXTENSION"):
        c.verify_source_seal()


def test_combined_seal_refuses_changed_old_seal(synthetic_seal):
    c.write(c.base.PUBLIC / "SOURCE_SELECTIONS_SEALED.json", {"changed": True})
    with pytest.raises(RuntimeError, match="SEAL_IDENTITY_CHANGED"):
        c.verify_source_seal()


def test_combined_seal_refuses_changed_extension_fit_receipt(synthetic_seal):
    units, seal, events = synthetic_seal
    path = c.PUBLIC / "fits" / (units[0]["name"] + ".json")
    receipt = c.read(path)
    receipt["selected_update"] = 2
    c.write(path, receipt)
    with pytest.raises(RuntimeError, match="SEALED_FIT_RECEIPT_CHANGED"):
        c.verify_source_seal()


def test_combined_seal_refuses_update_zero_even_with_matching_digest(synthetic_seal):
    units, seal, events = synthetic_seal
    path = c.PUBLIC / "fits" / (units[0]["name"] + ".json")
    receipt = c.read(path)
    receipt["selected_update"] = 0
    c.write(path, receipt)
    seal["fit_receipt_sha256"][units[0]["name"]] = c.sha(path)
    c.write(c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json", seal)
    with pytest.raises(RuntimeError, match="SOURCE_SELECTION_RECEIPT_INVALID"):
        c.verify_source_seal()

def test_old_source_seal_authenticates_sixteen_reuses_without_target_files(tmp_path, monkeypatch):
    monkeypatch.setattr(c.base, "PUBLIC", tmp_path / "bp")
    monkeypatch.setattr(c.base, "REPORT", tmp_path / "br")
    c.write(c.base.REPORT / "EXPERIMENT_LOCK.json", {"synthetic_base_lock": True})
    monkeypatch.setattr(c, "BASE_LOCK_SHA256", c.sha(c.base.REPORT / "EXPERIMENT_LOCK.json"))
    reused = [dict(name="reuse_" + str(index), action="reuse") for index in range(16)]
    monkeypatch.setattr(c.base, "units", lambda: reused)
    bindings = {}
    for unit in reused:
        binding = {}
        for path_key, hash_key in (("selected_path", "selected_checkpoint_sha256"),
                                   ("source_archive", "source_archive_sha256"),
                                   ("fit_receipt_path", "fit_receipt_sha256")):
            path = tmp_path / unit["name"] / path_key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic source artifact", encoding="utf-8")
            binding[path_key], binding[hash_key] = path, c.sha(path)
        binding["target_archive"] = tmp_path / "must_never_exist_target.npz"
        bindings[unit["name"]] = binding
    authentication_path = c.base.PUBLIC / "REUSE_AUTHENTICATION.json"
    c.write(authentication_path, {"units": {unit["name"]: {} for unit in reused}})
    seal = dict(reuse_authentication_sha256=c.sha(authentication_path),
                fit_receipt_sha256={"new_" + str(index): "synthetic" for index in range(84)})
    monkeypatch.setattr(c.base, "verify_source_seal", lambda: seal)
    monkeypatch.setattr(c.base, "base_binding", lambda unit: bindings[unit["name"]])
    assert c.verify_base_source_seal() == seal
    assert not (tmp_path / "must_never_exist_target.npz").exists()
    bindings[reused[0]["name"]]["selected_path"].write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="BASE_REUSED_SOURCE_CHANGED_selected_path"):
        c.verify_base_source_seal()


def test_combined_seal_refuses_missing_old_native_source_audit(synthetic_seal, monkeypatch):
    audit_path = c.PUBLIC / "OLD_NATIVE_UPDATE0_SOURCE_HISTORY_AUDIT.json"
    audit_path.unlink()
    monkeypatch.setattr(c.base, "load_data", lambda *args, **kwargs: pytest.fail("TARGET_DATA_BEFORE_SOURCE_AUDIT"))
    with pytest.raises(RuntimeError, match="BASE_SOURCE_POLICY_AUDIT_REQUIRED"):
        c.load_data("HUST", "test")


def test_combined_seal_refuses_changed_old_native_source_audit(synthetic_seal, monkeypatch):
    audit_path = c.PUBLIC / "OLD_NATIVE_UPDATE0_SOURCE_HISTORY_AUDIT.json"
    c.write(audit_path, {"complete": True, "synthetic_only": True, "changed": True})
    monkeypatch.setattr(c.base, "load_data", lambda *args, **kwargs: pytest.fail("TARGET_DATA_BEFORE_SOURCE_AUDIT"))
    with pytest.raises(RuntimeError, match="BASE_SOURCE_POLICY_AUDIT_REQUIRED"):
        c.load_data("HUST", "test")
