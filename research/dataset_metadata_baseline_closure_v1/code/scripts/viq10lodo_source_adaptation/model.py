"""Canonical untrained parameter identity, independently of new optimizer."""
import importlib

from . import common as c
from scripts.signal_only_4lodo_epo.model import _seed
from scripts.signal_only_4lodo_epo.train import state_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


def initialized_model(unit):
    c.require(unit in c.units(), "SOURCE_ADAPT_MODEL_UNIT_UNREGISTERED")
    old_lock = c.old.verify_lock(unit["arm"])
    if unit["arm"] == "S-Mamba-VIQ":
        key = "pcsa_baseline_validity_repair_v1/" + unit["arm"] + "/" + unit["fold"]
        initialization_seed = _seed(unit["seed"], key)
        module = importlib.import_module("scripts.viq10lodo_baseline_repair.official_models")
        with isolated_cpu_seed(initialization_seed):
            model = module.build(unit["arm"], backend=old_lock["configuration"]["operator_backend"])
        metadata = dict(initialization_key=key, initialization_seed=initialization_seed)
    else:
        from scripts.viq10lodo_extension.model import _native_constructor
        model, metadata = _native_constructor(unit, old_lock["configuration"])
    model.arm, model.native_output = unit["arm"], True
    original, original_path = c.original_fit(unit)
    actual = state_hash(model.state_dict())
    c.require(actual == original["initial_state_sha256"], "SOURCE_ADAPT_CANONICAL_UNTRAINED_INITIALIZATION_CHANGED")
    metadata.update(initial_state_sha256=actual, parameters=sum(p.numel() for p in model.parameters()),
                    original_fit_receipt_sha256=c.sha(original_path),
                    original_arm_lock_sha256=c.sha(c.old.arm_lock_path(unit["arm"])),
                    native_output=True, pretrained_selected_weights_loaded=False,
                    optimizer_protocol="separate_uniform_source_adaptation")
    return model, metadata
