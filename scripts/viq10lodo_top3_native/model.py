"""Authenticated initializers for matched Flow and pinned native baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform

import torch

from . import common as c
from scripts.viq10lodo import bmf_ic2ml, cp_transformer
from scripts.common_flow_state_encoder_factorial import model as original_flow
from scripts.self_reference_selection.model import SelfReferenceFlow
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.signal_only_4lodo_epo.train import atomic_torch_save
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


NATIVE_FORMAT = "pcsa_viq_only_10lodo_native_untrained_v1"
NATIVE_SEED_KEY = "pcsa_viq_only_10lodo_v1_native_initializer"


def _configuration_hash(configuration):
    payload = json.dumps(configuration, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _registered(unit):
    if unit not in c.units():
        raise ValueError("UNREGISTERED_MODEL_UNIT")
    if unit["arm"] not in c.ARMS or unit["fold"] not in c.FOLDS or unit["seed"] not in c.SEEDS:
        raise ValueError("UNREGISTERED_MODEL_IDENTITY")


def _native_paths(unit):
    name = unit["name"]
    return (c.PRIVATE / "initializations" / "native" / (name + ".pt"),
            c.PUBLIC / "initialization_receipts" / (name + ".json"))


def _native_constructor(unit, configuration):
    seed_key = NATIVE_SEED_KEY + "/" + unit["arm"] + "/" + unit["fold"]
    initialization_seed = _seed(unit["seed"], seed_key)
    scaler_hash = None
    if unit["arm"] == "BatteryMFormer-VIQ":
        scaler_path = c.BASE_PRIVATE / "data" / "folds" / unit["fold"] / "scaler.json"
        scaler = c.read(scaler_path)
        if scaler.get("fit_role") != "source_train_only":
            raise ValueError("NATIVE_SCALER_MUST_BE_SOURCE_TRAIN_ONLY")
        scaler_hash = c.sha(scaler_path)
        manifest = c.read(c.BASE_PRIVATE / "data" / "DATA_MANIFEST.json")
        if scaler_hash != manifest["folds"][unit["fold"]]["scaler"]["sha256"]:
            raise ValueError("NATIVE_SCALER_IDENTITY_MISMATCH")
    with isolated_cpu_seed(initialization_seed):
        if unit["arm"] == "CPTransformer-VIQ":
            network = cp_transformer.build()
        elif unit["arm"] == "IC2ML-VIQ":
            network = bmf_ic2ml.build("IC2ML")
        else:
            network = bmf_ic2ml.build("BatteryMFormer", scaler_mean=scaler["mean"], scaler_std=scaler["scale"])
    declared = configuration.get("official_model_config")
    if declared is not None and declared != network.config:
        raise ValueError("NATIVE_SPEC_NESTED_OFFICIAL_CONFIGURATION_MISMATCH")
    # The source-adapted classes expose fixed original-author architecture.
    # A conflicting frozen specification must fail before creating a weight file.
    for key, actual in network.config.items():
        if key == "scheduler" and actual == "none_as_executed_by_official_training_loop":
            actual = "none"
        if key in configuration and configuration[key] != actual:
            raise ValueError("NATIVE_SPEC_OFFICIAL_CONFIGURATION_MISMATCH_" + key)
    aliases = {"lr": "learning_rate", "epochs": "train_epochs", "effective_batch": "global_batch_size"}
    for key, official_key in aliases.items():
        if key in configuration and official_key in network.config and configuration[key] != network.config[official_key]:
            raise ValueError("NATIVE_SPEC_OFFICIAL_CONFIGURATION_MISMATCH_" + key)
    network.arm = unit["arm"]
    network.native_output = True
    metadata = {
        "arm": unit["arm"], "fold": unit["fold"], "seed": unit["seed"],
        "parameters": sum(p.numel() for p in network.parameters()),
        "active_parameters": sum(p.numel() for p in network.parameters() if p.requires_grad),
        "output_space": "native_soh", "query_outputs": 128,
        "initialization_seed": initialization_seed, "initialization_key": seed_key,
        "configuration_sha256": _configuration_hash(configuration),
        "source_scaler_sha256": scaler_hash,
        "no_observed_SOH_or_metadata_input": True,
    }
    return network, metadata


def create_native_initializer(unit):
    """Explicit initialization command, preferably run on the training Linux host.

    It makes no forward call, reads no battery labels, and performs no update.
    Missing archives are never implicitly created by initialized_model().
    """
    _registered(unit)
    if unit["arm"] not in c.NATIVE_ARMS:
        raise ValueError("NATIVE_INITIALIZER_ARM_REQUIRED")
    configuration = dict(c.configurations()[unit["arm"]])
    archive_path, receipt_path = _native_paths(unit)
    with c.process_lock(archive_path.with_suffix(".lock")):
        if archive_path.exists() and receipt_path.exists():
            _, metadata = initialized_model(unit)
            return c.read(receipt_path)
        network, metadata = _native_constructor(unit, configuration)
        recovered_partial = archive_path.exists()
        if recovered_partial:
            saved = torch.load(archive_path, map_location="cpu", weights_only=True)
            if (saved["format"] != NATIVE_FORMAT or saved["unit"] != unit or saved["untrained"] is not True
                    or saved["optimizer_updates"] != 0 or saved["configuration"] != configuration):
                raise ValueError("PARTIAL_NATIVE_INITIALIZER_IDENTITY_MISMATCH")
            network.load_state_dict(saved["model"], strict=True)
            if parameter_hash(network) != saved["initial_state_sha256"]:
                raise ValueError("PARTIAL_NATIVE_INITIALIZER_STATE_MISMATCH")
            environment = saved["environment"]
        else:
            environment = {"platform": platform.system(), "python": platform.python_version(),
                           "torch": str(torch.__version__), "device": "cpu"}
            saved = {"format": NATIVE_FORMAT, "unit": unit, "untrained": True,
                     "optimizer_updates": 0, "configuration": configuration,
                     "initial_state_sha256": parameter_hash(network),
                     "environment": environment,
                     "model": {name: value.detach().cpu() for name, value in network.state_dict().items()}}
            atomic_torch_save(archive_path, saved)
        receipt = dict(status="AUTHENTICATED_UNTRAINED_NATIVE_INITIALIZER", unit=unit,
            archive_sha256=c.sha(archive_path), initial_state_sha256=parameter_hash(network),
            parameters=metadata["parameters"], active_parameters=metadata["active_parameters"],
            initialization_seed=metadata["initialization_seed"], initialization_key=metadata["initialization_key"],
            configuration_sha256=metadata["configuration_sha256"], source_scaler_sha256=metadata["source_scaler_sha256"],
            environment=environment, optimizer_updates=0, target_arrays_read=False,
            recovered_partial_archive=recovered_partial)
        c.write(receipt_path, receipt)
        return receipt


def initialized_model(unit):
    """Restore certified untrained weights before training or selected replay."""
    _registered(unit)
    if unit["arm"] in c.FLOW_ARMS:
        network, metadata = original_flow.build("PM16", unit["seed"], require_canonical=False)
        archive_path, entry = c.initializer(unit["seed"])
        saved = torch.load(archive_path, map_location="cpu", weights_only=True)
        if saved["untrained"] is not True or saved["arm"] != "PM16" or saved["seed"] != unit["seed"]:
            raise ValueError("FLOW_UNTRAINED_INITIALIZER_IDENTITY_MISMATCH")
        network.load_state_dict(saved["model"], strict=True)
        if parameter_hash(network) != entry["initial_state_sha256"]:
            raise ValueError("FLOW_UNTRAINED_INITIALIZER_STATE_MISMATCH")
        network.__class__ = SelfReferenceFlow
        network._forward_pre_hooks.clear()
        network._forward_pre_hooks_with_kwargs.clear()
        network.sr_arm = "SR-111" if unit["arm"] == "SR-111" else "PM16"
        network.capture_selection = False
        network.arm = unit["arm"]
        network.native_output = False
        if getattr(network, "fair_arm", None) != "B0-FAIR":
            raise ValueError("MATCHED_FLOW_MUST_RETAIN_FP32_FAIR_ARM")
        parameters = sum(p.numel() for p in network.parameters())
        if parameters != 100525:
            raise ValueError("MATCHED_FLOW_PARAMETER_COUNT_CHANGED")
        metadata.update(arm=unit["arm"], parameters=parameters, active_parameters=parameters,
            initial_state_sha256=parameter_hash(network), initialization_archive_sha256=entry["sha256"],
            output_space="encoded", native_output=False, query_outputs=128,
            no_observed_SOH_or_metadata_input=True)
        return network, metadata
    configuration = dict(c.configurations()[unit["arm"]])
    archive_path, receipt_path = _native_paths(unit)
    if not archive_path.exists() or not receipt_path.exists():
        raise RuntimeError("NATIVE_INITIALIZATION_ARCHIVE_REQUIRED_RUN_INITIALIZER_CLI")
    receipt = c.read(receipt_path)
    if (receipt["status"] != "AUTHENTICATED_UNTRAINED_NATIVE_INITIALIZER"
            or receipt["unit"] != unit or receipt["configuration_sha256"] != _configuration_hash(configuration)
            or c.sha(archive_path) != receipt["archive_sha256"]):
        raise ValueError("NATIVE_INITIALIZATION_ARCHIVE_IDENTITY_MISMATCH")
    network, metadata = _native_constructor(unit, configuration)
    saved = torch.load(archive_path, map_location="cpu", weights_only=True)
    if (saved["format"] != NATIVE_FORMAT or saved["unit"] != unit or saved["untrained"] is not True
            or saved["optimizer_updates"] != 0 or saved["configuration"] != configuration):
        raise ValueError("NATIVE_INITIALIZATION_CONTENT_IDENTITY_MISMATCH")
    network.load_state_dict(saved["model"], strict=True)
    if parameter_hash(network) != receipt["initial_state_sha256"]:
        raise ValueError("NATIVE_INITIALIZATION_STATE_HASH_MISMATCH")
    if metadata["source_scaler_sha256"] != receipt["source_scaler_sha256"]:
        raise ValueError("NATIVE_INITIALIZATION_SCALER_HASH_MISMATCH")
    metadata.update(initial_state_sha256=receipt["initial_state_sha256"],
        initialization_archive_sha256=receipt["archive_sha256"],
        initialization_environment=receipt["environment"], native_output=True)
    return network, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize-native", action="store_true", required=True)
    parser.add_argument("--fold", choices=c.FOLDS)
    parser.add_argument("--seed", type=int, choices=c.SEEDS)
    parser.add_argument("--arm", choices=c.NATIVE_ARMS)
    arguments = parser.parse_args()
    selected = [unit for unit in c.units() if unit["arm"] in c.NATIVE_ARMS
                and (arguments.fold is None or unit["fold"] == arguments.fold)
                and (arguments.seed is None or unit["seed"] == arguments.seed)
                and (arguments.arm is None or unit["arm"] == arguments.arm)]
    if any(unit["arm"] != "CPTransformer-VIQ" for unit in selected):
        bmf_ic2ml.bootstrap_official_sources()
    receipts = []
    for unit in selected:
        receipts.append(create_native_initializer(unit))
        print("NATIVE_INITIALIZER_COMPLETE", unit["name"], flush=True)
    c.write(c.PUBLIC / "NATIVE_INITIALIZER_AUTHENTICATION.json",
            dict(status="AUTHENTICATED_SELECTED_NATIVE_INITIALIZERS", count=len(receipts),
                 entries={row["unit"]["name"]: row for row in receipts},
                 optimizer_updates=0, target_arrays_read=False))


if __name__ == "__main__":
    main()
