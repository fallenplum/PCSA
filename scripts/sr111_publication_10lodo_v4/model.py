"""Instantiate the original F observation-fusion model with certified benchmark seeds."""
import torch
from torch import nn

from scripts.sr111_physical_view_v1 import model as inherited
from . import common as c


def initialized_model(unit, lock=None):
    seed = unit["seed"]
    if unit["arm"] != "F" or seed not in c.SEEDS:
        raise ValueError("Unregistered model or seed")
    manifest = c.read(c.REPORT / "BENCHMARK_SOURCE_AUTHENTICATION.json")
    row = next(row for row in manifest["original_initializers"]
               if row["relative"].endswith(f"PM16_seed{seed}.pt"))
    path = c.PRIVATE / "initializations" / f"PM16_seed{seed}.pt"
    if c.sha(path) != row["sha256"]:
        raise ValueError("Original untrained archive differs from the historical certificate")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    network, metadata = inherited.original.build("PM16", seed, require_canonical=False)
    network.load_state_dict(saved["model"], strict=True)
    base_hash = inherited.parameter_hash(network)
    network.__class__ = inherited.PhysicalViewFlow
    network._forward_pre_hooks.clear()
    network._forward_pre_hooks_with_kwargs.clear()
    network.physical_arm = network.physical_family = "F"
    network.has_diagnostic_head = network.capture_selection = False
    network.sr_arm = "FUSE"
    with inherited.isolated_cpu_seed(inherited._seed(seed, inherited.ADAPTER_INITIALIZATION_KEY)):
        network.physical_adapter = nn.Linear(30, 64, bias=False)
        nn.init.zeros_(network.physical_adapter.weight)
    with inherited.isolated_cpu_seed(inherited._seed(seed, inherited.FUSION_INITIALIZATION_KEY)):
        network.fusion = nn.Linear(128, 64)
        nn.init.zeros_(network.fusion.weight)
        nn.init.zeros_(network.fusion.bias)
    count = sum(parameter.numel() for parameter in network.parameters())
    if count != 110701:
        raise ValueError("F_phys parameter count changed")
    if "seed" in saved and int(saved["seed"]) != seed:
        raise ValueError("Untrained seed metadata mismatch")
    if "untrained" in saved and saved["untrained"] is not True:
        raise ValueError("Untrained historical initializer required")
    metadata.update(arm="F", seed=seed, parameters=count, active_parameters=count,
                    adapter_parameters=1920, diagnostic_parameters=0,
                    initial_state_sha256=inherited.parameter_hash(network),
                    original_PM16_initial_state_sha256=base_hash,
                    PM16_initializer_archive_sha256=row["sha256"],
                    fusion_initialization_key=inherited.FUSION_INITIALIZATION_KEY)
    if lock is not None and metadata != lock["initializations"][str(seed)]:
        raise ValueError("Locked initial model state changed")
    return network, metadata
