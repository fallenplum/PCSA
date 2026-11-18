"""Original R/N FUSE with the frozen PM16 initialization."""
import torch

from scripts.self_reference_selection.model import SelfReferenceFlow
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.sr111_physical_view_v1.model import build
from . import common as c


def matched_models(seed):
    archive, entry = c.initializer(seed)
    saved = torch.load(archive, map_location="cpu", weights_only=True)
    if saved["untrained"] is not True or saved["seed"] != seed or saved["arm"] != "PM16":
        raise ValueError("Untrained PM16 checkpoint required")
    physical, metadata = build("F", seed, base_state=saved["model"])
    if (metadata["original_PM16_initial_state_sha256"] != entry["initial_state_sha256"]
            or metadata["initial_state_sha256"] !=
            c.parent_lock()["initializations"][f"F/{seed}"]["initial_state_sha256"]):
        raise ValueError("Original F initialization changed")
    return physical, metadata


def initialized_model(unit, lock=None):
    model, metadata = matched_models(unit["seed"])
    del model.physical_adapter
    del model.physical_family
    del model.physical_arm
    model.__class__ = SelfReferenceFlow
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != 108781:
        raise ValueError("F0 must have exactly 108781 parameters")
    result = dict(
        arm="F0", seed=unit["seed"], parameters=count, active_parameters=count,
        deployment_parameters=count, physical_adapter_parameters=0, diagnostic_parameters=0,
        initial_state_sha256=parameter_hash(model),
        original_PM16_initial_state_sha256=metadata["original_PM16_initial_state_sha256"],
        original_F_initial_state_sha256=metadata["initial_state_sha256"],
        initializer_sha256=c.initializer(unit["seed"])[1]["sha256"],
        fusion_initialization_key=metadata["initialization_keys"]["fusion"],
        deployment_input="source_scaled_R_and_N_and_original_point_mask",
        no_observed_SOH_or_metadata_input=True)
    if lock is not None and result != lock["initializations"][str(unit["seed"])]:
        raise ValueError("F0 initialization changed after freeze")
    return model, result
