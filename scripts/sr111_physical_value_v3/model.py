"""Same-support mask and raw-VIQ controls at the original F adapter position."""

import torch

from scripts.sr111_physical_view_v1.model import PhysicalViewFlow, build
from scripts.signal_only_4lodo_epo.model import parameter_hash
from . import common as c


def patch_input(arm, raw, physical_mask, observed_mask):
    if arm not in c.ARMS:
        raise ValueError("Registered residual control required")
    if raw.shape[1:] != (100, 2, 150, 3) or physical_mask.shape != raw.shape[:-1]:
        raise ValueError("Expected original padded VIQ geometry")
    if physical_mask.dtype != torch.bool or observed_mask.dtype != torch.bool:
        raise ValueError("Boolean support masks required")
    support = physical_mask & observed_mask
    batch = len(raw)
    if arm == "F_MASK":
        zeros = torch.zeros((*support.shape, 2), dtype=raw.dtype, device=raw.device)
        values = zeros.reshape(batch, 100, 2, 15, 10, 2).transpose(-1, -2).flatten(-2)
        flags = support.reshape(batch, 100, 2, 15, 10).to(raw.dtype)
        result = torch.cat((values, flags), -1)
    else:
        safe = torch.where(support[..., None], raw, 0.0)
        if not bool(torch.isfinite(safe).all()):
            raise ValueError("Nonfinite supported raw VIQ")
        result = safe.reshape(batch, 100, 2, 15, 10, 3).transpose(-1, -2).flatten(-2)
    if result.shape != (batch, 100, 2, 15, 30):
        raise ValueError("Adapter patch width must be thirty")
    return result


class ValueFlow(PhysicalViewFlow):
    def _physical_tokens(self, features, physical_mask, observed_mask):
        if self.residual_off:
            return torch.zeros(
                (*observed_mask.shape[:3], 15, 64),
                dtype=features.dtype,
                device=features.device,
            )
        values = patch_input(self.value_arm, features, physical_mask, observed_mask)
        return self.physical_adapter(values)

    def local_encode_views(
        self,
        raw,
        reference,
        point_mask,
        cutoff,
        physical_features=None,
        physical_mask=None,
    ):
        return super().local_encode_views(
            raw, reference, point_mask, cutoff, raw, physical_mask
        )


def initialized_model(unit, lock=None):
    if unit["arm"] not in c.ARMS:
        raise ValueError("Registered arm required")
    archive, entry = c.initializer(unit["seed"])
    saved = torch.load(archive, map_location="cpu", weights_only=True)
    if (
        not saved["untrained"]
        or saved["arm"] != "PM16"
        or saved["seed"] != unit["seed"]
    ):
        raise ValueError("Certified untrained PM16 required")
    model, meta = build("F", unit["seed"], base_state=saved["model"])
    if (
        meta["initial_state_sha256"]
        != c.original_lock()["initializations"][f"F/{unit['seed']}"][
            "initial_state_sha256"
        ]
    ):
        raise ValueError("Original F initialization changed")
    model.__class__ = ValueFlow
    model.value_arm = unit["arm"]
    model.residual_off = False
    count = sum(p.numel() for p in model.parameters())
    if count != 110701:
        raise ValueError("Expected 110701 parameters")
    result = dict(
        arm=unit["arm"],
        seed=unit["seed"],
        parameters=count,
        active_parameters=count,
        deployment_parameters=count,
        adapter_parameters=1920,
        data_active_adapter_connections=640 if unit["arm"] == "F_MASK" else 1920,
        exact_zero_input_connections=1280 if unit["arm"] == "F_MASK" else 0,
        diagnostic_parameters=0,
        initial_state_sha256=parameter_hash(model),
        original_PM16_initial_state_sha256=entry["initial_state_sha256"],
        original_F_initial_state_sha256=meta["initial_state_sha256"],
        initializer_sha256=entry["sha256"],
        physical_support="frozen_original_physical_mask",
        deployment_information="source_scaled_R_N_VIQ_and_derived_mask_only",
    )
    if (
        lock is not None
        and result != lock["initializations"][f"{unit['arm']}/{unit['seed']}"]
    ):
        raise ValueError("Registered initialization changed")
    return model, result
