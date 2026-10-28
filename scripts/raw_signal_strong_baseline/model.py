"""Fixed same-feature MLP controls; neither arm is a proposed novel network."""
from __future__ import annotations

import random
import numpy as np
import torch
from torch import nn

from src.models.causal_delta_bridge.model import state_hash

ARMS = ("Summary-MLP-NM", "Summary-MLP-AM")
INPUT_DIM, SHARED_DIM, RAW_DIM, METADATA_DIM = 882, 520, 360, 2
REGISTERED_PARAMETERS = 68992


class SummaryMLP(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("UNREGISTERED_SUMMARY_MLP_ARM")
        self.arm = arm
        self.hidden = nn.Sequential(nn.Linear(INPUT_DIM, 64), nn.GELU(), nn.Dropout(.1),
                                    nn.Linear(64, 64), nn.GELU(), nn.Dropout(.1))
        self.output = nn.Linear(64, 128)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        cycles = np.rint(np.linspace(101., 5000., 128, dtype=np.float64)).astype(np.int64)
        self.register_buffer("query_cycles", torch.from_numpy(cycles))
        self.register_buffer("query_indices", torch.from_numpy(cycles - 1))
        if self.registered_parameters != REGISTERED_PARAMETERS:
            raise ValueError("SUMMARY_MLP_PARAMETER_COUNT_CHANGED")

    @property
    def registered_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def forward_active_parameters(self):
        return self.registered_parameters

    def forward(self, features, anchor):
        if features.ndim != 2 or features.shape[1] != INPUT_DIM or not len(features):
            raise ValueError("FEATURES_REQUIRE_NONEMPTY_B_882")
        if anchor.shape != (len(features),) or anchor.device != features.device:
            raise ValueError("SAME_BATTERY_ANCHOR_REQUIRES_B_ON_FEATURE_DEVICE")
        if not bool(torch.isfinite(features).all()) or not bool(torch.isfinite(anchor).all()):
            raise ValueError("NONFINITE_SUMMARY_FEATURE_OR_ANCHOR")
        if self.arm == "Summary-MLP-NM" and not bool(torch.all(features[:, SHARED_DIM:SHARED_DIM + RAW_DIM] == 0)):
            raise ValueError("NONZERO_RAW_IN_SUMMARY_MLP_NM")
        residual = self.output(self.hidden(features.float()))
        # Add the original encoded own-cell anchor once, before the unchanged
        # decoder/interpolator. There is no clipping or learned calibration.
        return residual.float() + anchor.float()[:, None], {"residual": residual}


def build(arm, seed, device="cpu"):
    if arm not in ARMS or type(seed) is not int:
        raise ValueError("REGISTERED_ARM_AND_INTEGER_SEED_REQUIRED")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = SummaryMLP(arm).to(device)
    return model, {"initial_state_sha256": state_hash(model),
        "shared_initial_sha256": state_hash(dict(model.named_parameters())),
        "registered_parameters": model.registered_parameters,
        "forward_active_parameters": model.forward_active_parameters,
        "input_dimension": INPUT_DIM, "feature_order": "S520_F360_M2"}
