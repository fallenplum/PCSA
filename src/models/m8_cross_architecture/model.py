"""M8 cross-architecture adapters under the frozen M6/M7 input contract.

The first four variants share the M0/M1 anchored cycle encoder, SOH-100
additive anchor, pooling and direct prediction head.  BatteryMFormer is kept
as its released architecture, receives only the same four-channel K=100 input
budget, and is wrapped with the same fixed SOH-100 additive anchor.  Its
condition vector and CE/EE channels are zeroed by the runner.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from src.models.m0_anchored_mamba2 import M0Model
from src.models.m1_state_audit import M1Model

ROOT = Path(__file__).resolve().parents[3]
VENDOR = ROOT / "baselines" / "BatteryMFormer"
COMPAT = ROOT / "compat"
for p in (str(COMPAT), str(VENDOR)):
    if p not in sys.path:
        sys.path.insert(0, p)
from models.BatteryMFormer import Model as BatteryMFormerModel

VARIANTS = (
    "ANCHOR_TRANSFORMER",
    "ANCHOR_MAMBA2",
    "RESET_MAMBA2",
    "MATCHED_LOCAL_CONV",
    "BATTERYMFORMER",
)
LOCAL_HIDDEN = 452


def spec(variant):
    return {
        "ANCHOR_TRANSFORMER": {"backbone": "N1 Transformer history", "ssm_carry": False, "local_kernel": None},
        "ANCHOR_MAMBA2": {"backbone": "official residual Mamba2 SSD", "ssm_carry": True, "local_kernel": 4},
        "RESET_MAMBA2": {"backbone": "official Mamba2 SSD with per-cycle seq_idx reset", "ssm_carry": False, "local_kernel": 4},
        "MATCHED_LOCAL_CONV": {"backbone": "four-block token MLP plus depthwise causal local convolution", "ssm_carry": False, "local_kernel": 4, "hidden": LOCAL_HIDDEN},
        "BATTERYMFORMER": {"backbone": "released BatteryMFormer, matched K=100 adapter", "ssm_carry": False, "local_kernel": None},
    }[variant]


def _battery_config():
    # Native hyperparameters are retained where they are meaningful; the
    # horizon, K=100 prefix and curve length are fixed by the M6/M7 protocol.
    return SimpleNamespace(
        seq_len=100, pred_len=5000, early_cycle_threshold=100,
        charge_discharge_length=300, d_model=128, d_ff=128, d_ffs=128,
        d_llm=1024, n_heads=8, e_layers=2, e_layers2=3, d_layers=4,
        dropout=0.1, kernel_size=10, activation="gelu", factor=1,
        k_dim=512, enc_in=3, num_query=8, cnn_channels=16, stride=8,
        num_slots=64, top_k=2, temperature=1.0, num_segments=50,
        phase4_trajectory_only=True,
    )


class M8Model(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.base = None
        self.battery = None
        if variant == "ANCHOR_TRANSFORMER":
            self.base = M0Model("R0")
        elif variant == "ANCHOR_MAMBA2":
            self.base = M1Model("R2_SPLIT", {"TOKEN_MLP": LOCAL_HIDDEN, "LOCAL_CONV": LOCAL_HIDDEN})
        elif variant == "RESET_MAMBA2":
            self.base = M1Model("R2_NO_SSM", {"TOKEN_MLP": LOCAL_HIDDEN, "LOCAL_CONV": LOCAL_HIDDEN})
        elif variant == "MATCHED_LOCAL_CONV":
            self.base = M1Model("LOCAL_CONV", {"TOKEN_MLP": LOCAL_HIDDEN, "LOCAL_CONV": LOCAL_HIDDEN})
        else:
            self.battery = BatteryMFormerModel(_battery_config())

    def forward(self, curves, physical, cycle_mask, soh_prefix):
        if self.variant != "BATTERYMFORMER":
            return self.base(curves, physical, cycle_mask, soh_prefix)
        # M6/M7's physical CE/EE channels are deliberately masked to zero.
        output = self.battery(
            curves[:, :, :3, :], cycle_mask,
            aging_condition_embedding=torch.zeros(curves.shape[0], 1, 1024,
                                                   device=curves.device, dtype=curves.dtype),
            soc_input=curves[:, :, 3, :],
            soh_input=soh_prefix.unsqueeze(-1),
            cycle_level_features=torch.zeros(curves.shape[0], 100, 2,
                                             device=curves.device, dtype=curves.dtype),
        )
        # Match the fixed observed SOH-100 anchor used by the three audited
        # backbones without introducing trainable information.
        return output + soh_prefix[:, 99, None].to(output.dtype)

    def training_queries(self, output, query):
        if self.variant == "BATTERYMFORMER":
            return output[:, query]
        return output.trajectory_queries

    def full_trajectory(self, output):
        if self.variant == "BATTERYMFORMER":
            return output.float()
        return self.base.full_trajectory(output)

    def shared_encoder(self):
        if self.base is None:
            return None
        core = self.base if isinstance(self.base, M0Model) else self.base.base
        return core.core.cycle_encoder

    def shared_head(self):
        if self.base is None:
            return None
        core = self.base if isinstance(self.base, M0Model) else self.base.base
        return core.core.direct_head
