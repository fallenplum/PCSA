"""Pinned original-author CPMLP adapted to the fixed VIQ-only trajectory task.

The official intra-cycle and inter-cycle residual MLP class bodies remain intact.
The scalar prediction head is replaced externally by 129 native-SOH outputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from scripts.viq10lodo.cp_transformer import _curves_and_record_mask
from ._cpmlp_official_core import Model


OFFICIAL_COMMIT = "3b17bb53202e10711deae0448c91f84144bb3dd9"
MODEL_NAME = "CPMLP"


def official_config():
    """Return a fixed combination of pinned official source settings.

    The Li-ion selected table supplies the architecture, learning rate and
    per-process batch16 on two GPUs, hence effective global batch32. The
    original-author CPMLP shell supplies the 100/5 epoch cap and constant
    learning rate. The parser supplies least_epochs5, and the training code
    constructs Adam without weight decay. The shell architecture differs
    from the selected table. This combination is fixed before any training.
    """
    return {
        "d_model": 32,
        "d_ff": 256,
        "e_layers": 12,
        "d_layers": 7,
        "dropout": 0.0,
        "charge_discharge_length": 300,
        "early_cycle_threshold": 100,
        "output_num": 129,
        "optimizer": "Adam",
        "learning_rate": 5e-5,
        "weight_decay": 0.0,
        "train_epochs": 100,
        "patience": 5,
        "least_epochs": 5,
        "global_batch_size": 32,
        "selected_table_per_process_batch_size": 16,
        "selected_table_processes": 2,
        "accumulation_steps": 1,
        "scheduler": "constant",
        "auxiliary_prefixes": [],
        "budget_origin": "preregistered_combination_of_pinned_official_sources",
        "output_space": "native_soh",
        "official_shell_epochs": 100,
        "official_shell_patience": 5,
    }


def verify_vendored_core():
    """Fail closed when the certified official core or license changes."""
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "cpmlp_official_sources.json").read_text(encoding="utf-8"))
    actual = hashlib.sha256((directory / "_cpmlp_official_core.py").read_bytes()).hexdigest()
    license_hash = hashlib.sha256((directory / "BATTERYLIFE_CPMLP_LICENSE.txt").read_bytes()).hexdigest()
    if (manifest["commit"] != OFFICIAL_COMMIT
            or actual != manifest["vendored_core_sha256"]
            or license_hash != manifest["license_sha256"]):
        raise RuntimeError("CPMLP_OFFICIAL_CORE_IDENTITY_MISMATCH")
    return manifest


class CPMLPVIQ(nn.Module):
    """CyclePatch residual MLP with a direct native-SOH trajectory head."""

    def __init__(self):
        super().__init__()
        verify_vendored_core()
        self.config = official_config()
        self.base = Model(SimpleNamespace(**self.config))
        self.base.head_output = nn.Linear(self.config["d_model"], self.config["output_num"])
        query = torch.linspace(101, 5000, 128, dtype=torch.float64).round().long()
        self.register_buffer("query_records", query)

    def forward(self, raw, point_mask, query_records=None, cutoff=100):
        if cutoff != 100:
            raise ValueError("CPMLP_NATIVE_K100_ONLY_NO_AUXILIARY_PREFIXES")
        if query_records is not None:
            supplied = torch.as_tensor(query_records, device=self.query_records.device)
            if supplied.shape != self.query_records.shape or not torch.equal(supplied, self.query_records):
                raise ValueError("CPMLP_FIXED_QUERY_COORDINATES_REQUIRED")
        curves, records = _curves_and_record_mask(raw, point_mask)
        output = self.base(curves, records)
        return {"anchor": output[:, 0], "queries": output[:, 1:]}

    def training_auxiliary(self, result, supervision):
        """The official CPMLP defines no source-only auxiliary objective."""
        if not self.training:
            raise RuntimeError("SOURCE_AUXILIARY_FORBIDDEN_IN_EVAL")
        return {}


def build(*, seed=None):
    """Construct on CPU, optionally isolating the initialization RNG state."""
    if seed is None:
        return CPMLPVIQ()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return CPMLPVIQ()
