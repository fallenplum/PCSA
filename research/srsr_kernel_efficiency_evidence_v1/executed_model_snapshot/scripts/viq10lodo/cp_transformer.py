"""Original-author CPTransformer adapted to the fixed VIQ-only trajectory task.

The pinned BatteryLife intra-record MLP, inter-record Transformer, flattening and
linear prediction head remain intact. The task head has 129 supervised rows.
Deployment forward receives only VIQ, point support and fixed known coordinates.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from ._cp_official_core import Model


OFFICIAL_COMMIT = "3b17bb53202e10711deae0448c91f84144bb3dd9"
MODEL_NAME = "CPTransformer"


def official_config():
    """Return a preregistered combination of pinned official source settings.

    The Li-ion selected-hyperparameter table supplies d_model/d_ff/depth/lr.
    The original-author parser and launch script supply four attention heads,
    Adam, zero weight decay, a constant learning rate and the 100/5 epoch cap.
    The selected table explicitly defines batch128 per process on two GPUs,
    hence the effective global batch is256. This combines official sources
    whose public shell and selected-table architecture values differ.
    """
    return {
        "d_model": 256,
        "d_ff": 64,
        "e_layers": 1,
        "d_layers": 12,
        "n_heads": 4,
        "dropout": 0.0,
        "activation": "gelu",
        "factor": 3,
        "charge_discharge_length": 300,
        "early_cycle_threshold": 100,
        "output_num": 129,
        "optimizer": "Adam",
        "learning_rate": 5e-5,
        "weight_decay": 0.0,
        "train_epochs": 100,
        "patience": 5,
        "least_epochs": 5,
        "global_batch_size": 256,
        "selected_table_per_process_batch_size": 128,
        "selected_table_processes": 2,
        "scheduler": "constant",
        "auxiliary_prefixes": [],
        "budget_origin": "preregistered_combination_of_pinned_official_sources",
        "output_space": "native_soh",
        "official_shell_epochs": 100,
        "official_shell_patience": 5,
    }


def verify_vendored_core():
    """Fail closed if the certified copied class module changes."""
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "cp_official_sources.json").read_text(encoding="utf-8"))
    actual = hashlib.sha256((directory / "_cp_official_core.py").read_bytes()).hexdigest()
    if manifest["commit"] != OFFICIAL_COMMIT or actual != manifest["vendored_core_sha256"]:
        raise RuntimeError("CP_OFFICIAL_CORE_IDENTITY_MISMATCH")
    return manifest


def _curves_and_record_mask(raw, point_mask):
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError("RAW_B_100_2_150_3_REQUIRED")
    if raw.dtype != torch.float32:
        raise ValueError("FP32_RAW_REQUIRED")
    if point_mask.dtype != torch.bool or point_mask.shape != raw.shape[:-1]:
        raise ValueError("BOOLEAN_POINT_MASK_REQUIRED")
    if point_mask.device != raw.device:
        raise ValueError("INPUT_MASK_DEVICE_MISMATCH")
    if not bool(torch.isfinite(raw[point_mask]).all()):
        raise ValueError("FINITE_SUPPORTED_INPUT_REQUIRED")
    clean = torch.where(point_mask[..., None], raw, 0.0)
    curves = clean.permute(0, 1, 4, 2, 3).reshape(len(raw), 100, 3, 300).contiguous()
    records = point_mask.flatten(2).any(-1)
    # Attention needs one finite constant key when the whole prefix is absent.
    # Its content still derives only from zeroed VIQ and fixed network biases.
    safe_records = records.clone()
    safe_records[~safe_records.any(-1), 0] = True
    return curves, safe_records


class CPTransformerVIQ(nn.Module):
    """Strong pinned CP architecture returning FP32 native-SOH direct readout."""

    def __init__(self):
        super().__init__()
        verify_vendored_core()
        self.config = official_config()
        self.base = Model(SimpleNamespace(**self.config))
        query = torch.linspace(101, 5000, 128, dtype=torch.float64).round().long()
        self.register_buffer("query_records", query)

    def forward(self, raw, point_mask, query_records=None, cutoff=100):
        if cutoff != 100:
            raise ValueError("CP_NATIVE_K100_ONLY_NO_AUXILIARY_PREFIXES")
        if query_records is not None:
            supplied = torch.as_tensor(query_records, device=self.query_records.device)
            if supplied.shape != self.query_records.shape or not torch.equal(supplied, self.query_records):
                raise ValueError("CP_FIXED_QUERY_COORDINATES_REQUIRED")
        curves, records = _curves_and_record_mask(raw, point_mask)
        output = self.base(curves, records)
        return {"anchor": output[:, 0], "queries": output[:, 1:]}

    def training_auxiliary(self, result, supervision):
        """The original CP has no additional source-only auxiliary objective."""
        if not self.training:
            raise RuntimeError("SOURCE_AUXILIARY_FORBIDDEN_IN_EVAL")
        return {}


def build(*, seed=None):
    """Construct on CPU, optionally isolating the initialization RNG state."""
    if seed is None:
        return CPTransformerVIQ()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return CPTransformerVIQ()
