"""Explicit, prefix-only curve reconstruction with collision-free identities.

Existing canonical corpora and the legacy loader are immutable. New feature
builders call this adapter directly instead of relying on the legacy cache,
whose key does not distinguish capacity alignment from SOC alignment.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
LOADER_PATH = REPO_ROOT / "baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py"
VALID_ALIGNMENTS = ("capacity", "protocol_soc")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


class PrefixCurveReconstructor:
    """Keep preprocessing branch and raw boundary explicit for new builds."""

    def __init__(self, alignment: str) -> None:
        if alignment not in VALID_ALIGNMENTS:
            raise ValueError(f"Unknown explicit alignment: {alignment}")
        self.alignment = alignment
        self.loader_sha256 = file_sha256(LOADER_PATH)
        spec = importlib.util.spec_from_file_location("pcsa_prefix_curve_loader_v1", LOADER_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot locate the curve preprocessing implementation")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        dataset_type = module.Dataset_SOH_Forecasting
        self.adapter = dataset_type.__new__(dataset_type)
        self.adapter.args = SimpleNamespace(model="BatteryMFormer" if alignment == "protocol_soc" else "CPTransformer")
        self.adapter.seq_len = 1
        self.adapter.early_cycle_threshold = 100
        self.adapter.charge_discharge_len = 300
        self.adapter.input_mode = "current_voltage"
        self.adapter.use_capacity_resample = True
        self.adapter.alignment_check = False
        self.adapter.ZN_coin_charge_first_file_names = []
        self.adapter.need_keys = ["current_in_A", "voltage_in_V", "charge_capacity_in_Ah",
                                  "discharge_capacity_in_Ah", "time_in_s"]

    def cache_identity(self, file_name: str, raw_sha256: str) -> str:
        if len(raw_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in raw_sha256):
            raise ValueError("A raw content SHA-256 is required")
        payload = {"version": "prefix_curve_reconstruction_v1", "alignment": self.alignment,
                   "prefix_cycles": 100, "curve_length": 300, "input_mode": "current_voltage",
                   "loader_sha256": self.loader_sha256, "adapter_sha256": file_sha256(Path(__file__)),
                   "file_name": file_name, "raw_sha256": raw_sha256}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def reconstruct(self, raw: dict[str, Any], file_name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not isinstance(raw, dict) or not isinstance(raw.get("cycle_data"), (list, tuple)):
            raise TypeError("Raw data must provide a cycle_data sequence")
        prefix = list(raw["cycle_data"][:100])
        if len(prefix) != 100:
            raise ValueError("The fixed K=100 protocol requires exactly 100 observable cycles")
        nominal = float(raw["nominal_capacity_in_Ah"])
        start_soc, end_soc = map(float, raw["SOC_interval"])
        if not np.isfinite(nominal) or nominal <= 0 or not np.isfinite([start_soc, end_soc]).all() or end_soc <= start_soc:
            raise ValueError("Invalid observed capacity specification or protocol SOC interval")
        # Legacy loop checks k < len(cycles), but indexes cycles[k-1]. An
        # unindexed sentinel permits cycle100 without passing cycle101 values.
        curves, _, _ = self.adapter._prepare_charge_discharge_curves(
            file_name, prefix + [None], nominal, start_soc, end_soc)
        curves = np.asarray(curves, dtype=np.float32)
        if curves.shape != (100, 4, 300) or not np.isfinite(curves).all():
            raise RuntimeError(f"Invalid reconstructed prefix: {file_name}")
        return curves, {"alignment": self.alignment, "prefix_cycles": 100,
                        "current_coordinate": "nominal-capacity-normalized C-rate",
                        "capacity_coordinate": "Ah", "soc_coordinate": "protocol interval inferred using cumulative capacity; not directly measured SOC",
                        "soc_interval": [start_soc, end_soc], "nominal_capacity_Ah": nominal,
                        "future_cycle_values_passed": False, "legacy_cache_used": False}
