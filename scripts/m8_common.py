"""M8 frozen source-train OOF lineage and artifact helpers."""
from pathlib import Path
from m0_common import (SourceDataset, batch_device, fit_stats, ids_hash, load_fold,
    metric_rows, module_hash, read_json, set_seed, sha, summarize, write_csv, write_json)
from m6_common import cv_splits, lineage_snapshot
from src.models.m8_cross_architecture import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m8_cross_architecture"
LOCK = ROOT / "configs/M8_CROSS_ARCHITECTURE_OOF_LOCK.json"
SOURCES = (
    "src/models/m8_cross_architecture/model.py",
    "src/models/m8_cross_architecture/__init__.py",
    "compat/reformer_pytorch.py",
    "scripts/m8_common.py",
    "scripts/run_m8_cross_architecture.py",
    "scripts/audit_m8_cross_architecture.py",
    "scripts/replay_m8_selected_models.py",
    "scripts/verify_m8_delivery.py",
    "tests/test_m8_cross_architecture.py",
    "configs/M8_CROSS_ARCHITECTURE_OOF_LOCK.json",
    "scripts/m6_common.py",
)


def code_hashes():
    return {p: sha(ROOT / p) for p in SOURCES}


def run_path(variant, outer, seed):
    return OUT / "fits" / variant / f"cv{outer}" / f"seed{seed}"


def query_indices_tensor(device):
    import torch
    import numpy as np
    return torch.tensor(np.rint(np.linspace(100, 4999, 128)).astype(np.int64), device=device)
