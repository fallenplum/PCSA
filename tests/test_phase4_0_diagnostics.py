"""Unit & anti-leakage tests for Phase 4-0 Diagnostics (Check 1 A/B split & Check 2 FiLM/PerPrefixNorm)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phase3x.raw_meta_ir_cache import load_or_build_raw_meta_ir_cache
from scripts.phase4_0.causal_multiprefix_features import (
    CURVE_EFF_NAMES,
    PREFIX_GRID,
    extract_multiprefix_raw_blocks,
)
from scripts.phase4_0.run_diagnostics_c1_c2 import (
    A_NAMES,
    B_RAW_NAMES,
    CHECK1_ARMS,
    FiLMShallowMLP,
    _extract_branch_dimless_b,
    extract_dimless_evolution_b,
    fit_transform_p1_per_prefix,
)
from scripts.phase4_0.run_phase4_0 import OUT_DIR
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

_DATA_CACHE = None
_RAW_CACHE = None


def _get_data():
    global _DATA_CACHE, _RAW_CACHE
    if _DATA_CACHE is None:
        _DATA_CACHE = prepare_phase2b_data(device=None, include_b0=False)
        _RAW_CACHE = load_or_build_raw_meta_ir_cache(_DATA_CACHE)
    return _DATA_CACHE, _RAW_CACHE


def test_ab_partition_exact() -> None:
    assert len(A_NAMES) == 28
    assert len(B_RAW_NAMES) == 36
    assert set(A_NAMES).isdisjoint(set(B_RAW_NAMES))
    assert set(A_NAMES) | set(B_RAW_NAMES) == set(CURVE_EFF_NAMES)


def test_dimless_b_future_tamper_invariance() -> None:
    p2b, _ = _get_data()
    va = p2b["val"]
    for S in PREFIX_GRID:
        clean = extract_dimless_evolution_b(va, S)
        va_tam = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in va.items()}
        va_tam["R"][:, S:] = -5.5
        va_tam["R_mask"][:, S:] = False
        va_tam["b0_ce_ee"][:, S:] = 99.0
        va_tam["b0_mask"][:, S:] = False
        va_tam["soh_target"][:, :] = -999.0
        va_tam["soh_label_valid"][:, :] = False
        va_tam["eol_cycle_number"][:] = S + 1
        tampered = extract_dimless_evolution_b(va_tam, S)
        assert np.array_equal(clean, tampered, equal_nan=True), f"Leakage in B_dimless at S={S}"


def test_dimless_b_voltage_affine_invariance() -> None:
    """Shifting V by +1.0V and scaling by 2.0x must yield identical dimensionless evolution features."""
    rng = np.random.default_rng(7)
    S = 50
    soc = np.linspace(0.0, 1.0, 101)
    v_seq = np.zeros((S, 101), dtype=np.float64)
    for c in range(S):
        # Monotone increasing charge curve with slight non-linear plateau evolution
        v_seq[c] = 3.0 + 1.2 * soc - 0.002 * c * np.sin(np.pi * soc) + rng.normal(0.0, 1e-4, size=101)
    vm_seq = np.ones((S, 101), dtype=bool)

    f_orig = np.asarray(_extract_branch_dimless_b(v_seq, vm_seq, S), dtype=np.float64)
    f_scaled = np.asarray(_extract_branch_dimless_b(2.0 * v_seq + 1.0, vm_seq, S), dtype=np.float64)
    assert f_orig.shape == (16,)
    assert np.all(np.isfinite(f_orig))
    assert np.allclose(f_orig, f_scaled, atol=1e-6, rtol=1e-5)


def test_film_zero_init_and_per_prefix_norm_no_leak() -> None:
    """FiLM modulation is exact identity at initialization; per-prefix scaler depends strictly on train fold."""
    film_net = FiLMShallowMLP(in_dim=100, hidden_dim=64, out_dim=36, n_prefixes=4)
    x = torch.randn(8, 100)
    oh = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]), num_classes=4).float()
    with torch.no_grad():
        h = film_net.act(film_net.fc1(x))
        ref_out = film_net.fc2(h)
        film_out = film_net(x, oh)
    assert torch.allclose(film_out, ref_out, atol=1e-7)

    p2b, raw_meta = _get_data()
    raw_tr = {S: extract_multiprefix_raw_blocks(p2b["train"], raw_meta["train"], S) for S in PREFIX_GRID}
    raw_va_clean = {S: extract_multiprefix_raw_blocks(p2b["val"], raw_meta["val"], S) for S in PREFIX_GRID}
    raw_va_corrupt = {
        S: {
            k: (v + 1000.0 if (isinstance(v, np.ndarray) and v.dtype == np.float64) else v)
            for k, v in raw_va_clean[S].items()
        }
        for S in PREFIX_GRID
    }
    X_tr_a, _ = fit_transform_p1_per_prefix(raw_tr, raw_va_clean)
    X_tr_b, _ = fit_transform_p1_per_prefix(raw_tr, raw_va_corrupt)
    assert np.array_equal(X_tr_a, X_tr_b)


def test_diagnostics_deliverables_integrity() -> None:
    p2b, _ = _get_data()
    assert p2b["test_accessed"] is False

    req = (
        "phase4_0_diagnostics_c1_c2.md",
        "phase4_0_check1_lodo_ab.csv",
        "phase4_0_check1_bootstrap.csv",
        "phase4_0_check2_multiprefix_ablation.csv",
        "phase4_0_check2_grad_conflict.csv",
    )
    for fn in req:
        assert (OUT_DIR / fn).exists(), f"Missing {fn}"

    with (OUT_DIR / "phase4_0_check1_lodo_ab.csv").open("r", encoding="utf-8") as f:
        c1_rows = list(csv.DictReader(f))
    lodo_arms = {r["arm"] for r in c1_rows if r["scope"].startswith("LODO")}
    assert lodo_arms == set(CHECK1_ARMS)
    assert "B1" not in lodo_arms and "B3" not in lodo_arms

    with (OUT_DIR / "phase4_0_check2_multiprefix_ablation.csv").open("r", encoding="utf-8") as f:
        c2_rows = list(csv.DictReader(f))
    assert len(c2_rows) > 0
    for r in c2_rows:
        assert math.isfinite(float(r["val_pt_mape_pct"]))
        assert math.isfinite(float(r["val_cell_chg_mse"]))

    with (OUT_DIR / "phase4_0_check2_grad_conflict.csv").open("r", encoding="utf-8") as f:
        gc_rows = list(csv.DictReader(f))
    assert len(gc_rows) >= 12
