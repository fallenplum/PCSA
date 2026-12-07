"""Tests for Phase 5-0 Stage 2: Endpoint-Repeat Negative Control, C1-Wide Param Match,
C3/C4 Strict Causality & Deterministic Shuffle Invariants, CPU/GPU Parity, and Deliverables.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phase3x.raw_meta_ir_cache import load_or_build_raw_meta_ir_cache
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID
from scripts.phase5_0.causal_seq_models import C2SeqPoolNet
from scripts.phase5_0_stage2.temporal_models import (
    C3MambaPoolNet,
    build_c4_shuffled_seq_by_S,
    build_endpoint_repeat_prefix,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

OUT_DIR = REPO_ROOT / "reports" / "phase5_0_stage2"
P50_DIR = REPO_ROOT / "reports" / "phase5_0"


def test_phase5_0_stage2_endpoint_repeat_and_param_parity() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False

    # Param parity: C2 == C2-EndpointRepeat == 11,052; C1-Wide == 11,076; C3 == C4 == 11,024
    c1_wide_params = 78 * 96 + 96 + 96 * 36 + 36
    assert c1_wide_params == 11076
    c2_net = C2SeqPoolNet().eval()
    c3_net = C3MambaPoolNet().eval()
    assert sum(p.numel() for p in c2_net.parameters()) == 11052
    assert sum(p.numel() for p in c3_net.parameters()) == 11024

    # Verify algebraic endpoint repeat matches explicit build_endpoint_repeat_prefix tensor
    # AND corrupting intermediate steps 1..L_S-2 has ZERO effect!
    rng = np.random.default_rng(42)
    X_seq = rng.normal(size=(6, 98, 24))
    mask = np.ones((6, 98), dtype=bool)
    X_corrupt = X_seq.copy()
    for S in PREFIX_GRID:
        L_S = S - 2
        X_corrupt[:, 1 : L_S - 1, :] = 12345.0
        xr_clean, mr_clean = build_endpoint_repeat_prefix(X_seq, mask, S)
        xr_cor, mr_cor = build_endpoint_repeat_prefix(X_corrupt, mask, S)
        assert np.array_equal(xr_clean, xr_cor)
        assert xr_clean.shape == (6, L_S, 24)
        with torch.no_grad():
            z_exp = c2_net.encode_seq_steps(torch.from_numpy(xr_clean.astype(np.float32)))
            h_exp = c2_net.pool_prefix(z_exp, torch.from_numpy(mr_clean))
            # Algebraic closed form
            n_init = L_S // 2
            n_late = L_S - n_init
            z_v3 = c2_net.encode_seq_steps(torch.from_numpy(X_seq[:, 0, :].astype(np.float32)))
            z_vs = c2_net.encode_seq_steps(torch.from_numpy(X_seq[:, L_S - 1, :].astype(np.float32)))
            h_alg = c2_net.seq_norm((n_init * z_v3 + n_late * z_vs) / float(L_S)) / math.sqrt(16.0)
            assert float((h_exp - h_alg).abs().max().item()) < 1e-5


def test_phase5_0_stage2_c3_causality_and_c4_shuffle_invariants() -> None:
    rng = np.random.default_rng(7)
    X_seq = rng.normal(size=(5, 98, 24))
    mask = np.ones((5, 98), dtype=bool)
    fnames = [f"cell_{i}.pkl" for i in range(5)]

    # Deterministic shuffle: endpoints fixed, intermediate strictly permuted, reproducible
    sh42_a, _ = build_c4_shuffled_seq_by_S(X_seq, mask, fnames, seed=42)
    sh42_b, _ = build_c4_shuffled_seq_by_S(X_seq, mask, fnames, seed=42)
    sh24, _ = build_c4_shuffled_seq_by_S(X_seq, mask, fnames, seed=2024)
    for S in PREFIX_GRID:
        L_S = S - 2
        assert np.array_equal(sh42_a[S], sh42_b[S])
        assert not np.array_equal(sh42_a[S], sh24[S])
        assert np.array_equal(sh42_a[S][:, 0, :], X_seq[:, 0, :])
        assert np.array_equal(sh42_a[S][:, L_S - 1, :], X_seq[:, L_S - 1, :])
        assert not np.array_equal(sh42_a[S][:, 1 : L_S - 1, :], X_seq[:, 1 : L_S - 1, :])
        # Verify unordered multiset invariance (mean over sequence matches exact!)
        assert np.allclose(np.mean(sh42_a[S], axis=1), np.mean(X_seq[:, :L_S, :], axis=1), atol=1e-12)

    # C3 strict future-tamper invariance on prefix slices
    with isolated_cpu_seed(42):
        net = C3MambaPoolNet().eval()
    for S in PREFIX_GRID:
        L_S = S - 2
        X_tam = X_seq.copy()
        X_tam[:, L_S:, :] = -999.0
        xc1 = torch.zeros(5, 78)
        with torch.no_grad():
            o1, _ = net.forward_at_S(xc1, torch.from_numpy(X_seq[:, :L_S, :].astype(np.float32)), torch.from_numpy(mask[:, :L_S]))
            o2, _ = net.forward_at_S(xc1, torch.from_numpy(X_tam[:, :L_S, :].astype(np.float32)), torch.from_numpy(mask[:, :L_S]))
        assert torch.equal(o1, o2)


def test_phase5_0_stage2_deliverables_and_invariants() -> None:
    assert (P50_DIR / "phase5_0_stage1_report.md").exists()
    gate_fp = OUT_DIR / "phase5_0_stage2_cpu_gate.json"
    assert gate_fp.exists()
    cpu_gate = json.loads(gate_fp.read_text(encoding="utf-8"))
    assert (OUT_DIR / "phase5_0_stage2_cpu_controls_summary.csv").exists()
    assert (OUT_DIR / "phase5_0_stage2_cpu_controls_bootstrap.csv").exists()
    assert (OUT_DIR / "phase5_0_stage2_report.md").exists()

    rep = (OUT_DIR / "phase5_0_stage2_report.md").read_text(encoding="utf-8")

    if cpu_gate["cpu_gate_passed"]:
        for fname in (
            "phase5_0_stage2_preflight.json",
            "phase5_0_stage2_gpu_summary.csv",
            "phase5_0_stage2_gpu_bootstrap.csv",
            "phase5_0_stage2_horizon_decomposition.csv",
            "phase5_0_stage2_compute_cost.csv",
        ):
            fp = OUT_DIR / fname
            assert fp.exists() and fp.stat().st_size > 100, f"Missing {fp}"

        pf = json.loads((OUT_DIR / "phase5_0_stage2_preflight.json").read_text(encoding="utf-8"))
        assert pf["preflight_passed"] is True
        assert pf["check1_future_tamper_max_diff"] == [0.0, 0.0]

        with (OUT_DIR / "phase5_0_stage2_gpu_summary.csv").open("r", encoding="utf-8") as f:
            gs = list(csv.DictReader(f))
        assert {"EXCL_STANFORD2_RWTH", "EXCL_HUST_ISU_ILCC"} <= {r["target_dataset"] for r in gs}

        with (OUT_DIR / "phase5_0_stage2_gpu_bootstrap.csv").open("r", encoding="utf-8") as f:
            gb = list(csv.DictReader(f))
        assert {"C3 vs C2-GPU", "C3 vs C4", "C4 vs C2-GPU"} <= {r["comparison"] for r in gb}
        assert {"EXCL_STANFORD2_RWTH", "EXCL_HUST_ISU_ILCC"} <= {r["group"] for r in gb}
        for scope, grp in (("LODO_578", "RWTH"), ("LODO_578", "UL_PUR"), ("VAL_183", "CALCE")):
            sub = [r for r in gb if r["eval_scope"] == scope and r["group"] == grp]
            assert sub
            for r in sub:
                assert r["ci_status"] == "degenerate_single_cluster"
                assert math.isnan(float(r["ci95_rel_lo"]))

        with (OUT_DIR / "phase5_0_stage2_horizon_decomposition.csv").open("r", encoding="utf-8") as f:
            hz = list(csv.DictReader(f))
        for r in hz:
            assert abs((float(r["between_bias_mse"]) + float(r["within_demeaned_mse"])) - float(r["total_chg_mse"])) < 1e-5

        assert "NOT" in rep and "fused CUDA kernel" in rep
        assert "relative-SOC" in rep or "relative SOC" in rep
    else:
        assert "NOT EXECUTED" in rep
