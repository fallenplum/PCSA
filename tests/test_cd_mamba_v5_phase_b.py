"""Verification tests for Streamlined Phase B deliverables, exact parameters, invariants, and error decompositions."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.cd_mamba_v5_gate import common as vc
from scripts.cd_mamba_v5_gate import phase_b_data as pbd
from scripts.cd_mamba_v5_gate import phase_b_model as pbm
from scripts.cd_mamba_v5_gate import phase_b_preflight as pbpf
from scripts.psc_mamba2_v4 import common as v4c

ROOT = vc.ROOT
OUT_DIR = vc.OUT_DIR

PHASE_B_DELIVERABLES = [
    "CD_MAMBA_LOCKED_PROTOCOL.md",
    "CD_MAMBA_PARAMETER_AUDIT.csv",
    "CD_MAMBA_PREFLIGHT.md",
    "CD_MAMBA_MAIN_RESULTS.csv",
    "CD_MAMBA_PER_CELL_RESULTS.csv",
    "CD_MAMBA_ERROR_DECOMPOSITION.csv",
    "CD_MAMBA_FINAL_VERDICT.md",
]


def test_phase_b_deliverables_exist_and_nonempty() -> None:
    for fname in PHASE_B_DELIVERABLES:
        p = OUT_DIR / fname
        assert p.exists(), f"Missing Phase B deliverable: {p}"
        assert p.stat().st_size > 100, f"Empty Phase B deliverable: {p}"


def test_phase_b_exact_parameter_parity() -> None:
    df = pd.read_csv(OUT_DIR / "CD_MAMBA_PARAMETER_AUDIT.csv")
    m0_p = int(df[df["arm"] == "Vanilla-Mamba2-Flow (M0 ref)"]["parameters"].iloc[0])
    for seed in pbd.PHASE_B_SEEDS:
        cb_p = int(df[(df["arm"] == "Clean-Base") & (df["seed"] == seed)]["parameters"].iloc[0])
        assert m0_p - cb_p == 128, f"Expected Clean-Base to remove 128 path-len params, got delta={m0_p - cb_p}"
        align_ps = {
            int(df[(df["arm"] == arm) & (df["seed"] == seed)]["parameters"].iloc[0])
            for arm in pbm.ALIGN_ARMS
        }
        assert len(align_ps) == 1, f"Align arms must have identical parameters for seed={seed}: {align_ps}"


def test_phase_b_24_trained_units_complete_and_target_reads_zero() -> None:
    main_df = pd.read_csv(OUT_DIR / "CD_MAMBA_MAIN_RESULTS.csv")
    for dom in pbd.PHASE_B_DOMAINS:
        for arm in pbm.PHASE_B_ARMS:
            for seed in pbd.PHASE_B_SEEDS:
                rec = v4c.read(pbd.PHASE_B_FITS / f"{dom}__{arm}__{seed}" / "fit.json")
                assert rec["status"] == "COMPLETE"
                assert int(rec["target_reads"]) == 0
                sub = main_df[(main_df["arm"] == arm) & (main_df["domain"] == dom) & (main_df["seed"] == seed)]
                assert len(sub) == 1, f"Missing row in MAIN_RESULTS for {dom}/{arm}/{seed}"


def test_phase_b_error_decomposition_identities() -> None:
    df = pd.read_csv(OUT_DIR / "CD_MAMBA_ERROR_DECOMPOSITION.csv")
    assert len(df) >= 36  # 6 (M0) + 24 (4 arms) + 6 (zero_static_ablation)
    assert float(df["full_decomp_diff"].max()) < 1e-9
    assert float(df["full_bias_sq_diff"].max()) < 1e-10
    assert float(df["anchor_bias_sq_diff"].max()) < 1e-10
    assert float(df["change_bias_sq_diff"].max()) < 1e-10


def test_phase_b_model_invariants_cpu() -> None:
    res = pbpf.run_invariants_check(torch.device("cpu"))
    assert res["zero_diff_Static-Align-ETC"] < 1e-6
    assert res["zero_diff_Static-Align-CTE"] < 1e-6
    for arm in pbm.ALIGN_ARMS:
        assert res[f"anchor_isolation_{arm}"] == 0.0
        assert res[f"nan_safe_{arm}"] is True
    for arm in pbm.PHASE_B_ARMS:
        assert res[f"causality_k40_{arm}"] == 0.0


def test_phase_b_hygiene_no_local_paths_ips_or_secrets() -> None:
    win_drive_pat = re.compile(r"[A-Za-z]:\\")
    ipv4_pat = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    secret_pat = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})")

    for fp in [
        *[OUT_DIR / f for f in PHASE_B_DELIVERABLES],
        *(ROOT / "scripts" / "cd_mamba_v5_gate").glob("phase_b*.py"),
        Path(__file__),
    ]:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        assert not win_drive_pat.search(txt), f"Windows drive path leaked in {fp}"
        for ip in ipv4_pat.findall(txt):
            assert False, f"IPv4 literal {ip} found in {fp}"
        assert not secret_pat.search(txt), f"Potential credential leaked in {fp}"
