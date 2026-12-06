"""Verification tests for V5 Closure (R0-R3, 0 deep training units)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] if Path(__file__).resolve().parents[1].name == "tests" else Path(__file__).resolve().parents[1]
CLOSURE_OUT = ROOT / "reports" / "v5_residual_anchor_closure"

DELIVERABLES = [
    "HUST_1234_DIAGNOSIS.md",
    "HORIZON_ERROR_DECOMPOSITION.csv",
    "TRUE_STATIC_ABLATION.csv",
    "ISU_EXTRAPOLATION_DIAGNOSIS.csv",
    "RESIDUAL_SPECIFICITY_RESULTS.csv",
    "NESTED_CALIBRATION_AUDIT.md",
    "GAMMA_FULL_SWEEP.csv",
    "ANCHOR_LABEL_SEMANTICS.md",
    "ANCHOR_IDENTIFIABILITY_RESULTS.csv",
    "ANCHOR_REPLACEMENT_TRAJECTORY_RESULTS.csv",
    "V5_CLOSURE_FINAL_VERDICT.md",
]


def test_all_11_closure_deliverables_exist_and_nonempty() -> None:
    for fname in DELIVERABLES:
        p = CLOSURE_OUT / fname
        assert p.exists(), f"Missing closure deliverable: {p}"
        assert p.stat().st_size > 100, f"Empty closure deliverable: {p}"


def test_r0_full_mse_decomposition_and_isu_support_counts() -> None:
    for fname in ("HORIZON_ERROR_DECOMPOSITION.csv", "TRUE_STATIC_ABLATION.csv", "ISU_EXTRAPOLATION_DIAGNOSIS.csv"):
        df = pd.read_csv(CLOSURE_OUT / fname)
        assert len(df) > 0
        assert float(df["full_decomp_diff"].max()) < 1e-9, f"Full MSE identity violated in {fname}"

    isu = pd.read_csv(CLOSURE_OUT / "ISU_EXTRAPOLATION_DIAGNOSIS.csv")
    assert set(isu[isu["scope"] == "dense_gt_3187"]["n_cells"]) == {11}
    assert set(isu[isu["scope"] == "dense_gt_3187"]["n_pts"]) == {6566}
    assert set(isu[isu["scope"] == "dense_gt_3197"]["n_cells"]) == {11}
    assert set(isu[isu["scope"] == "dense_gt_3197"]["n_pts"]) == {6459}
    assert set(isu[isu["scope"] == "sparse_query_gt_3187"]["n_cells"]) == {10}
    assert set(isu[isu["scope"] == "sparse_query_gt_3187"]["n_pts"]) == {164}


def test_r1_specificity_controls_and_mse_identity() -> None:
    df = pd.read_csv(CLOSURE_OUT / "RESIDUAL_SPECIFICITY_RESULTS.csv")
    diff = np.abs(df["mse"] - (df["bias"] ** 2 + df["centered_mse"]))
    assert float(diff.max()) < 1e-10
    for c in ("R1-4_FixedGrid_RefLateAbs", "R1-6_StaticDiff_Abs", "R1-7_StaticDiff_Signed"):
        assert set(df[df["control"] == c]["n_raw_cols"]) == {44}
    for ps in (2024, 1234, 31415):
        assert f"R1-8_Permuted_seed{ps}" in set(df["control"])


def test_r2_strict_nested_strategies_and_mse_identity() -> None:
    df = pd.read_csv(CLOSURE_OUT / "GAMMA_FULL_SWEEP.csv")
    diff = np.abs(df["mse"] - (df["bias"] ** 2 + df["centered_mse"]))
    assert float(diff.max()) < 1e-10
    expected = {
        "fixed_0.0", "fixed_0.125", "fixed_0.25", "fixed_0.5", "fixed_0.75", "fixed_1.0",
        "source_val_selected", "flawed_inner_lodo_selected",
        "strict_nested_lodo_selected", "strict_nested_capped_025",
    }
    assert expected <= set(df["strategy"])


def test_r3_anchor_identifiability_and_replacement_identities() -> None:
    aid = pd.read_csv(CLOSURE_OUT / "ANCHOR_IDENTIFIABILITY_RESULTS.csv")
    diff = np.abs(aid["mse"] - (aid["bias"] ** 2 + aid["centered_mse"]))
    assert float(diff.max()) < 1e-10
    assert set(aid["domain"]) == {
        "CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR"
    }

    rep = pd.read_csv(CLOSURE_OUT / "ANCHOR_REPLACEMENT_TRAJECTORY_RESULTS.csv")
    assert float(rep["full_decomp_diff"].max()) < 1e-9
    assert {"Original_Anchor_Head", "Const_1.0", "Source_Train_Mean", "Oracle_True_Anchor"} <= set(rep["anchor_candidate"])


def test_closure_hygiene_no_local_paths_ips_or_secrets() -> None:
    win_drive_pat = re.compile(r"[A-Za-z]:\\")
    ipv4_pat = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    secret_pat = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})")

    for fp in [
        *[CLOSURE_OUT / f for f in DELIVERABLES],
        *(ROOT / "scripts" / "v5_closure").glob("*.py"),
        Path(__file__),
    ]:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        assert not win_drive_pat.search(txt), f"Windows drive path leaked in {fp}"
        for ip in ipv4_pat.findall(txt):
            assert False, f"IPv4 literal {ip} found in {fp}"
        assert not secret_pat.search(txt), f"Potential credential leaked in {fp}"
