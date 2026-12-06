"""Phase A verification tests for CD-Mamba V5 Information Gate (0 deep training)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.cd_mamba_v5_gate import common as vc
from scripts.cd_mamba_v5_gate import diff_fields as dfld

ROOT = vc.ROOT
OUT_DIR = vc.OUT_DIR

DELIVERABLES = [
    "ANCHOR_EVALUATION_FIX.md",
    "COMMON_COHORT_TARGET_AUDIT.csv",
    "B1_B3_MATCHED_PROBE_RESULTS.csv",
    "CROSS_TARGET_PREDICTION_MATRIX.csv",
    "JOINT_FEATURE_INCREMENTAL_RESULTS.csv",
    "OOF_RESIDUAL_PROBE_RESULTS.csv",
    "QV_INVERSION_STABILITY.csv",
    "DIFFERENTIAL_FIELD_COVERAGE.csv",
    "STATIC_DYNAMIC_COMPARISON.csv",
    "SIGNED_MATCHED_CONTROL.csv",
    "PHASE_A_FINAL_VERDICT.md",
]

METRIC_CSVS = [
    "B1_B3_MATCHED_PROBE_RESULTS.csv",
    "CROSS_TARGET_PREDICTION_MATRIX.csv",
    "JOINT_FEATURE_INCREMENTAL_RESULTS.csv",
    "OOF_RESIDUAL_PROBE_RESULTS.csv",
    "STATIC_DYNAMIC_COMPARISON.csv",
    "SIGNED_MATCHED_CONTROL.csv",
]


def test_all_phase_a_deliverables_exist_and_nonempty() -> None:
    for fname in DELIVERABLES:
        p = OUT_DIR / fname
        assert p.exists(), f"Missing deliverable: {p}"
        assert p.stat().st_size > 100, f"Empty deliverable: {p}"


def test_a0_full_mape_strictly_invariant() -> None:
    p = vc.CACHE_DIR / "a0_before_after.csv"
    assert p.exists(), f"Missing {p}"
    df = pd.read_csv(p)
    bef = df[df["eval_mode"] == "BEFORE_q101_proxy"].sort_values(
        ["model_family", "domain", "seed", "arm"]
    ).reset_index(drop=True)
    aft = df[df["eval_mode"] == "AFTER_actual_anchor"].sort_values(
        ["model_family", "domain", "seed", "arm"]
    ).reset_index(drop=True)
    assert len(bef) == len(aft) and len(bef) >= 28
    max_diff = float(np.max(np.abs(aft["full_mape"] - bef["full_mape"])))
    assert max_diff == 0.0, f"Full MAPE must be invariant under Anchor fix, got max_diff={max_diff}"


def test_a1_common_cohort_count_and_consistency() -> None:
    df = pd.read_csv(OUT_DIR / "COMMON_COHORT_TARGET_AUDIT.csv")
    te = df[df["split"] == "test"]
    assert set(te["domain"]) == set(vc.PRIM6)
    assert int(te["n_common_DS"].sum()) == 383


def test_mse_decomposition_identity_on_all_phase_a_csvs() -> None:
    for fname in METRIC_CSVS:
        df = pd.read_csv(OUT_DIR / fname)
        assert len(df) > 0, f"Zero rows in {fname}"
        valid = df["mse"].notna() & df["bias"].notna() & df["centered_mse"].notna()
        assert valid.all(), f"NaN MSE components in {fname}"
        diff = np.abs(df.loc[valid, "mse"] - (df.loc[valid, "bias"] ** 2 + df.loc[valid, "centered_mse"]))
        assert float(diff.max()) < 1e-10, f"MSE decomposition violated in {fname}: max={diff.max()}"


def test_a3_synthetic_differential_field_qa() -> None:
    qa = dfld.run_a3_synthetic_tests()
    assert qa["identical_max_dv"] < 1e-6
    assert abs(qa["offset_mean_dv"] - (-0.05)) < 1e-4
    assert 0.50 < qa["hole_cov"] < 0.80
    assert qa["foldback_dv_cov"] > 0.90
    assert qa["foldback_dq_filt_cov"] < 0.70
    assert abs(qa["reset_q_star"] - 1.0) < 1e-4


def test_a5_signed_vs_abs_strict_column_matching() -> None:
    df = pd.read_csv(OUT_DIR / "SIGNED_MATCHED_CONTROL.csv")
    piv = df.pivot(
        index=["domain", "representation", "regime", "target_eval"],
        columns="polarity",
        values="n_raw_cols",
    )
    assert not piv.isna().any().any(), "Missing Signed/Abs pair in A5 CSV"
    assert bool((piv["Signed"] == piv["Abs"]).all()), "Signed and Abs n_raw_cols must match strictly"


def test_hygiene_no_local_paths_ips_or_secrets() -> None:
    win_drive_pat = re.compile(r"[A-Za-z]:\\")
    ipv4_pat = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    secret_pat = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})")

    scan_dirs = [OUT_DIR, ROOT / "scripts" / "cd_mamba_v5_gate", Path(__file__)]
    for item in scan_dirs:
        files = [item] if item.is_file() else [p for p in item.rglob("*") if p.is_file() and p.suffix in {".py", ".md", ".csv", ".json"}]
        for fp in files:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            assert not win_drive_pat.search(txt), f"Windows drive path leaked in {fp}"
            for ip in ipv4_pat.findall(txt):
                # Ignore version strings only if valid; IPv4s shouldn't exist at all here
                assert False, f"IPv4 literal {ip} found in {fp}"
            assert not secret_pat.search(txt), f"Potential credential leaked in {fp}"
