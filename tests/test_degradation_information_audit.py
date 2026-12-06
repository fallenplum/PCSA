"""Automated integrity, MSE-identity, zero-leakage, and hygiene verification for DIA."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.degradation_information_audit import common as dc
from scripts.degradation_information_audit import probe_engine as pe

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "degradation_information_audit"
SCRIPTS = ROOT / "scripts" / "degradation_information_audit"

EXPECTED_DELIVERABLES = [
    "DIA_PROTOCOL.md",
    "DIA_CHECKPOINT_INVENTORY.csv",
    "DIA_TARGET_SUPPORT.csv",
    "DIA_DATA_AUDIT.md",
    "E1_MAIN_RESULTS.csv",
    "E1_PER_CELL_RESULTS.csv",
    "E1_COMPONENT_INTERVENTIONS.csv",
    "E1_SCALE_SENSITIVITY.csv",
    "E1_INTERACTION_ANALYSIS.csv",
    "E1_DIAGNOSIS.md",
    "E2_FEATURE_REGISTRY.csv",
    "E2_FEATURE_COVERAGE.csv",
    "E2_MAIN_RESULTS.csv",
    "E2_PER_CELL_PREDICTIONS.csv",
    "E2_FEATURE_ASSOCIATIONS.csv",
    "E2_SIGNED_VS_ABSOLUTE.csv",
    "E2_MATCHED_VS_UNMATCHED.csv",
    "E2_DIAGNOSIS.md",
    "E3_LAYER_REGISTRY.csv",
    "E3_PROBE_RESULTS.csv",
    "E3_PER_CELL_PREDICTIONS.csv",
    "E3_DIMENSION_CONTROL.csv",
    "E3_REPRESENTATION_DIAGNOSTICS.csv",
    "E3_HEAD_COMPARISON.csv",
    "E3_DIAGNOSIS.md",
    "DIA_FINAL_RESEARCH_VERDICT_ZH.md",
]


def test_all_deliverables_exist_and_nonempty() -> None:
    for fname in EXPECTED_DELIVERABLES:
        p = REPORTS / fname
        assert p.is_file(), f"Missing deliverable: {fname}"
        assert p.stat().st_size > 100, f"Deliverable too small: {fname}"


def test_checkpoint_inventory_and_replay() -> None:
    df = pd.read_csv(REPORTS / "DIA_CHECKPOINT_INVENTORY.csv")
    vm2 = df[df["model_family"] == "Vanilla-Mamba2-Flow"]
    assert set(vm2["target_domain"]) == set(dc.DOMAINS)
    unavail = vm2[vm2["status"] == "CHECKPOINT_UNAVAILABLE"]
    assert len(unavail) == 6
    assert set(unavail["seed"]) == {2024}

    ver = vm2[vm2["status"] == "VERIFIED"]
    assert len(ver) == 24
    assert (ver["trainable_params"] == 100525).all()
    assert ver["scaler_match_all_splits"].all()
    assert ver["raw_scaler_recon_max_abs_err"].max() < 1e-5
    assert ver["replay_abs_diff_mape"].max() < 1e-4


def test_target_support_table() -> None:
    df = pd.read_csv(REPORTS / "DIA_TARGET_SUPPORT.csv")
    assert len(df) == 60
    assert set(df["domain"]) == set(dc.DOMAINS)
    assert set(df["target"]) == set(dc.TARGETS) | {"B1_B2_COMMON_COHORT"}


def test_e1_decomposition_and_mse_identities() -> None:
    main = pd.read_csv(REPORTS / "E1_MAIN_RESULTS.csv")
    assert main["decomp_max_abs_err"].max() < 1e-5
    assert main["pred_recon_max_abs_err"].max() < 1e-5

    for fname in (
        "E1_MAIN_RESULTS.csv",
        "E1_COMPONENT_INTERVENTIONS.csv",
        "E1_SCALE_SENSITIVITY.csv",
    ):
        df = pd.read_csv(REPORTS / fname)
        for tgt in dc.TARGETS:
            col = f"{tgt}_mse_decomp_diff"
            if col in df.columns:
                vals = df[col].dropna()
                if len(vals):
                    assert vals.max() < 1e-10, f"MSE decomp failed in {fname} for {tgt}"


def test_e2_e3_mse_identities() -> None:
    for fname in (
        "E2_MAIN_RESULTS.csv",
        "E2_SIGNED_VS_ABSOLUTE.csv",
        "E2_MATCHED_VS_UNMATCHED.csv",
        "E3_PROBE_RESULTS.csv",
        "E3_DIMENSION_CONTROL.csv",
        "E3_HEAD_COMPARISON.csv",
    ):
        df = pd.read_csv(REPORTS / fname)
        if "mse_decomp_diff" in df.columns:
            vals = df["mse_decomp_diff"].dropna()
            assert len(vals) > 0
            assert vals.max() < 1e-10, f"MSE identity violated in {fname}: max={vals.max()}"


def test_zero_target_leakage_in_probe_engine() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(80, 12))
    X_tr[0, 0] = np.nan
    y_tr = X_tr[:, 1] * 0.3 - 0.1 + rng.normal(scale=0.02, size=80)
    y_tr[0] = rng.normal()
    m_tr = np.ones(80, dtype=bool)
    X_va = rng.normal(size=(30, 12))
    y_va = X_va[:, 1] * 0.3 - 0.1
    m_va = np.ones(30, dtype=bool)
    d_va = np.array(["D1"] * 15 + ["D2"] * 15)

    X_te_a = rng.normal(size=(25, 12))
    X_te_b = rng.normal(loc=500.0, scale=100.0, size=(25, 12))

    prep_a = pe.prepare_source_train_transform(X_tr, m_tr, X_va, X_te_a, add_missing_masks=True, pca_dim=8)
    prep_b = pe.prepare_source_train_transform(X_tr, m_tr, X_va, X_te_b, add_missing_masks=True, pca_dim=8)
    np.testing.assert_array_equal(prep_a["X_tr"], prep_b["X_tr"])
    np.testing.assert_array_equal(prep_a["X_va"], prep_b["X_va"])
    assert prep_a["pca_tr_explained_var"] == pytest.approx(prep_b["pca_tr_explained_var"])

    for reg in ("Ridge", "LightGBM"):
        ra = pe.fit_select_and_predict(prep_a, y_tr, m_tr, y_va, m_va, d_va, regressor=reg)
        rb = pe.fit_select_and_predict(prep_b, y_tr, m_tr, y_va, m_va, d_va, regressor=reg)
        assert ra["best_params"] == rb["best_params"]
        assert ra["val_mae"] == pytest.approx(rb["val_mae"])


def test_metrics_edge_cases() -> None:
    yt = np.array([0.9, 0.9, 0.9, 0.9])
    yp = np.array([0.85, 0.87, 0.88, 0.91])
    m = dc.compute_target_metrics(yt, yp, include_mape=True)
    assert m["r2"] is None
    assert m["r2_within"] is None
    assert m["std_ratio"] is None
    assert m["pearson"] is None
    assert m["mse_decomp_diff"] < 1e-12


def test_hygiene_and_json_strictness() -> None:
    win_drive_pat = re.compile(r"[A-Za-z]:" + r"\\")
    ipv4_pat = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
    secret_tok = "".join(["chen-", "vlrlab"])

    files = list(REPORTS.glob("*")) + list(SCRIPTS.glob("*.py")) + [Path(__file__)]
    for p in files:
        if not p.is_file() or p.suffix in (".pkl", ".pt", ".npz"):
            continue
        txt = p.read_text(encoding="utf-8")
        assert not win_drive_pat.search(txt), f"Windows path leaked in {p.name}"
        assert secret_tok not in txt, f"Credential leaked in {p.name}"
        for m in ipv4_pat.finditer(txt):
            ip = m.group(0)
            if not ip.startswith("0.0."):
                raise AssertionError(f"IPv4-like string {ip} found in {p.name}")
        if p.suffix == ".json":
            json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
