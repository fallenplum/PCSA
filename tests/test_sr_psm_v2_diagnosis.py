"""Regression, mathematical-identity, hygiene, and guardrail tests for SR-PSM V2-Diagnosis."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pandas as pd

from scripts.sr_psm_v2 import common as v2_c
from scripts.sr_psm_v2_diagnosis import common as dc
from scripts.sr_psm_v2_diagnosis.decide import ALLOWED_V3_DIRECTIONS


EXPECTED_18_FILES = (
    "DIAGNOSTIC_PROTOCOL.md",
    "INPUT_AUDIT.json",
    "DIAGNOSTIC_LOCK.json",
    "D1_MAIN_METRICS.csv",
    "D1_WINDOW_METRICS.csv",
    "D1_REGIME_METRICS.csv",
    "D1_PAIRED_STATISTICS.csv",
    "D2_GENERALIZATION_GAP.csv",
    "D2_SOURCE_DOMAIN_METRICS.csv",
    "D2_ANCHOR_PROBE.csv",
    "D2_DOMAIN_PROBE.csv",
    "D2_RATE_MAPPING.csv",
    "D2_RATE_SENSITIVITY.csv",
    "D2_FROZEN_INTERVENTIONS.csv",
    "TECHNICAL_CORRECTIONS.md",
    "FINAL_DIAGNOSIS_REPORT_ZH.md",
    "RESEARCH_DECISION.json",
    "REPRODUCE.md",
)


def test_all_18_deliverables_exist_under_5mb_and_hygiene_clean() -> None:
    drive_re = re.compile(r"[A-Za-z]:[/\\]")
    ipv4_re = re.compile(r"(?<![.\d])(?:\d{1,3}\.){3}\d{1,3}(?![.\d])")
    for fname in EXPECTED_18_FILES:
        p = dc.DIAG_RESEARCH_DIR / fname
        assert p.is_file(), f"Missing deliverable: {fname}"
        size = p.stat().st_size
        assert 0 < size < 5 * 1024 * 1024, f"Bad size for {fname}: {size}"
        text = p.read_text(encoding="utf-8")
        assert not drive_re.search(text), f"Drive path leak in {fname}"
        assert not ipv4_re.search(text), f"IPv4 literal leak in {fname}"
        assert "BLOCKED_" not in text, f"BLOCKED_ literal in {fname}"
        assert "NOT_RUN_SERVER" not in text, f"NOT_RUN_SERVER literal in {fname}"


def test_checkpoints_sha256_unchanged_and_historical_dirs_unmodified() -> None:
    audit = json.loads((dc.DIAG_RESEARCH_DIR / "INPUT_AUDIT.json").read_text(encoding="utf-8"))
    ckpts = audit["checkpoints"]
    assert len(ckpts) == 12
    for uname, meta in ckpts.items():
        p = v2_c.ROOT / meta["checkpoint_path"]
        assert p.is_file(), f"Missing checkpoint for {uname}"
        assert v2_c.sha256_file(p) == meta["checkpoint_sha256"], f"Checkpoint modified: {uname}"

    out = subprocess.check_output(
        ["git", "status", "--porcelain", "research/sr_psm_v2_idea_validation", "scripts/sr_psm_v2"],
        cwd=str(v2_c.ROOT),
        text=True,
    )
    assert out.strip() == "", f"Historical directories touched: {out}"


def test_d1_identities_and_post_hoc_markers() -> None:
    df = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D1_MAIN_METRICS.csv")
    assert len(df) == 100
    assert (df["identity_check_max_err"] == 0.0).all()
    assert (df["mse_identity_max_err"] <= 1e-12).all()
    assert (df["mul_vs_expD_max_diff"] <= 1e-5).all()
    assert (df["invalid_a1_count"] == 0).all()
    assert (df[df["split"] == "target"]["post_hoc_diagnostic"] == True).all()  # noqa: E712
    assert (df[df["split"] == "source_val"]["post_hoc_diagnostic"] == False).all()  # noqa: E712


def test_d2_source_schema_and_interventions_scale_invariance() -> None:
    src = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_SOURCE_DOMAIN_METRICS.csv")
    assert len(src) == 186
    for col in ("c0_cell_macro_MAPE", "c1_cell_macro_MAPE", "diff_c1_minus_c0_cell_macro_MAPE"):
        assert col in src.columns
    all_dom = src[src["domain"] == "ALL_DOMAINS"]
    assert all_dom["early_dl_mean"].isna().all()
    assert all_dom["true_future_log_rate_mean"].isna().all()

    interv = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_FROZEN_INTERVENTIONS.csv")
    assert len(interv) == 88
    assert (interv[interv["split"] == "target"]["post_hoc_diagnostic"] == True).all()  # noqa: E712
    scale_rows = interv[interv["intervention_family"] == "capacity_scale_perturbation"]
    assert len(scale_rows) == 32
    assert (scale_rows["mean_abs_delta_soh_4900"] <= 1e-5).all()
    assert scale_rows["full_macro_MAPE"].astype(str).str.startswith("NA (").all()


def test_research_decision_enum_sec10_and_guardrails() -> None:
    dec = json.loads((dc.DIAG_RESEARCH_DIR / "RESEARCH_DECISION.json").read_text(encoding="utf-8"))
    assert dec["v3_direction"]["recommended_direction"] in ALLOWED_V3_DIRECTIONS
    assert dec["v3_direction"]["recommended_direction"] == "ANCHOR_PROTECTION_NECESSARY_BUT_CHANGE_EVIDENCE_INSUFFICIENT"
    assert dec["post_hoc_diagnostic_for_all_target_metrics"] is True
    assert dec["new_deep_model_training_units"] == 0
    assert dec["optimizer_steps"] == 0
    assert dec["rwth_and_extended_domains_untouched"] is True
    assert dec["all_12_checkpoints_sha256_unchanged"] is True

    sec10_1 = dec["technical_corrections"]["sec_10_1_c1_params"]
    assert sec10_1["V2-C1"]["total_params"] == 74256
    assert sec10_1["V2-C1"]["connected_exact_zero_params"] == 2275
    assert sec10_1["V2-C1"]["task_gradient_nonzero_params"] == 71981
    assert sec10_1["V2-C2"]["task_gradient_nonzero_params"] == 74256
