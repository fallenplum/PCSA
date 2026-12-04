"""Automated audit & deliverable integrity tests for OC-Mamba V3."""
from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = ROOT / "research" / "oc_mamba_v3_mechanism_validation"

DELIVERABLES_21 = [
    "ARCHITECTURE_SPEC.md",
    "HISTORICAL_EVIDENCE_AUDIT.md",
    "EXECUTION_LOCK.json",
    "PREFLIGHT_REPORT_ZH.md",
    "ANCHOR_FREEZE_AUDIT.json",
    "PARAMETER_PARITY_AUDIT.json",
    "SOURCE_SELECTIONS_SEALED.json",
    "TARGET_ACCESS_GATE.json",
    "MAIN_METRICS.csv",
    "ANCHOR_CHANGE_DECOMPOSITION.csv",
    "WINDOW_REGIME_METRICS.csv",
    "PHYSICAL_STATE_FIDELITY.csv",
    "INNOVATION_GAIN_DISTRIBUTION.csv",
    "FROZEN_STATE_INTERVENTIONS.csv",
    "RATE_CORRELATION.csv",
    "PAIRED_STATISTICS.csv",
    "TRAINING_COST.csv",
    "INDEPENDENT_SCORE_REPLAY.json",
    "FINAL_REPORT_ZH.md",
    "RESEARCH_DECISION.json",
    "REPRODUCE.md",
]

JSON_FILES = [f for f in DELIVERABLES_21 if f.endswith(".json")]
CSV_FILES = [f for f in DELIVERABLES_21 if f.endswith(".csv")]

WIN_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:[/\\]")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _strict_load_json(path: Path):
    def _reject(val: str):
        raise ValueError(f"Non-RFC8259 JSON constant {val!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def test_all_21_deliverables_exist_and_under_5mb() -> None:
    for fname in DELIVERABLES_21:
        p = RESEARCH_DIR / fname
        assert p.is_file(), f"Missing deliverable: {p}"
        size = p.stat().st_size
        assert 0 < size < 5 * 1024 * 1024, f"Deliverable {fname} size out of range: {size}"


def test_strict_json_and_hygiene() -> None:
    for jname in JSON_FILES:
        doc = _strict_load_json(RESEARCH_DIR / jname)
        assert isinstance(doc, dict)

    for fname in DELIVERABLES_21:
        text = (RESEARCH_DIR / fname).read_text(encoding="utf-8")
        assert not WIN_PATH_RE.search(text), f"Windows drive letter found in {fname}"
        assert not IPV4_RE.search(text), f"IPv4 literal found in {fname}"
        assert "BLOCKED_" not in text, f"BLOCKED_ marker found in {fname}"
        assert "NOT_RUN_SERVER" not in text, f"NOT_RUN_SERVER marker found in {fname}"


def test_anchor_freeze_parameter_parity_and_gates() -> None:
    anc_audit = _strict_load_json(RESEARCH_DIR / "ANCHOR_FREEZE_AUDIT.json")
    assert anc_audit["pass"] is True
    assert anc_audit["max_anchor_diff_across_all_cutoffs"] <= 1e-6
    assert anc_audit["max_a0_cond_diff_across_all_cutoffs"] <= 1e-6

    par_audit = _strict_load_json(RESEARCH_DIR / "PARAMETER_PARITY_AUDIT.json")
    assert par_audit["pass"] is True
    assert par_audit["trainable_params_A1"] == 25780
    assert par_audit["trainable_params_A2"] == 25780
    assert par_audit["frozen_anchor_params"] == 101459
    for unit_info in par_audit["units"].values():
        assert unit_info["a1_eq_a2_init_sha256"] is True
        for arm in ("V3-A1", "V3-A2"):
            assert unit_info["grad_audit"][arm]["task_gradient_nonzero_params"] == 25780

    seal = _strict_load_json(RESEARCH_DIR / "SOURCE_SELECTIONS_SEALED.json")
    assert seal["status"] == "ALL_12_SOURCE_SELECTED"
    assert seal["target_reads"] == 0
    assert seal["units_total"] == 12
    assert seal["new_trained_units"] == 8
    assert seal["reused_a0_units"] == 4
    assert seal["max_new_source_replay_diff"] <= 5e-5

    gate = _strict_load_json(RESEARCH_DIR / "TARGET_ACCESS_GATE.json")
    assert gate["gate_status"] == "OPENED_ONCE_AFTER_SOURCE_SELECTION_SEAL"
    assert gate["target_optimizer_updates"] == 0
    assert gate["rwth_or_extended_domains_accessed"] is False

    replay = _strict_load_json(RESEARCH_DIR / "INDEPENDENT_SCORE_REPLAY.json")
    assert replay["max_replay_diff"] <= 1e-10


def test_csv_integrity_and_mse_identity() -> None:
    for cname in CSV_FILES:
        with (RESEARCH_DIR / cname).open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) > 0, f"Empty CSV: {cname}"

    with (RESEARCH_DIR / "ANCHOR_CHANGE_DECOMPOSITION.csv").open("r", encoding="utf-8", newline="") as f:
        drows = list(csv.DictReader(f))
    unit_rows = [r for r in drows if r["summary_type"] == "unit"]
    assert len(unit_rows) == 24  # 12 units x 2 splits
    for r in unit_rows:
        assert float(r["max_identity_err"]) <= 1e-12
        assert float(r["max_anchor_diff_vs_A0"]) <= 1e-6

    with (RESEARCH_DIR / "PHYSICAL_STATE_FIDELITY.csv").open("r", encoding="utf-8", newline="") as f:
        frows = list(csv.DictReader(f))
    assert any("holdout_61_100_d_vs_lk_pearson" in r for r in frows)
    assert any("holdout_alt_d_vs_lk_pearson" in r for r in frows)

    decision = _strict_load_json(RESEARCH_DIR / "RESEARCH_DECISION.json")
    assert decision["rwth_or_extended_domains_touched"] is False
    assert isinstance(decision["MECHANISM_SUPPORTED"], bool)
    assert isinstance(decision["OVERALL_MODEL_COMPETITIVE"], bool)
    assert "physical_state_bypass_check" in decision


def test_historical_directories_unmodified() -> None:
    proc = subprocess.run(
        [
            "git",
            "status",
            "--untracked-files=no",
            "--short",
            "research/eo_ddssm_p1b",
            "research/eo_ddssm_final_validation",
            "research/sr_psm_v2_idea_validation",
            "research/sr_psm_v2_diagnosis",
            "scripts/eo_ddssm_p1b",
            "scripts/eo_ddssm_v1",
            "scripts/sr_psm_v2",
            "scripts/sr_psm_v2_diagnosis",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"Historical files modified:\n{proc.stdout}"
