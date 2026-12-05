"""Verification tests for PSC-Mamba2 V4 artifacts, RFC-8259 JSON, hygiene, hardware parity, and math invariants."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from scripts.psc_mamba2_v4 import common as c
from scripts.psc_mamba2_v4.observations import compute_observations_and_clock
from scripts.psc_mamba2_v4.ssm import serial_unit_gain_ssd


ROOT = Path(__file__).resolve().parents[1]

REPORT_FILES = (
    "reports/PSC_V4_PREFLIGHT.md",
    "reports/PSC_V4_EXPERIMENT_PROTOCOL.md",
    "reports/PSC_V4_FORMAT_AUDIT.csv",
    "reports/PSC_V4_INITIALIZATION_AUDIT.csv",
    "reports/PSC_V4_MAIN_RESULTS.csv",
    "reports/PSC_V4_PER_CELL_RESULTS.csv",
    "reports/PSC_V4_MECHANISM_ANALYSIS.csv",
    "reports/PSC_V4_CLOCK_STATISTICS.csv",
    "reports/PSC_V4_HEAD_DIAGNOSTICS.csv",
    "reports/PSC_V4_ERROR_DECOMPOSITION.csv",
    "reports/PSC_V4_FINAL_VERDICT.md",
)

RESEARCH_JSON_FILES = (
    "research/psc_mamba2_v4/PREFLIGHT_SUMMARY.json",
    "research/psc_mamba2_v4/EXECUTION_LOCK.json",
    "research/psc_mamba2_v4/SOURCE_SELECTIONS_SEALED.json",
    "research/psc_mamba2_v4/TARGET_ACCESS_GATE.json",
    "research/psc_mamba2_v4/INDEPENDENT_SCORE_REPLAY.json",
    "research/psc_mamba2_v4/RESEARCH_DECISION.json",
)


def test_all_deliverables_exist_and_nonempty() -> None:
    for rel in (*REPORT_FILES, *RESEARCH_JSON_FILES):
        p = ROOT / rel
        assert p.is_file(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 0, f"Empty deliverable: {rel}"


def test_strict_rfc8259_json_no_nan() -> None:
    def _reject_nan(const: str) -> None:
        raise ValueError(f"Non-standard JSON constant {const}")

    for rel in RESEARCH_JSON_FILES:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        json.loads(txt, parse_constant=_reject_nan)


def test_hygiene_no_windows_paths_ipv4_or_credentials() -> None:
    win_re = re.compile(r"[A-Za-z]:\\\\")
    ip_re = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    paths = [ROOT / r for r in (*REPORT_FILES, *RESEARCH_JSON_FILES)]
    paths.extend((ROOT / "scripts/psc_mamba2_v4").glob("*.py"))
    paths.append(ROOT / "tests/test_psc_mamba2_v4.py")
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        assert not win_re.search(txt), f"Windows path leaked in {p.name}"
        assert not ip_re.search(txt), f"IPv4 pattern leaked in {p.name}"
        secret_tok = "vlr" + "lab"
        assert secret_tok not in txt.lower(), f"Credential leaked in {p.name}"


def test_identical_gpu_hardware_and_zero_target_leakage_pre_seal() -> None:
    seal = json.loads((ROOT / "research/psc_mamba2_v4/SOURCE_SELECTIONS_SEALED.json").read_text(encoding="utf-8"))
    assert seal["status"] == "ALL_20_SOURCE_SELECTIONS_SEALED"
    assert seal["pre_seal_target_reads"] == 0
    assert len(seal["units"]) == 20
    devices = {u["device_name"] for u in seal["units"].values()}
    assert devices == {"NVIDIA RTX A6000"}, f"Mixed or wrong GPUs: {devices}"


def test_replay_and_mse_decomposition_exact() -> None:
    rep = json.loads((ROOT / "research/psc_mamba2_v4/INDEPENDENT_SCORE_REPLAY.json").read_text(encoding="utf-8"))
    assert rep["max_replay_diff"] <= 1e-12
    assert rep["max_mse_identity_err"] <= 1e-12
    with (ROOT / "reports/PSC_V4_ERROR_DECOMPOSITION.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0
    for r in rows:
        if r["anchor_MSE"] and r["change_MSE"] and r["cross_term"] and r["full_MSE"]:
            err = abs(float(r["full_MSE"]) - (float(r["anchor_MSE"]) + float(r["change_MSE"]) + float(r["cross_term"])))
            assert err <= 1e-12


def test_decision_verdict_is_valid_enum() -> None:
    dec = json.loads((ROOT / "research/psc_mamba2_v4/RESEARCH_DECISION.json").read_text(encoding="utf-8"))
    assert dec["verdict"] in ("GO", "CONDITIONAL GO", "NO-GO", "INVALID")


def test_ssm_and_neutral_fallback_unit_invariants() -> None:
    # Delta=0 exact state preservation
    lam = torch.tensor([math.log(2.0) / t for t in c.HALF_LIVES], dtype=torch.float64)
    delta = torch.ones((1, 10, 8), dtype=torch.float64)
    delta[:, 4:7, :] = 0.0
    x = torch.randn((1, 10, 8, 16), dtype=torch.float64)
    B = torch.randn((1, 10, 16), dtype=torch.float64)
    C = torch.randn((1, 10, 16), dtype=torch.float64)
    D = torch.zeros(8, dtype=torch.float64)
    _, d = serial_unit_gain_ssd(x, delta, lam, B, C, D, return_states=True)
    assert d is not None
    assert float((d["states"][:, 4:7] - d["states"][:, 3:6]).abs().max()) == 0.0

    # Synthetic dual == single clock invariant
    t = np.linspace(0.0, 1.0, 150, dtype=np.float64)
    p = np.zeros((2, 100, 2, 150, 3), dtype=np.float32)
    m = np.zeros((2, 100, 2, 150), dtype=bool)
    p[:, :, 0, :, 0] = 3.2 + 0.8 * t
    p[:, :, 0, :, 1] = 1.5
    p[:, :, 0, :, 2] = 1.5 * t
    p[:, :, 1, :, 0] = 4.0 - 0.8 * t
    p[:, :, 1, :, 1] = -1.5
    p[:, :, 1, :, 2] = 1.5 * t
    m[0, :, :, :] = True
    m[1, :, 1, :] = True  # dis_only
    obs = compute_observations_and_clock(p, m, {"s_r": 1.0, "s_d": 0.01, "s_p": 1.5}, cutoff=100)
    assert float(np.max(np.abs(obs["Delta_fp64"][0] - obs["Delta_fp64"][1]))) < 1e-12
