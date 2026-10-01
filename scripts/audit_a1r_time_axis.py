"""Synthetic and forensic time-axis audit for A1R."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from a1_common import HMAX, K, strict_json
from src.models.a1_state_dynamics.model import A1StateDynamics as LegacyA1
from src.models.a1r_state_dynamics.rk4 import rk4_step, rollout_physical_cycles


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1]); args = ap.parse_args(); root = args.repo_root.resolve()
    class ConstantField:
        def __call__(self, state, context):
            return torch.cat([torch.full_like(state[..., :1], 0.001), torch.zeros_like(state[..., 1:2])], dim=-1)

        def rates(self, state, context):
            d = torch.zeros_like(state[..., 0]); r = torch.full_like(d, 0.001); chi = torch.zeros_like(d)
            return d, r, chi

    field = ConstantField()
    init = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    context = torch.zeros(1, 24, dtype=torch.float64)
    states, _, tau = rollout_physical_cycles(field, init, context, hmax=HMAX, anchors=128, max_step=10)
    positions = np.linspace(0.0, HMAX - K - 1.0, 128)
    q_anchor = states[0, :, 0].numpy()
    q_full = np.interp(np.arange(HMAX - K), positions, q_anchor)
    checks = {
        "tau1": {"value": float(q_full[0]), "expected": 1.001, "abs_error": abs(float(q_full[0]) - 1.001)},
        "tau50": {"value": float(q_full[49]), "expected": 1.050, "abs_error": abs(float(q_full[49]) - 1.050)},
        "tau100": {"value": float(q_full[99]), "expected": 1.100, "abs_error": abs(float(q_full[99]) - 1.100)},
    }
    synthetic_pass = all(v["abs_error"] < 1e-5 for v in checks.values())
    legacy_source = inspect.getsource(LegacyA1)
    legacy = {"initial_state_is_state_seq_last": "initial_state = state_seq[:, -1, :]" in legacy_source, "legacy_rollout_has_tau0_state": "rollout_fixed_rk4" in legacy_source and "future_q" in legacy_source, "legacy_first_supervised_index": K}
    result = {"protocol": "A1R_TIME_AXIS_AUDIT", "status": "PASS" if synthetic_pass else "FAIL", "K": K, "HMAX": HMAX, "N_FUTURE": HMAX - K, "future_query_definition": "tau=1..4900 maps to full_q[:,100:5000]", "synthetic_constant_rate": checks, "legacy_a1_forensic": legacy, "new_step_unit": "physical_cycles", "new_one_cycle_step": 1.0, "max_rk4_step": 10}
    strict_json(root / "audit/A1R_TIME_AXIS_AUDIT.json", result)
    md = ["# A1R Time Axis Audit", "", f"- status: **{result['status']}**", "- contract: `tau=1..4900 -> full_q[:,100:5000]`", "- dynamics unit: `physical cycles`", "", "| query | value | expected | abs error |", "|---|---:|---:|---:|"]
    for k, v in checks.items(): md.append(f"| {k} | {v['value']:.10f} | {v['expected']:.10f} | {v['abs_error']:.3e} |")
    md += ["", "Legacy A1 was inspected as a historical negative implementation: its rollout exposed a tau=0 state at the full-output index zero while the first supervised target begins at absolute index K. A1R uses a separate future tensor of length 4900 and writes it to absolute indices K:5000.", ""]
    (root / "audit/A1R_TIME_AXIS_AUDIT.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if not synthetic_pass: raise SystemExit(1)


if __name__ == "__main__": main()
