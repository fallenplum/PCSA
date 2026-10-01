"""Fail-closed forensic audit for A1R before training."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import torch

from a1_common import K, SEED, sha256, strict_json
from src.models.a1r_state_dynamics import DirectStateAbsoluteR, StateDynamicsR
from src.models.a1r_state_dynamics.dynamics import PhysicalCycleDynamics
from src.models.a1r_state_dynamics.rk4 import rk4_step, rollout_physical_cycles


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1]); args = ap.parse_args(); root = args.repo_root.resolve()
    checks = []

    def check(name, passed, evidence=None): checks.append({"name": name, "status": "PASS" if passed else "FAIL", "evidence": evidence or {}})

    time_audit = json.loads((root / "audit/A1R_TIME_AXIS_AUDIT.json").read_text(encoding="utf-8"))
    check("time_axis_synthetic", time_audit.get("status") == "PASS", time_audit.get("synthetic_constant_rate"))
    dyn_source = inspect.getsource(PhysicalCycleDynamics)
    rk_source = inspect.getsource(__import__("src.models.a1r_state_dynamics.rk4", fromlist=["rollout_physical_cycles"]).rollout_physical_cycles)
    model_source = inspect.getsource(StateDynamicsR) + inspect.getsource(DirectStateAbsoluteR)
    common_source = (root / "scripts/a1r_common.py").read_text(encoding="utf-8")
    loader_source = (root / "scripts/a1_common.py").read_text(encoding="utf-8")
    shared_source = inspect.getsource(__import__("src.models.a1r_state_dynamics.model", fromlist=["_SharedA1R"])._SharedA1R)
    check("physical_cycle_units", "h_cycles" in inspect.getsource(rk4_step) and "1.0 / 5000" not in rk_source and "HMAX" not in dyn_source, {})
    check("future_axis_4900", "4900" in model_source and "full_q" not in model_source, {"future_shape": "[B,4900]"})
    check("dynamic_state_exactly_q_chi", "torch.stack([-d + r, chi_dot], dim=-1)" in dyn_source, {})
    check("z_static_context", "z_b = self.z_head(h[:, -1])" in inspect.getsource(__import__("src.models.a1r_state_dynamics.state_head", fromlist=["AssimilatedStateHead"]).AssimilatedStateHead) and "context = torch.cat([z_b, ee]" in shared_source, {})
    check("m2_observed_assimilation", 'obs[:, -1, 0]' in model_source and 'chi_last' in model_source and 'init_mode == "predicted"' in model_source, {})
    check("no_hard_output_anchor", "q_K" not in model_source and "residual" not in model_source.lower(), {})
    check("rate_scales_source_train_only", "source-train-only" in common_source and "q_rate_p95" in common_source, {})
    check("battery_equal_loss", "battery_equal_mse" in common_source, {})
    check("ee_masked_sentinel", "ee != 0" in loader_source and "ee_valid" in loader_source, {})
    check("leakage_no_eol_or_test", "eol_index" not in common_source and "allowed_splits: tuple[str, ...] = (\"train\", \"val\")" in loader_source, {})
    check("fixed_max_step", "max_step: int = 10" in inspect.getsource(__import__("src.models.a1r_state_dynamics.rk4", fromlist=["rollout_physical_cycles"]).rollout_physical_cycles), {})
    torch.manual_seed(SEED)
    obs = torch.randn(2, K, 3); ee = torch.randn(2, K, 3)
    m0 = DirectStateAbsoluteR().eval(); m1 = StateDynamicsR(0.01, 0.1, init_mode="predicted").eval(); m2 = StateDynamicsR(0.01, 0.1, init_mode="observed").eval()
    with torch.no_grad():
        o0 = m0(obs, ee); o1 = m1(obs, ee); o2 = m2(obs, ee)
    check("output_shapes", tuple(o0["future_q"].shape) == (2, 4900) and tuple(o1["future_q"].shape) == (2, 4900) and tuple(o2["future_q"].shape) == (2, 4900), {"M0": list(o0["future_q"].shape), "M1": list(o1["future_q"].shape), "M2": list(o2["future_q"].shape)})
    check("m2_initial_observed_exact", bool(torch.equal(o2["init_state"], obs[:, -1, :2])), {"max_abs_error": float((o2["init_state"] - obs[:, -1, :2]).abs().max())})
    params = {"M0": sum(p.numel() for p in m0.parameters()), "M1": sum(p.numel() for p in m1.parameters()), "M2": sum(p.numel() for p in m2.parameters())}
    check("small_parameter_budget", max(params.values()) <= 300_000, params)
    passed = all(x["status"] == "PASS" for x in checks)
    result = {"protocol": "A1R_FORENSIC_P0", "status": "PASS" if passed else "FAIL", "checks": checks, "seed": SEED, "outer_test": "sealed_not_evaluated"}
    strict_json(root / "audit/A1R_FORENSIC_P0.json", result)
    md = ["# A1R Forensic P0", "", f"- status: **{result['status']}**", "- outer test: **sealed / not evaluated**", "", "| check | status | evidence |", "|---|---|---|"]
    for c in checks: md.append(f"| {c['name']} | {c['status']} | `{json.dumps(c['evidence'], ensure_ascii=False, sort_keys=True)}` |")
    (root / "audit/A1R_FORENSIC_P0.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "failed": [x["name"] for x in checks if x["status"] == "FAIL"], "params": params}, ensure_ascii=False))
    if not passed: raise SystemExit(1)


if __name__ == "__main__": main()
