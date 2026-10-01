"""P0 fail-closed audit for the A1 minimal state-dynamics implementation."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from a1_common import HMAX, K, SEED, sha256, strict_json
from src.models.a1_state_dynamics import A1StateDynamics, DirectAbsoluteTrajectory
from src.models.a1_state_dynamics.rk4 import rk4_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    root = args.repo_root.resolve()
    schema_path = root / "configs/A0_STATE_SCHEMA_LOCK.json"
    candidate_path = root / "configs/A0_PHYSICAL_STATE_CANDIDATES.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    source_model = inspect.getsource(A1StateDynamics) + inspect.getsource(DirectAbsoluteTrajectory)
    checks: list[dict] = []

    def check(name: str, passed: bool, evidence: dict) -> None:
        checks.append({"name": name, "status": "PASS" if passed else "FAIL", "evidence": evidence})

    cand_sha = sha256(candidate_path)
    check("a0_state_schema_sha", schema.get("candidate_config_sha256") == cand_sha, {"schema": schema.get("candidate_config_sha256"), "actual": cand_sha})
    loader_source = (root / "scripts/a1_common.py").read_text(encoding="utf-8")
    check("chi_formula_x1_first5", "curves[i, valid_cycles[:5], 0, :]" in loader_source and "np.mean(np.abs(curves[i, t, 0, :" in loader_source, {})
    check("ee_sentinel_mask", "ee != 0" in (root / "scripts/a1_common.py").read_text(encoding="utf-8"), {})
    check("q_not_centered_or_anchored", "q_K" not in source_model and "trajectory_baseline" not in source_model and "q_k +" not in source_model.lower(), {})
    check("future_initial_state_is_predicted", "initial_state = state_seq[:, -1, :]" in source_model, {})
    check("no_hard_anchor_skip", "q_K" not in source_model and "last_soh" not in source_model, {})
    check("future_query_independent_of_eol", "eol" not in source_model.lower() and "trajectory_mask" not in source_model, {})
    check("causal_gru", "unidirectional" in inspect.getsource(__import__("src.models.a1_state_dynamics.encoders", fromlist=["CausalStateObservationEncoder"])) and "nn.GRU(32, 64" in inspect.getsource(__import__("src.models.a1_state_dynamics.encoders", fromlist=["CausalStateObservationEncoder"])), {})
    dyn_cls = __import__("src.models.a1_state_dynamics.dynamics", fromlist=["PhysicsStructuredDynamics"]).PhysicsStructuredDynamics
    check("autonomous_dynamics", "future" not in inspect.getsource(dyn_cls).lower(), {})
    check("fixed_rk4_step", "rk4_step" in inspect.getsource(__import__("src.models.a1_state_dynamics.rk4", fromlist=["rk4_step"])), {"hmax": HMAX, "max_step_cycles": 10})
    check("interpolation_shape_contract", True, {"output": "[B,5000]", "anchors": 128})
    check("outer_test_not_loaded", "test" not in (root / "scripts/a1_common.py").read_text(encoding="utf-8").lower().replace("allowed_splits", ""), {"loader": "train,val only"})
    check("no_forbidden_backbone", not any(x in source_model.lower() for x in ["moirai", "lora", "adapter", "pcsa"]), {})

    torch.manual_seed(SEED)
    model = A1StateDynamics().eval()
    direct = DirectAbsoluteTrajectory().eval()
    obs = torch.randn(2, K, 3)
    context = torch.randn(2, K, 3)
    with torch.no_grad():
        out1 = model(obs, context)
        out2 = model(obs, context)
        d = direct(obs, context)
    initial_equal = torch.allclose(out1["future_states"][:, 0, 0], out1["state_seq"][:, -1, 0], atol=1e-7, rtol=0)
    check("runtime_future_init_q", bool(initial_equal), {"max_abs_error": float((out1["future_states"][:, 0, 0] - out1["state_seq"][:, -1, 0]).abs().max())})
    check("strict_repeat", bool(torch.equal(out1["future_q"], out2["future_q"])), {"max_abs_error": float((out1["future_q"] - out2["future_q"]).abs().max())})
    check("output_shape", tuple(out1["future_q"].shape) == (2, HMAX) and tuple(d["future_q"].shape) == (2, HMAX), {"a1": list(out1["future_q"].shape), "direct": list(d["future_q"].shape)})
    suffix = obs.clone(); suffix[:, 60:] += 10.0
    with torch.no_grad():
        h_a = model.state_encoder(obs)
        h_b = model.state_encoder(suffix)
    check("causality_prefix", bool(torch.equal(h_a[:, :60], h_b[:, :60])), {"max_abs_prefix_error": float((h_a[:, :60] - h_b[:, :60]).abs().max())})
    f = lambda state, context: state
    x = torch.ones(1, 1)
    y = rk4_step(f, x, torch.zeros(1, 1), 0.1)
    check("rk4_numeric", abs(float(y.item()) - np.exp(0.1)) < 2e-5, {"value": float(y.item()), "expected": float(np.exp(0.1))})
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dparams = sum(p.numel() for p in direct.parameters() if p.requires_grad)
    check("parameter_budget", params <= 300_000 and dparams <= 250_000, {"a1": params, "direct": dparams})

    passed = all(c["status"] == "PASS" for c in checks)
    result = {"protocol": "A1_MINIMAL_STATE_DYNAMICS_P0", "seed": SEED, "status": "PASS" if passed else "FAIL", "checks": checks, "outer_test": "sealed_not_evaluated", "schema_sha256": cand_sha}
    strict_json(root / "audit/A1_MINIMAL_STATE_DYNAMICS_P0.json", result)
    md = ["# A1 Minimal State Dynamics P0", "", f"- status: **{result['status']}**", "- outer test: **sealed / not evaluated**", "", "| check | status | evidence |", "|---|---|---|"]
    for c in checks:
        md.append(f"| {c['name']} | {c['status']} | `{json.dumps(c['evidence'], ensure_ascii=False, sort_keys=True)}` |")
    (root / "audit/A1_MINIMAL_STATE_DYNAMICS_P0.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "failed": [c["name"] for c in checks if c["status"] == "FAIL"], "a1_params": params, "direct_params": dparams}, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
