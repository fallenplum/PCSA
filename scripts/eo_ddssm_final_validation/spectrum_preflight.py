"""Small source-only FreeSpectrum preflight for the frozen Route-10 model.

This command does not touch target roles.  It checks parameter-count and
initial-equivalence invariants and writes a compact CSV receipt.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from scripts.eo_ddssm_p1b.router import P1BAsymmetricModel
from scripts.eo_ddssm_p1a_p2a import common as p1a
from scripts.eo_ddssm_v1 import model_r3 as model_r3
from scripts.eo_ddssm_v1 import r1_pipeline as r1
from scripts.eo_ddssm_v1.observer_r2 import FICK_MU, SPECTRUM_EPS, load_fold_calibration


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["status"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(fold: str, seed: int, output: Path) -> list[dict[str, object]]:
    calibration = load_fold_calibration(fold)
    fixed = P1BAsymmetricModel("Route-10", calibration, seed=seed)
    free = P1BAsymmetricModel("Route-10", calibration, seed=seed, learnable_spectrum=True)
    fixed_count = fixed.parameter_count()
    free_count = free.parameter_count()
    delta = free.core.intra_encoder.observer.spectrum_delta.detach().cpu().numpy()
    _, r = free.core.intra_encoder.observer.spectrum_mu_and_r(
        dtype=torch.float32, device=torch.device("cpu")
    )
    r_np = r.detach().cpu().numpy()
    expected_delta = np.asarray(
        [math.log(math.expm1(FICK_MU[i] - FICK_MU[i - 1] - SPECTRUM_EPS)) for i in range(1, 5)],
        dtype=np.float32,
    )
    common = [name for name in fixed.state_dict() if name in free.state_dict()]
    max_common_diff = max(
        float(torch.max(torch.abs(fixed.state_dict()[name] - free.state_dict()[name])).item())
        for name in common
    )
    mu = np.sqrt(r_np) * float(FICK_MU[0])
    rows = [
        {
            "check": "fixed_parameter_count",
            "value": fixed_count,
            "expected": 101459,
            "pass": fixed_count == 101459,
        },
        {
            "check": "free_parameter_count",
            "value": free_count,
            "expected": 101463,
            "pass": free_count == 101463,
        },
        {
            "check": "free_delta_initialization",
            "value": float(np.max(np.abs(delta - expected_delta))),
            "expected": 1e-6,
            "pass": bool(np.max(np.abs(delta - expected_delta)) <= 1e-6),
        },
        {
            "check": "initial_common_state_equivalence",
            "value": max_common_diff,
            "expected": 0.0,
            "pass": max_common_diff == 0.0,
        },
        {
            "check": "spectrum_positive_ordered",
            "value": bool(np.isfinite(mu).all() and np.all(np.diff(mu) > 0.0) and np.all(r_np > 0.0)),
            "expected": True,
            "pass": bool(np.isfinite(mu).all() and np.all(np.diff(mu) > 0.0) and np.all(r_np > 0.0)),
        },
    ]
    # Use one authenticated source-validation cache row for the real forward
    # and gradient checks.  This is a preflight read only and never opens the
    # target role.
    r4_lock = p1a.read(p1a.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    val_cache = r1.load_cache(p1a.resolve_r1_static_cache_path(fold, "val", "clean", r4_lock))
    fixed.eval()
    free.train()
    fixed_in = model_r3.extract_arm_forward_inputs(val_cache, "M10", slice(0, 1), cutoff=100, device=torch.device("cpu"))
    free_in = model_r3.extract_arm_forward_inputs(val_cache, "M10", slice(0, 1), cutoff=100, device=torch.device("cpu"))
    with torch.no_grad():
        fixed_out = fixed(fixed_in, cutoff=100)
        free_out = free(free_in, cutoff=100)
    forward_diff = float(torch.max(torch.abs(fixed_out["queries"] - free_out["queries"])).item())
    rows.append({"check": "initial_forward_equivalence", "value": forward_diff, "expected": 1e-7, "pass": forward_diff <= 1e-7})
    free.zero_grad(set_to_none=True)
    grad_loss = free(free_in, cutoff=100)["queries"].square().mean()
    grad_loss.backward()
    grad = free.core.intra_encoder.observer.spectrum_delta.grad
    grad_norm = float(torch.linalg.vector_norm(grad).item()) if grad is not None else float("nan")
    rows.append({"check": "spectrum_gradient_finite_nonzero", "value": grad_norm, "expected": ">0", "pass": bool(np.isfinite(grad_norm) and grad_norm > 0.0)})
    _write(output, rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="ISU_ILCC")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = run(args.fold, args.seed, args.output)
    print({"status": "PASS" if all(bool(r["pass"]) for r in rows) else "FAIL", "output": str(args.output)})
    return 0 if all(bool(r["pass"]) for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
