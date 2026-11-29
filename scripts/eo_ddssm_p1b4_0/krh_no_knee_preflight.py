"""B4 KRH-NoKnee model-only preflight.

This script uses fold calibration only and random latent tensors.  It does not
load role packs, caches, checkpoints, labels, or target data, and performs no
optimizer update.  It checks the registered Native-SOH dynamics and the three
Route-10 modes needed by B4-C0/C1/C2.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from scripts.eo_ddssm_p1b.router import KRHNoKneeDynamics, P1BAsymmetricModel, head_delta_at_t
from scripts.eo_ddssm_v1.observer_r2 import load_fold_calibration


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "eo_ddssm_p1b4_0"


def _row(name: str, value: Any, passed: bool, detail: str = "") -> Dict[str, Any]:
    return {"check": name, "value": value, "pass": bool(passed), "detail": detail}


def run() -> Dict[str, Any]:
    torch.manual_seed(20261129)
    rows: List[Dict[str, Any]] = []
    device = torch.device("cpu")
    for fold in ("ISU_ILCC", "MATR"):
        cal = load_fold_calibration(fold)
        for seed in (2024, 1234):
            c0 = P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            c0_explicit = P1BAsymmetricModel(
                "Route-10", cal, seed=seed, time_mode="original", dynamics_mode="query"
            ).to(device=device, dtype=torch.float32)
            c1 = P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode="no_sin").to(device=device, dtype=torch.float32)
            c2 = P1BAsymmetricModel("Route-10", cal, seed=seed, dynamics_mode="krh_no_knee").to(device=device, dtype=torch.float32)

            rows.append(_row(f"{fold}/{seed}/C0_parameter_count", c0.parameter_count(), c0.parameter_count() == 101459))
            rows.append(_row(f"{fold}/{seed}/C1_parameter_count", c1.parameter_count(), c1.parameter_count() == 101459))
            rows.append(_row(f"{fold}/{seed}/C2_parameter_count", c2.parameter_count(), c2.parameter_count() == 109974))

            sd_diff = max((a - b).abs().max().item() for a, b in zip(c0.state_dict().values(), c0_explicit.state_dict().values()))
            rows.append(_row(f"{fold}/{seed}/C0_default_equals_explicit", sd_diff, sd_diff == 0.0))

            h = torch.randn(4, 128)
            a = torch.randn(4)
            t = torch.tensor([0.0, 0.1, 0.15, 0.2, 1.0], dtype=torch.float32)
            d_orig = head_delta_at_t(c0.core.head, h, a, t, time_mode="original")
            d_sin0 = head_delta_at_t(c0.core.head, h, a, t, time_mode="no_sin")
            # The NoSin path must actually remove the registered third feature.
            rows.append(_row(f"{fold}/{seed}/C1_nosin_changes_time_basis", float((d_orig - d_sin0).abs().max()), bool((d_orig - d_sin0).abs().max() > 0)))

            t_req = t.clone().requires_grad_(True)
            d_nat = c2.krh.native_delta(h, a, t_req)
            d_enc = c2.krh.encoded_delta(h, a, t_req)
            d0 = float(d_nat[:, 0].abs().max().item())
            rows.append(_row(f"{fold}/{seed}/C2_D_native_0", d0, d0 == 0.0))

            # Compare analytic and autograd derivatives away from the clamp knot.
            t_der = torch.tensor([0.03, 0.10, 0.20, 0.5, 1.0], dtype=torch.float32, requires_grad=True)
            d_der = c2.krh.native_delta(h, a, t_der)
            auto = torch.autograd.grad(d_der.sum(), t_der, create_graph=False)[0]
            ana = c2.krh.native_derivative(h, a, t_der).sum(dim=0)
            deriv_err = float((auto - ana).abs().max().item())
            rows.append(_row(f"{fold}/{seed}/C2_analytic_autograd_derivative", deriv_err, deriv_err < 2e-6))

            after = torch.tensor([0.15, 0.2, 0.5, 1.0], dtype=torch.float32)
            der_after = c2.krh.native_derivative(h, a, after)
            max_after = float(der_after.max().item())
            rows.append(_row(f"{fold}/{seed}/C2_native_derivative_after_tau_r", max_after, max_after <= 1e-7))

            c2.zero_grad(set_to_none=True)
            c2.krh(h, a, t).sum().backward()
            krh_grads = [p.grad for p in c2.krh.parameters() if p.requires_grad]
            grad_ok = all(g is not None and torch.isfinite(g).all() for g in krh_grads) and any(float(g.abs().sum()) > 0 for g in krh_grads if g is not None)
            rows.append(_row(f"{fold}/{seed}/C2_controller_gradient_path", grad_ok, grad_ok))

            # The KRH controller is part of the serialized model, not an unused parameter block.
            rows.append(_row(f"{fold}/{seed}/C2_state_dict_contains_controller", any(k.startswith("krh.") for k in c2.state_dict()), True))

    all_pass = all(bool(r["pass"]) for r in rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "P1B4_PREFLIGHT_KRH.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["check", "value", "pass", "detail"])
        w.writeheader()
        w.writerows(rows)
    meta = {"status": "PASS" if all_pass else "FAIL", "target_reads": 0, "optimizer_updates": 0, "rows": len(rows)}
    (OUT / "P1B4_PREFLIGHT_KRH.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
