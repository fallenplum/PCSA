"""P1-B4-0 frozen sin-time intervention.

This script performs source-validation-only inference on the four sealed
B3-C0 checkpoints. It never loads target roles and never updates parameters.
The intervention keeps the frozen H0 and endogenous a0 fixed while changing
only the six explicit time bases used by FutureReadoutHead.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import p1b2_diagnosis as p1b2
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_p1b3 import core as b3_c
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.shared_degradation_state_v1.data import read, sha


WORKTREE = Path(__file__).resolve().parents[1]
OUT_DIR = WORKTREE / "research" / "eo_ddssm_p1b4_0"
B3_CACHE = WORKTREE / ".cache" / "eo_ddssm_p1b3_rev2"
B1_CACHE = WORKTREE / ".cache" / "eo_ddssm_p1b"


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["status"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return sha(path)


def _basis(t: torch.Tensor, *, mode: str, cut_t: float | None = None) -> torch.Tensor:
    """Build the six bases, with sin globally zeroed or frozen after cut."""
    out = torch.stack(
        (
            t / 5.0,
            torch.log1p(t),
            torch.sin(t),
            -torch.expm1(-t / 0.15),
            -torch.expm1(-t / 0.5),
            -torch.expm1(-t / 2.0),
        ),
        dim=-1,
    )
    if mode == "no_sin":
        out[..., 2] = 0.0
    elif mode == "freeze_sin":
        if cut_t is None:
            raise ValueError("freeze_sin requires cut_t")
        # At and after the support boundary, hold the boundary value fixed.
        boundary = torch.sin(torch.as_tensor(cut_t, dtype=t.dtype, device=t.device))
        out[..., 2] = torch.where(t >= cut_t, boundary, out[..., 2])
    elif mode != "original":
        raise ValueError(mode)
    return out


def _eval_d(head: torch.nn.Module, h: torch.Tensor, a: torch.Tensor, t: torch.Tensor, *, mode: str, cut_t: float | None = None) -> torch.Tensor:
    """Native SOH delta D(t) for a fixed H0/a0 and selected time basis."""
    n, nt = t.shape
    phi = _basis(t, mode=mode, cut_t=cut_t)
    inp = torch.cat((h[:, None, :].expand(n, nt, -1), a[:, None, None].expand(n, nt, 1), phi), dim=-1)
    z = head.query_mlp(inp).squeeze(-1)
    t0 = torch.zeros((n, 1), dtype=t.dtype, device=t.device)
    phi0 = _basis(t0, mode=mode, cut_t=cut_t)
    inp0 = torch.cat((h[:, None, :], a[:, None, None], phi0), dim=-1)
    z0 = head.query_mlp(inp0).squeeze(-1)
    return 0.2 * (z - z0)


def _derivatives(head: torch.nn.Module, h: torch.Tensor, a: torch.Tensor, t1d: torch.Tensor, *, mode: str, cut_t: float | None = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = h.shape[0]
    tv = t1d[None, :].expand(n, -1).clone().detach().requires_grad_(True)
    d = _eval_d(head, h, a, tv, mode=mode, cut_t=cut_t)
    d1 = torch.autograd.grad(d.sum(), tv, create_graph=True)[0]
    d2 = torch.autograd.grad(d1.sum(), tv, create_graph=False)[0]
    return d.detach(), d1.detach(), d2.detach()


def _summary_row(unit: str, fold: str, seed: int, mode: str, cycles: np.ndarray, d: np.ndarray, d1: np.ndarray, d2: np.ndarray, support_t: float) -> Dict[str, object]:
    # Positive/negative ratios use the complete diagnostic grid. Negative
    # overshoot is the most negative derivative and the integrated negative
    # variation. These are descriptive mechanism quantities, not score claims.
    post = cycles > (support_t + 1e-12)
    dt = np.diff(cycles)
    neg = np.minimum(d1, 0.0)
    neg_area = float(np.trapz(-neg, cycles, axis=1).mean())
    post_change = d[:, -1] - d[:, np.where(post)[0][0]] if post.any() else np.zeros(d.shape[0])
    return {
        "unit": unit,
        "fold": fold,
        "seed": seed,
        "mode": mode,
        "grid_points": int(cycles.size),
        "support_boundary_t": float(support_t),
        "D_final_nat_mean": float(d[:, -1].mean()),
        "D_final_nat_p05": float(np.percentile(d[:, -1], 5)),
        "D_final_nat_p95": float(np.percentile(d[:, -1], 95)),
        "dD_dt_max_mean": float(d1.max(axis=1).mean()),
        "dD_dt_min_mean": float(d1.min(axis=1).mean()),
        "dD_dt_min_p05": float(np.percentile(d1.min(axis=1), 5)),
        "positive_slope_ratio": float((d1 > 0).mean()),
        "negative_slope_ratio": float((d1 < 0).mean()),
        "steep_negative_ratio_lt_m0p10": float((d1 < -0.10).mean()),
        "negative_variation_area_mean": neg_area,
        "post_support_change_nat_mean": float(post_change.mean()),
        "post_support_change_nat_abs_mean": float(np.abs(post_change).mean()),
        "d2_abs_mean": float(np.abs(d2).mean()),
    }


def _extract(model: r_mod.P1BAsymmetricModel, clean: Mapping[str, np.ndarray], device: torch.device) -> Dict[str, np.ndarray]:
    return p1b2._extract_both_views_summary_and_anchor(model, clean, device)


def run(device_name: str = "cpu", grid_max_cycle: int = 5000, grid_step: int = 5) -> None:
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    manifest = read(b3_c.SPLIT_MANIFEST_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    intervention_rows: List[Dict[str, object]] = []
    b1_rows: List[Dict[str, object]] = []
    b1_intervention_rows: List[Dict[str, object]] = []
    metadata: Dict[str, object] = {
        "target_reads": 0,
        "parameter_updates": 0,
        "training_units": 0,
        "base_branch": "codex/eo-ddssm-p1b3-rev2",
        "base_head": "cf4ef38844dfcbad80607f9368cebe1c0b9cb17d",
        "grid": {"cycle_min": 100, "cycle_max": grid_max_cycle, "step": grid_step},
        "b3_checkpoint_sha256": {},
    }
    for fold in p1a_c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        val_clean = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "val", "clean", lock))
        c_cut = int(manifest["folds"][fold]["c_cut_abs_cycle"])
        support_t = (c_cut - 100.0) / 1000.0
        cycles = np.arange(100, grid_max_cycle + 1, grid_step, dtype=np.int64)
        t1d = torch.tensor((cycles.astype(np.float32) - 100.0) / 1000.0, device=device)
        for seed in p1a_c.SEEDS:
            unit = f"{fold}__B3-C0__{seed}"
            pt = B3_CACHE / "fits" / unit / "selected.pt"
            metadata["b3_checkpoint_sha256"][unit] = sha(pt)
            model = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            model.core.load_state_dict(torch.load(pt, map_location=device, weights_only=False)["model"], strict=True)
            model.eval()
            with torch.no_grad():
                views = _extract(model, val_clean, device)
            h = torch.from_numpy(views["H0"]).to(device=device, dtype=torch.float32)
            a = torch.from_numpy(views["a0"]).to(device=device, dtype=torch.float32)
            with torch.enable_grad():
                d0, d10, d20 = _derivatives(model.core.head, h, a, t1d, mode="original")
                dn, d1n, d2n = _derivatives(model.core.head, h, a, t1d, mode="no_sin")
                df, d1f, d2f = _derivatives(model.core.head, h, a, t1d, mode="freeze_sin", cut_t=support_t)
            arrs = {"original": (d0, d10, d20), "no_sin": (dn, d1n, d2n), "freeze_sin": (df, d1f, d2f)}
            for mode, (d, d1, d2) in arrs.items():
                rows.append(_summary_row(unit, fold, seed, mode, cycles, d.cpu().numpy(), d1.cpu().numpy(), d2.cpu().numpy(), support_t))
            # Pairwise actual forward intervention and derivative differences.
            for mode, (d, d1, d2) in (("no_sin", (dn, d1n, d2n)), ("freeze_sin", (df, d1f, d2f))):
                dd = d - d0
                dd1 = d1 - d10
                intervention_rows.append({
                    "unit": unit, "fold": fold, "seed": seed, "mode": mode,
                    "max_abs_forward_delta_nat": float(dd.abs().max().item()),
                    "mean_abs_forward_delta_nat": float(dd.abs().mean().item()),
                    "final_forward_delta_nat_mean": float(dd[:, -1].mean().item()),
                    "post_support_forward_delta_nat_mean": float((dd[:, -1] - dd[:, np.searchsorted(cycles, c_cut + 1)]).mean().item()) if (c_cut + 1) <= grid_max_cycle else 0.0,
                    "max_abs_derivative_delta": float(dd1.abs().max().item()),
                    "mean_abs_derivative_delta": float(dd1.abs().mean().item()),
                })
            # P1-B1 Route-10 is a separate frozen reference. It is included
            # only to test whether the same NoSin intervention aggravates the
            # earlier negative-slope pattern. No target role is opened.
            b1_unit = f"{fold}__Route-10__{seed}"
            b1_pt = B1_CACHE / "p1b1_fits" / b1_unit / "selected.pt"
            if b1_pt.is_file():
                b1_model = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
                b1_model.core.load_state_dict(torch.load(b1_pt, map_location=device, weights_only=False)["model"], strict=True)
                b1_model.eval()
                b1_views = _extract(b1_model, val_clean, device)
                b1_h = torch.from_numpy(b1_views["H0"]).to(device=device, dtype=torch.float32)
                b1_a = torch.from_numpy(b1_views["a0"]).to(device=device, dtype=torch.float32)
                with torch.enable_grad():
                    b1_d0, b1_d10, b1_d20 = _derivatives(b1_model.core.head, b1_h, b1_a, t1d, mode="original")
                    b1_dn, b1_d1n, b1_d2n = _derivatives(b1_model.core.head, b1_h, b1_a, t1d, mode="no_sin")
                b1_rows.append(_summary_row(b1_unit, fold, seed, "original", cycles, b1_d0.cpu().numpy(), b1_d10.cpu().numpy(), b1_d20.cpu().numpy(), support_t))
                b1_rows.append(_summary_row(b1_unit, fold, seed, "no_sin", cycles, b1_dn.cpu().numpy(), b1_d1n.cpu().numpy(), b1_d2n.cpu().numpy(), support_t))
                b1_dd = b1_dn - b1_d0
                b1_dd1 = b1_d1n - b1_d10
                b1_intervention_rows.append({
                    "unit": b1_unit, "fold": fold, "seed": seed, "mode": "no_sin",
                    "max_abs_forward_delta_nat": float(b1_dd.abs().max().item()),
                    "mean_abs_forward_delta_nat": float(b1_dd.abs().mean().item()),
                    "final_forward_delta_nat_mean": float(b1_dd[:, -1].mean().item()),
                    "post_support_forward_delta_nat_mean": float((b1_dd[:, -1] - b1_dd[:, np.searchsorted(cycles, c_cut + 1)]).mean().item()) if (c_cut + 1) <= grid_max_cycle else 0.0,
                    "max_abs_derivative_delta": float(b1_dd1.abs().max().item()),
                    "mean_abs_derivative_delta": float(b1_dd1.abs().mean().item()),
                })
    rows_sha = _write_csv(OUT_DIR / "P1B4_SIN_INTERVENTION.csv", rows)
    int_sha = _write_csv(OUT_DIR / "P1B4_SIN_INTERVENTION_FORWARD_DELTA.csv", intervention_rows)
    b1_sha = _write_csv(OUT_DIR / "P1B4_SIN_INTERVENTION_P1B1.csv", b1_rows)
    b1_int_sha = _write_csv(OUT_DIR / "P1B4_SIN_INTERVENTION_P1B1_FORWARD_DELTA.csv", b1_intervention_rows)
    metadata["P1B4_SIN_INTERVENTION.csv_sha256"] = rows_sha
    metadata["P1B4_SIN_INTERVENTION_FORWARD_DELTA.csv_sha256"] = int_sha
    metadata["P1B4_SIN_INTERVENTION_P1B1.csv_sha256"] = b1_sha
    metadata["P1B4_SIN_INTERVENTION_P1B1_FORWARD_DELTA.csv_sha256"] = b1_int_sha
    (OUT_DIR / "P1B4_SIN_INTERVENTION_META.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "intervention_rows": len(intervention_rows), "p1b1_rows": len(b1_rows), "out": str(OUT_DIR), "csv_sha256": rows_sha, "p1b1_sha256": b1_sha}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--grid-max-cycle", type=int, default=5000)
    ap.add_argument("--grid-step", type=int, default=5)
    ns = ap.parse_args()
    run(device_name=ns.device, grid_max_cycle=ns.grid_max_cycle, grid_step=ns.grid_step)

