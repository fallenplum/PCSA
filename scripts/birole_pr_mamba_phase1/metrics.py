"""Metrics and error decomposition utilities for Bi-Role PR-Mamba Phase 1."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask > 0
    denom = valid.sum().clamp_min(1)
    diff = torch.where(valid, pred - target, torch.zeros_like(pred))
    return (diff * diff).sum() / denom


class Phase1MetricAccumulator:
    """Computes official point-weighted MAPE, fixed-100 battery-macro MAPE, MSE decomposition, and domain R^2."""

    def __init__(self) -> None:
        self.total_sq_sum = 0.0
        self.total_abs_sum = 0.0
        self.total_valid_pts = 0
        self.ape_sum = 0.0
        self.ape_pts = 0

        self.anchor_sq_sum = 0.0
        self.change_sq_sum = 0.0
        self.cross_sum = 0.0
        self.decomp_pts = 0

        # For per-battery macro metrics (e.g., on fixed S=100)
        self.battery_ape_sums: List[float] = []
        self.battery_mae_sums: List[float] = []

        # For per-domain R^2 on validation
        self.dom_pred_sum: Dict[str, float] = defaultdict(float)
        self.dom_tgt_sum: Dict[str, float] = defaultdict(float)
        self.dom_tgt_sq_sum: Dict[str, float] = defaultdict(float)
        self.dom_res_sq_sum: Dict[str, float] = defaultdict(float)
        self.dom_pts: Dict[str, int] = defaultdict(int)

    @torch.no_grad()
    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        pred_mask: torch.Tensor,
        anchor_slot: torch.Tensor,
        true_anchor_y: torch.Tensor,
        true_anchor_valid: torch.Tensor,
        datasets: Sequence[str],
    ) -> None:
        p = pred.detach().double()
        y = target.detach().double()
        m = pred_mask.detach() > 0
        err = p - y

        self.total_sq_sum += float(err[m].square().sum().item())
        self.total_abs_sum += float(err[m].abs().sum().item())
        self.total_valid_pts += int(m.sum().item())

        m_ape = m & (y > 0.01)
        if bool(m_ape.any()):
            self.ape_sum += float((err[m_ape].abs() / y[m_ape]).sum().item())
            self.ape_pts += int(m_ape.sum().item())

        # Decomposition: e_total = e_anchor + e_change
        pred_anc = p.gather(1, anchor_slot.clamp_min(0)[:, None]).squeeze(1)
        e_anc = pred_anc - true_anchor_y.double()          # [B]
        m_dec = m & true_anchor_valid[:, None]
        if bool(m_dec.any()):
            e_chg = err - e_anc[:, None]
            ea_exp = e_anc[:, None].expand_as(err)
            self.anchor_sq_sum += float(ea_exp[m_dec].square().sum().item())
            self.change_sq_sum += float(e_chg[m_dec].square().sum().item())
            self.cross_sum += float((2.0 * ea_exp[m_dec] * e_chg[m_dec]).sum().item())
            self.decomp_pts += int(m_dec.sum().item())

        # Per-sample battery macro & per-domain R^2 accumulation
        B = p.shape[0]
        for i in range(B):
            mi = m[i]
            cnt = int(mi.sum().item())
            if cnt == 0:
                continue
            ds = datasets[i]
            yi = y[i, mi]
            pi = p[i, mi]
            ei = pi - yi
            self.battery_mae_sums.append(float(ei.abs().mean().item()))
            mape_m = mi & (y[i] > 0.01)
            if bool(mape_m.any()):
                self.battery_ape_sums.append(float(((p[i, mape_m] - y[i, mape_m]).abs() / y[i, mape_m]).mean().item() * 100.0))

            self.dom_pred_sum[ds] += float(pi.sum().item())
            self.dom_tgt_sum[ds] += float(yi.sum().item())
            self.dom_tgt_sq_sum[ds] += float(yi.square().sum().item())
            self.dom_res_sq_sum[ds] += float(ei.square().sum().item())
            self.dom_pts[ds] += cnt

    def summarize(self) -> Dict[str, Any]:
        n = max(self.total_valid_pts, 1)
        nd = max(self.decomp_pts, 1)
        total_mse = self.total_sq_sum / n
        anchor_mse = self.anchor_sq_sum / nd
        change_mse = self.change_sq_sum / nd
        cross_term = self.cross_sum / nd

        domain_r2: Dict[str, Optional[float]] = {}
        for ds in sorted(self.dom_pts):
            k = self.dom_pts[ds]
            if k < 2:
                domain_r2[ds] = None
                continue
            mean_y = self.dom_tgt_sum[ds] / k
            ss_tot = self.dom_tgt_sq_sum[ds] - k * (mean_y ** 2)
            ss_res = self.dom_res_sq_sum[ds]
            domain_r2[ds] = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None

        overall_mean = sum(self.dom_tgt_sum.values()) / max(sum(self.dom_pts.values()), 1)
        overall_tot = sum(self.dom_tgt_sq_sum.values()) - sum(self.dom_pts.values()) * (overall_mean ** 2)
        overall_r2 = float(1.0 - self.total_sq_sum / overall_tot) if overall_tot > 1e-12 else None

        return {
            "official_mape_percent": 100.0 * self.ape_sum / max(self.ape_pts, 1),
            "macro_mape_percent": float(np.mean(self.battery_ape_sums)) if self.battery_ape_sums else 0.0,
            "mae": self.total_abs_sum / n,
            "rmse": float(np.sqrt(total_mse)),
            "total_mse": total_mse,
            "anchor_mse": anchor_mse,
            "change_mse": change_mse,
            "cross_term": cross_term,
            "decomp_identity_err": abs((self.total_sq_sum / nd) - (anchor_mse + change_mse + cross_term)) if self.decomp_pts > 0 else 0.0,
            "overall_r2": overall_r2,
            "domain_r2": domain_r2,
            "valid_points": self.total_valid_pts,
            "n_samples": len(self.battery_mae_sums),
        }
