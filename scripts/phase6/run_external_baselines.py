"""Phase 6 Section 5: External Strong Baselines Parallel Runner.

Reuses vendored models under baselines/BatteryMFormer/models/ cleanly adapted to the
exact V10 4-prefix (S in {10, 25, 50, 100}) full-life trajectory forecasting protocol:
  - BatteryMFormer (BatteryMFormer.py, aging_condition_embedding=0, no Qwen3 leakage)
  - TimeMixer++ (TimeMixerPP.py, multi-scale MixerBlocks, 4-prefix masked)
  - CPTransformer (CPTransformer.py, current_voltage)
  - CPTransformer-SI (CPTransformer.py, soh_to_soh with explicit causal attention mask)
  - CPTransformer-FM (CPTransformerFM.py, current_voltage + SOH/CE/EE)
  - IC2ML (IC2ML.py, 150-pt discharge curve capacity increment, causal S-masked)

Strictly enforces:
  - Sealed test set (test_accessed == False).
  - Zero future leakage: all inputs at cycles > S are zeroed & masked before forward().
  - Train-fold-only channel standardization.
  - Anchor-compatible delta conversion: delta[h-1] = pred[S + h - 1] - a_S so
    evaluate_delta_at_S_exact reconstructs exact pred[c - 1] = a_S + delta[c - S - 1].
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    build_raw_r3_and_seq,
    compute_ordered_id_sha256,
    compute_run_config_hash,
    load_phase6_bundle,
    measure_flops_torch_module,
    resolve_and_verify_device,
    save_verified_prediction_npz,
    set_strict_fp32_determinism,
    validate_cached_prediction_npz,
    write_strict_json,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

VENDOR_DIR = REPO_ROOT / "baselines" / "BatteryMFormer"
BASELINES_JSON = REPO_ROOT / "configs" / "baselines.json"

EXTERNAL_ARMS: Tuple[str, ...] = (
    "BatteryMFormer",
    "TimeMixer++",
    "CPTransformer",
    "CPTransformer-SI",
    "CPTransformer-FM",
    "IC2ML",
)


def _load_vendor_model_cls(module_name: str):
    vendor_str = str(VENDOR_DIR)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)
    # Prevent models/__init__.py from importing unrelated models (e.g. TimeBridge -> einops)
    import types
    if "models" not in sys.modules:
        pkg = types.ModuleType("models")
        pkg.__path__ = [str(VENDOR_DIR / "models")]
        sys.modules["models"] = pkg
    # SelfAttention_Family imports unused reformer_pytorch.LSHSelfAttention at top level.
    try:
        import reformer_pytorch  # noqa: F401
    except ImportError:
        stub = types.ModuleType("reformer_pytorch")
        stub.LSHSelfAttention = nn.Identity
        sys.modules["reformer_pytorch"] = stub
    key = f"_phase6_vendor_{module_name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, VENDOR_DIR / "models" / f"{module_name}.py")
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed loading {module_name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key].Model


def _safe_attn_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    """Create [B, 1, L, L] boolean mask (True = masked) with dummy fallback at pos 0 if row empty."""
    B, L = valid_mask.shape
    safe = valid_mask.clone()
    empty = ~safe.any(dim=-1)
    safe[empty, 0] = True
    return (~safe)[:, None, None, :].expand(B, 1, L, L)


class BaselineAdapter(nn.Module):
    """Unified multi-prefix causal wrapper around vendored SOH forecasting architectures."""

    def __init__(self, arm: str, seed: int = 42) -> None:
        super().__init__()
        if arm not in EXTERNAL_ARMS:
            raise ValueError(f"Unknown external baseline: {arm!r}")
        self.arm = arm
        orig = json.loads(BASELINES_JSON.read_text(encoding="utf-8-sig"))
        common = dict(orig["common"])

        with isolated_cpu_seed(seed):
            if arm == "BatteryMFormer":
                cfg = {
                    **common,
                    **orig["BatteryMFormer"],
                    "task_name": "soh_forecast",
                    "input_mode": "current_voltage",
                    "seq_len": 1,
                    "activation": "gelu",
                    "factor": 1,
                    "dropout": 0.1,
                    "d_llm": 1024,
                    "enc_in": 3,
                    "stride": orig["BatteryMFormer"]["kernel_size"],
                    "phase4_trajectory_only": True,
                }
                cls = _load_vendor_model_cls("BatteryMFormer")
                self.net = cls(SimpleNamespace(**cfg))
                if hasattr(self.net, "life_predictor"):
                    del self.net.life_predictor
                self.cfg_dict = cfg

            elif arm == "TimeMixer++":
                cfg = {
                    **common,
                    "task_name": "long_term_forecast",
                    "input_mode": "current_voltage",
                    "seq_len": 1,
                    "label_len": 48,
                    "d_model": 64,
                    "d_ff": 128,
                    "n_heads": 4,
                    "e_layers": 2,
                    "down_sampling_layers": 2,
                    "down_sampling_window": 2,
                    "down_sampling_method": "avg",
                    "channel_independence": 1,
                    "channel_mixing": False,
                    "num_kernels": 4,
                    "top_k": 2,
                    "dropout": 0.1,
                }
                cls = _load_vendor_model_cls("TimeMixerPP")
                self.net = cls(SimpleNamespace(**cfg))
                self.cfg_dict = cfg

            elif arm == "CPTransformer":
                cfg = {
                    **common,
                    **orig["CPTransformer"],
                    "task_name": "soh_forecast",
                    "input_mode": "current_voltage",
                    "seq_len": 1,
                    "activation": "gelu",
                    "factor": 1,
                }
                cls = _load_vendor_model_cls("CPTransformer")
                self.net = cls(SimpleNamespace(**cfg))
                del self.net.soh_embed, self.net.soh_output_projection, self.net.decomposition
                self.cfg_dict = cfg

            elif arm == "CPTransformer-SI":
                cfg = {
                    **common,
                    **orig["CPTransformer"],
                    "task_name": "soh_forecast",
                    "input_mode": "soh_to_soh",
                    "seq_len": 1,
                    "activation": "gelu",
                    "factor": 1,
                }
                cls = _load_vendor_model_cls("CPTransformer")
                self.net = cls(SimpleNamespace(**cfg))
                del self.net.intra_flatten, self.net.intra_embed, self.net.intra_MLP, self.net.output_projection, self.net.decomposition
                self.cfg_dict = cfg

            elif arm == "CPTransformer-FM":
                cfg = {
                    **common,
                    **orig["CPTransformer"],
                    "task_name": "soh_forecast",
                    "input_mode": "current_voltage",
                    "seq_len": 1,
                    "activation": "gelu",
                    "factor": 1,
                }
                cls = _load_vendor_model_cls("CPTransformerFM")
                self.net = cls(SimpleNamespace(**cfg))
                del self.net.soh_embed, self.net.soh_output_projection, self.net.decomposition
                self.cfg_dict = cfg

            elif arm == "IC2ML":
                cfg = {
                    "context": PREFIX_LEN,
                    "horizon": MAX_TARGET_LEN,
                    "charge_discharge_length": 300,
                    "d_ff": 128,
                }
                cls = _load_vendor_model_cls("IC2ML")
                self.net = cls(SimpleNamespace(**cfg))
                self.cfg_dict = cfg

    def forward_at_prefix(
        self,
        curves: torch.Tensor,     # [B, 100, 3, 300]
        soc: torch.Tensor,        # [B, 100, 300]
        soh_in: torch.Tensor,     # [B, 100]
        ce_ee: torch.Tensor,      # [B, 100, 2]
        mask: torch.Tensor,       # [B, 100] bool
        S: int,
    ) -> Dict[str, torch.Tensor]:
        """Strictly zero and mask all cycles >= S before running the baseline forward pass."""
        B = curves.shape[0]
        dev = curves.device
        # Causal truncation mask: True ONLY for t < S and originally valid
        c_idx = torch.arange(PREFIX_LEN, device=dev)[None, :] < int(S)
        m_S = mask & c_idx  # [B, 100] bool
        m_f = m_S.float()
        m_4d = m_f[:, :, None, None]

        c_S = curves * m_4d
        soc_S = soc * m_f[:, :, None]
        soh_S = (soh_in * m_f).unsqueeze(-1)     # [B, 100, 1]
        ce_S = ce_ee * m_f[:, :, None]           # [B, 100, 2]

        if self.arm == "BatteryMFormer":
            # Keep original graph with zero aging_condition_embedding (no Qwen3 leakage!)
            cond = curves.new_zeros(B, 1, 1024)
            cond_e = self.net.aging_condition_embed(cond)
            four_c = torch.cat([c_S, soc_S.unsqueeze(2)], dim=2)
            soc_x = self.net.soc_patch_encoder(four_c, m_f)
            x = self.net.intra_embed(self.net.intra_flatten(four_c))
            for mlp in self.net.intra_MLP:
                x = mlp(x)
            x = self.net.feature_embed(torch.cat([soh_S, ce_S], dim=-1)) + x
            src = torch.cat([x, soc_x], dim=1)
            src = self.net.source_norm(self.net.pe(src) + src)
            # Safe patch mask: preserve original patch availability tied to observed cycles
            patch_valid = torch.ones(B, soc_x.shape[1], dtype=torch.bool, device=dev)
            cross_m = _safe_attn_mask(torch.cat([m_S, patch_valid], dim=1))[:, :, :1, :].expand(B, 1, self.net.num_query, -1)
            q_in = self.net.learnable_queries.unsqueeze(0).expand(B, -1, -1) + self.net.aging_condition_query_linear(cond_e)
            dec = self.net.decoder(q_in, src, condition_embed=cond_e, cross_mask=cross_m)
            mq = self.net._unit_norm_keep_dir(self.net.query_generator(dec))
            mem = self.net._unit_norm_keep_dir(self.net.M_val)
            alpha = self.net.compute_sparse_attention(mq, mem, k=self.net.top_k)
            v_mem = alpha @ mem
            out_proj = self.net.output_projection(dec.reshape(B, -1))
            gate = self.net.gating_network(torch.cat([out_proj, v_mem], dim=-1))
            pred = self.net.output_extrapolation(out_proj + gate * v_mem)
            return {"pred": pred, "v_mem": v_mem}

        if self.arm == "TimeMixer++":
            # Mask inactive cycles and pass through CycleEncoder + multi-scale MixerBlocks
            pred = self.net.forecast_soh_from_curves(c_S, m_f)
            return {"pred": pred}

        if self.arm == "CPTransformer":
            x = self.net.intra_embed(self.net.intra_flatten(c_S))
            for blk in self.net.intra_MLP:
                x = blk(x)
            x = self.net.pe(x) + x
            attn_m = _safe_attn_mask(m_S)
            enc_out, _ = self.net.encoder(x, attn_mask=attn_m)
            pred = self.net.output_projection(enc_out.reshape(B, -1))
            return {"pred": pred}

        if self.arm == "CPTransformer-SI":
            x = self.net.soh_embed(soh_S)
            x = self.net.pe(x) + x
            attn_m = _safe_attn_mask(m_S)
            enc_out, _ = self.net.encoder(x, attn_mask=attn_m)
            pred = self.net.soh_output_projection(enc_out.reshape(B, -1))
            return {"pred": pred}

        if self.arm == "CPTransformer-FM":
            pred = self.net.forecast_feature_matched(c_S, m_f, soh_S, ce_S)
            return {"pred": pred}

        # IC2ML: discharge capacity increment slice [:, :, 2, 150:300] (strictly S-masked)
        cap_inc = c_S[:, :, 2, 150:300]  # [B, 100, 150]
        soh_cyc, traj, _ = self.net(cap_inc, m_f)
        return {"pred": traj, "soh_cyc": soh_cyc, "m_S": m_S}

    def training_aux_loss(
        self,
        out: Dict[str, torch.Tensor],
        tgt_soh: torch.Tensor,   # [B, 5000]
        tgt_valid: torch.Tensor, # [B, 5000] bool
        soh_in_raw: torch.Tensor,# [B, 100] unnormalized legal SOH
    ) -> torch.Tensor:
        if self.arm == "BatteryMFormer":
            clean = torch.where(tgt_valid, tgt_soh, 0.0)
            emb = self.net._unit_norm_keep_dir(self.net.trajectory_encoder(clean))
            rec = self.net.trajectory_decoder(emb)
            rec_loss = (torch.where(tgt_valid, (rec - clean).square(), 0.0).sum()) / tgt_valid.sum().clamp_min(1.0)
            v = F.normalize(out["v_mem"].float(), dim=-1, eps=1e-8)
            t = F.normalize(emb.float(), dim=-1, eps=1e-8)
            valid_samp = tgt_valid.any(dim=-1)
            align = torch.where(valid_samp, 1.0 - (v * t).sum(dim=-1), 0.0).sum() / valid_samp.sum().clamp_min(1.0)
            # Scaled to keep gradients well-behaved alongside main trajectory MSE
            return 0.1 * rec_loss + 0.05 * align
        if self.arm == "IC2ML":
            m_S = out["m_S"]
            return 0.1 * (torch.where(m_S, (out["soh_cyc"] - soh_in_raw).square(), 0.0).sum() / m_S.sum().clamp_min(1.0))
        return out["pred"].sum() * 0.0


def prepare_baseline_fold_tensors(
    sp_tr: Dict[str, Any],
    sp_ev: Dict[str, Any],
    tr_idx: Optional[np.ndarray],
    ev_idx: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Fit channel-wise standardization strictly on tr_idx valid observations."""
    n_tr = len(sp_tr["file_name"])
    n_ev = len(sp_ev["file_name"])
    ts = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    es = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    c_tr = sp_tr["b0_curves"].numpy()[ts].astype(np.float64)
    c_ev = sp_ev["b0_curves"].numpy()[es].astype(np.float64)
    soc_tr = sp_tr["b0_soc"].numpy()[ts].astype(np.float32)
    soc_ev = sp_ev["b0_soc"].numpy()[es].astype(np.float32)
    m_tr = sp_tr["b0_mask"].numpy()[ts].astype(bool)
    m_ev = sp_ev["b0_mask"].numpy()[es].astype(bool)
    soh_raw_tr = sp_tr["b0_soh_causal"].numpy()[ts].astype(np.float64)
    soh_raw_ev = sp_ev["b0_soh_causal"].numpy()[es].astype(np.float64)
    ce_tr = sp_tr["b0_ce_ee"].numpy()[ts].astype(np.float64)
    ce_ev = sp_ev["b0_ce_ee"].numpy()[es].astype(np.float64)

    # Standardize each curve channel [0..2] over valid training cycles
    cn_tr = np.zeros_like(c_tr, dtype=np.float32)
    cn_ev = np.zeros_like(c_ev, dtype=np.float32)
    for ch in range(3):
        m_ch_t = m_tr[:, :, None] & np.isfinite(c_tr[:, :, ch, :])
        m_ch_e = m_ev[:, :, None] & np.isfinite(c_ev[:, :, ch, :])
        vals = c_tr[:, :, ch, :][m_ch_t]
        mu = float(np.mean(vals)) if vals.size > 0 else 0.0
        sd = max(float(np.std(vals)) if vals.size > 0 else 1.0, 1e-6)
        cn_tr[:, :, ch, :] = np.where(m_ch_t, (c_tr[:, :, ch, :] - mu) / sd, 0.0).astype(np.float32)
        cn_ev[:, :, ch, :] = np.where(m_ch_e, (c_ev[:, :, ch, :] - mu) / sd, 0.0).astype(np.float32)

    # Standardize SOH input and CE/EE strictly on training valid cycles (robust clip on CE/EE outliers)
    sv = soh_raw_tr[m_tr & np.isfinite(soh_raw_tr)]
    mu_s = float(np.mean(sv)) if sv.size > 0 else 0.9
    sd_s = max(float(np.std(sv)) if sv.size > 0 else 0.1, 1e-6)
    soh_n_tr = np.where(m_tr & np.isfinite(soh_raw_tr), (soh_raw_tr - mu_s) / sd_s, 0.0).astype(np.float32)
    soh_n_ev = np.where(m_ev & np.isfinite(soh_raw_ev), (soh_raw_ev - mu_s) / sd_s, 0.0).astype(np.float32)

    ce_n_tr = np.zeros_like(ce_tr, dtype=np.float32)
    ce_n_ev = np.zeros_like(ce_ev, dtype=np.float32)
    for k in range(2):
        vk = ce_tr[:, :, k][m_tr & np.isfinite(ce_tr[:, :, k])]
        lo, hi = (float(np.percentile(vk, 1.0)), float(np.percentile(vk, 99.0))) if vk.size > 0 else (0.0, 2.0)
        vk_c = np.clip(vk, lo, hi)
        mu_k = float(np.mean(vk_c)) if vk_c.size > 0 else 1.0
        sd_k = max(float(np.std(vk_c)) if vk_c.size > 0 else 0.1, 1e-6)
        ce_n_tr[:, :, k] = np.where(m_tr & np.isfinite(ce_tr[:, :, k]), (np.clip(ce_tr[:, :, k], lo, hi) - mu_k) / sd_k, 0.0).astype(np.float32)
        ce_n_ev[:, :, k] = np.where(m_ev & np.isfinite(ce_ev[:, :, k]), (np.clip(ce_ev[:, :, k], lo, hi) - mu_k) / sd_k, 0.0).astype(np.float32)

    return {
        "curves_tr": torch.from_numpy(cn_tr),
        "curves_ev": torch.from_numpy(cn_ev),
        "soc_tr": torch.from_numpy(soc_tr),
        "soc_ev": torch.from_numpy(soc_ev),
        "mask_tr": torch.from_numpy(m_tr),
        "mask_ev": torch.from_numpy(m_ev),
        "soh_in_tr": torch.from_numpy(soh_n_tr),
        "soh_in_ev": torch.from_numpy(soh_n_ev),
        "soh_raw_tr": torch.from_numpy(np.where(m_tr, soh_raw_tr, 0.0).astype(np.float32)),
        "ce_tr": torch.from_numpy(ce_n_tr),
        "ce_ev": torch.from_numpy(ce_n_ev),
        "soh_target_tr": sp_tr["soh_target"][ts].clone(),
        "soh_valid_tr": sp_tr["soh_label_valid"][ts].clone(),
    }


def train_and_eval_external_baseline(
    arm: str,
    fold_data: Dict[str, Any],
    a_ev_by_S: Dict[int, np.ndarray],
    device: torch.device,
    *,
    seed: int = 42,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1.5e-4,
) -> Dict[str, Any]:
    net = BaselineAdapter(arm=arm, seed=seed).to(device)
    n_params = sum(p.numel() for p in net.parameters())

    c_tr = fold_data["curves_tr"].to(device)
    soc_tr = fold_data["soc_tr"].to(device)
    soh_tr = fold_data["soh_in_tr"].to(device)
    soh_raw_tr = fold_data["soh_raw_tr"].to(device)
    ce_tr = fold_data["ce_tr"].to(device)
    m_tr = fold_data["mask_tr"].to(device)
    tgt_y = fold_data["soh_target_tr"].to(device)
    tgt_v = fold_data["soh_valid_tr"].to(device)

    N_tr = c_tr.shape[0]
    steps_per_ep = max(1, math.ceil(N_tr / batch_size))
    tot_steps = epochs * steps_per_ep
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=1e-5)

    c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=device)[None, :]
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 303)
    t0 = time.perf_counter()
    net.train()
    for _ep in range(epochs):
        perm_all = torch.randperm(N_tr, generator=gen)
        for bi in range(steps_per_ep):
            b_idx = perm_all[bi * batch_size : (bi + 1) * batch_size].to(device)
            opt.zero_grad(set_to_none=True)
            for S in PREFIX_GRID:
                out = net.forward_at_prefix(c_tr[b_idx], soc_tr[b_idx], soh_tr[b_idx], ce_tr[b_idx], m_tr[b_idx], S)
                pred = out["pred"]  # [b, 5000]
                fut_m = tgt_v[b_idx] & (c_grid > S)
                mse = (torch.where(fut_m, (pred - tgt_y[b_idx]).square(), 0.0).sum()) / fut_m.sum().clamp_min(1.0)
                aux = net.training_aux_loss(out, tgt_y[b_idx], fut_m, soh_raw_tr[b_idx])
                ((mse + aux) / float(len(PREFIX_GRID))).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
    train_s = time.perf_counter() - t0

    # Evaluate on ev split
    c_ev = fold_data["curves_ev"].to(device)
    soc_ev = fold_data["soc_ev"].to(device)
    soh_ev = fold_data["soh_in_ev"].to(device)
    ce_ev = fold_data["ce_ev"].to(device)
    m_ev = fold_data["mask_ev"].to(device)
    N_ev = c_ev.shape[0]

    net.eval()
    delta_ev = {S: np.zeros((N_ev, MAX_TARGET_LEN), dtype=np.float64) for S in PREFIX_GRID}
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, N_ev, batch_size):
            sl = slice(start, min(N_ev, start + batch_size))
            for S in PREFIX_GRID:
                out = net.forward_at_prefix(c_ev[sl], soc_ev[sl], soh_ev[sl], ce_ev[sl], m_ev[sl], S)
                pred = out["pred"].cpu().numpy().astype(np.float64)  # [b, 5000] aligned to c = 1..5000
                # Convert absolute predicted trajectory pred[:, S:] -> anchor-relative delta[:, h-1] for h = 1..5000-S
                delta_ev[S][sl, : MAX_TARGET_LEN - S] = pred[:, S:] - a_ev_by_S[S][sl, None]
    infer_s = time.perf_counter() - t_inf0

    return {
        "delta_ev": delta_ev,
        "telemetry": {
            "n_params": int(n_params),
            "train_time_s": float(train_s),
            "infer_time_ms_per_cell_prefix": 1000.0 * float(infer_s) / max(N_ev * len(PREFIX_GRID), 1),
        },
    }


def _measure_baseline_flops(arm: str, device: torch.device) -> Dict[str, Any]:
    net = BaselineAdapter(arm=arm, seed=42).to(device).eval()
    c1 = torch.randn(1, 100, 3, 300, device=device)
    s1 = torch.randn(1, 100, 300, device=device)
    so1 = torch.randn(1, 100, device=device)
    ce1 = torch.randn(1, 100, 2, device=device)
    m1 = torch.ones(1, 100, dtype=torch.bool, device=device)
    fl = measure_flops_torch_module(lambda: net.forward_at_prefix(c1, s1, so1, ce1, m1, 100))
    return {"arm": arm, "n_params": int(sum(p.numel() for p in net.parameters())), "flops_s100": int(fl)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 External Strong Baselines")
    parser.add_argument("--bundle", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "reports" / "phase6" / "runs"))
    parser.add_argument("--arms", type=str, default=",".join(EXTERNAL_ARMS))
    parser.add_argument("--splits", type=str, default="lodo,val")
    parser.add_argument("--seeds", type=str, default="42,2024")
    parser.add_argument("--folds", type=str, default="all")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--require-gpu", action="store_true", help="Fail if CUDA is unavailable (never fall back to CPU)")
    parser.add_argument("--expected-gpu", type=str, default=None, help="Required substring in CUDA device name (e.g. A6000)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    set_strict_fp32_determinism()
    dev = resolve_and_verify_device(
        args.device, require_gpu=args.require_gpu, expected_gpu_substr=args.expected_gpu
    )
    out_dir = Path(args.out_dir) / "external_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        assert a in EXTERNAL_ARMS, f"Unknown baseline {a}"
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    epochs = 4 if args.smoke else args.epochs

    bundle = load_phase6_bundle(Path(args.bundle) if args.bundle else None)
    pre = build_raw_r3_and_seq(bundle)
    tr_sp = bundle["train"]
    va_sp = bundle["val"]
    tr_id_sha = str(bundle.get("train_ordered_id_sha256") or compute_ordered_id_sha256(tr_sp["file_name"]))
    va_id_sha = str(bundle.get("val_ordered_id_sha256") or compute_ordered_id_sha256(va_sp["file_name"]))
    data_ver_h = str(bundle.get("data_version_hash") or "")
    prep_ver_h = str(bundle.get("preprocess_version_hash") or "")

    if args.smoke:
        seeds = [42]
        fold_ids = [0]
        splits = ["val"]
    elif args.folds == "all":
        fold_ids = list(range(len(pre["lodo_folds"])))
    else:
        fold_ids = [int(x.strip()) for x in args.folds.split(",") if x.strip()]

    expected_n_folds = len(pre["lodo_folds"])
    is_full_lodo = (sorted(set(fold_ids)) == list(range(expected_n_folds)))

    def _ext_cfg_hash(arm: str, split_lbl: str, sd: int) -> str:
        return compute_run_config_hash({
            "arm": arm,
            "split": split_lbl,
            "seed": int(sd),
            "epochs": int(epochs),
            "batch_size": int(args.batch_size),
            "data_version_hash": data_ver_h,
            "preprocess_version_hash": prep_ver_h,
            "ordered_id_sha256": tr_id_sha if split_lbl == "lodo" else va_id_sha,
            "smoke": bool(args.smoke),
        })

    spec_rows = []
    for arm in arms:
        sp_info = _measure_baseline_flops(arm, dev)
        spec_rows.append(sp_info)
        print(f"[SPEC] {arm:18s} params={sp_info['n_params']} flops_s100={sp_info['flops_s100']}", flush=True)

    tag = "_smoke" if args.smoke else ""

    if "lodo" in splits:
        n_tr = len(tr_sp["file_name"])
        lodo_tag = tag if is_full_lodo else f"{tag}_partial_{'_'.join(str(x) for x in fold_ids)}"
        for arm in arms:
            safe_name = arm.replace("++", "PP")
            for sd in seeds:
                out_npz = out_dir / f"lodo_{safe_name}_seed{sd}{lodo_tag}.npz"
                cfg_h = _ext_cfg_hash(arm, "lodo", sd)
                if not args.overwrite and not args.smoke and is_full_lodo:
                    ok_c, _ = validate_cached_prediction_npz(
                        out_npz,
                        expected_config_hash=cfg_h,
                        expected_n_folds=expected_n_folds,
                        expected_ordered_id_sha256=tr_id_sha,
                        require_complete=True,
                    )
                    if ok_c:
                        print(f"[LODO {arm:18s} seed={sd}] Verified in cache, skipping.", flush=True)
                        continue
                oof_delta = {S: np.zeros((n_tr, MAX_TARGET_LEN), dtype=np.float64) for S in PREFIX_GRID}
                fold_telem: List[Dict[str, Any]] = []
                for fi in fold_ids:
                    fd_info = pre["lodo_folds"][fi]
                    tr_idx, va_idx = fd_info["tr_idx"], fd_info["va_idx"]
                    fold_d = prepare_baseline_fold_tensors(tr_sp, tr_sp, tr_idx, va_idx)
                    a_ev_S = {S: pre["raw_tr"][S]["a_S"][va_idx].astype(np.float64) for S in PREFIX_GRID}
                    out = train_and_eval_external_baseline(
                        arm, fold_d, a_ev_S, dev, seed=sd, epochs=epochs, batch_size=args.batch_size,
                    )
                    for S in PREFIX_GRID:
                        oof_delta[S][va_idx] = out["delta_ev"][S]
                    fold_telem.append({"fold": fd_info["fold_name"], "n_ev": len(va_idx), **out["telemetry"]})
                    print(f"[LODO {arm:18s} seed={sd} fold={fi} ({fd_info['fold_name']})] {out['telemetry']['train_time_s']:.2f}s", flush=True)

                save_verified_prediction_npz(
                    out_npz, {f"delta_{S}": oof_delta[S] for S in PREFIX_GRID},
                    config_hash=cfg_h, covered_folds=fold_ids, expected_n_folds=expected_n_folds,
                    ordered_id_sha256=tr_id_sha, data_version_hash=data_ver_h, preprocess_version_hash=prep_ver_h,
                )
                write_strict_json(
                    out_dir / f"lodo_{safe_name}_seed{sd}{lodo_tag}_telemetry.json",
                    {"arm": arm, "seed": sd, "is_complete": is_full_lodo, "folds": fold_telem},
                )

    if "val" in splits:
        for arm in arms:
            safe_name = arm.replace("++", "PP")
            for sd in seeds:
                out_npz = out_dir / f"val_{safe_name}_seed{sd}{tag}.npz"
                cfg_h = _ext_cfg_hash(arm, "val", sd)
                if not args.overwrite and not args.smoke:
                    ok_c, _ = validate_cached_prediction_npz(
                        out_npz,
                        expected_config_hash=cfg_h,
                        expected_n_folds=1,
                        expected_ordered_id_sha256=va_id_sha,
                        require_complete=True,
                    )
                    if ok_c:
                        print(f"[VAL {arm:18s} seed={sd}] Verified in cache, skipping.", flush=True)
                        continue
                fold_d = prepare_baseline_fold_tensors(tr_sp, va_sp, None, None)
                a_ev_S = {S: pre["raw_va"][S]["a_S"].astype(np.float64) for S in PREFIX_GRID}
                out = train_and_eval_external_baseline(
                    arm, fold_d, a_ev_S, dev, seed=sd, epochs=epochs, batch_size=args.batch_size,
                )
                save_verified_prediction_npz(
                    out_npz, {f"delta_{S}": out["delta_ev"][S] for S in PREFIX_GRID},
                    config_hash=cfg_h, covered_folds=[0], expected_n_folds=1,
                    ordered_id_sha256=va_id_sha, data_version_hash=data_ver_h, preprocess_version_hash=prep_ver_h,
                )
                write_strict_json(
                    out_dir / f"val_{safe_name}_seed{sd}{tag}_telemetry.json",
                    {"arm": arm, "seed": sd, **out["telemetry"]},
                )
                print(f"[VAL {arm:18s} seed={sd}] {out['telemetry']['train_time_s']:.2f}s", flush=True)

    with (out_dir / f"external_specs{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(spec_rows[0].keys()))
        w.writeheader()
        w.writerows(spec_rows)


if __name__ == "__main__":
    main()
