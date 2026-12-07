"""PhaseBand-Mamba Phase 2B: Minimal 4-Arm x 2-Seed Matrix (8 Runs on Single GPU, Sealed Test).

Strict adherence to Phase 2B protocol:
- Mandatory Section 0 CPU Preflight runs first (`BLOCKED — STOP` on any failure).
- Fixed w=100, NO HPO, NO combinations, NO E/Δ-routing, test_accessed = False (171 test cells sealed).
- A0: Restored official 300-epoch, patience-30, lr=1.5e-4, bs=128 (64x2) CosineAnnealingLR protocol.
- A1, A2, A3: 60 epochs, 8 random prefixes/cell/epoch, bs=64, lr=1e-3, common traj + anchor supervision.
- Decoupled gate adjudication (A2 vs A1, A3 vs A1) + A3 residual-off diagnostic.
"""
from __future__ import annotations

import csv
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.birole_pr_mamba_phase1.metrics import masked_mse_loss
from scripts.phaseband_mamba_phase2a.analytic import PARAM_BOUNDS, PARAM_NAMES
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data, slice_phase2b_prefix_batch
from scripts.phaseband_mamba_phase2b.models import (
    PHASE2B_ARMS,
    RESIDUAL_BUDGET_HORIZONS,
    build_phase2b_arm,
)
from scripts.phaseband_mamba_phase2b.preflight import run_phase2b_preflight

OUT_DIR = REPO_ROOT / "reports" / "phaseband_mamba_phase2b"
CKPT_DIR = REPO_ROOT / ".cache" / "phase2b_ckpts"
SEEDS = (42, 2024)
PREFIXES_PER_CELL_EPOCH = 8
S1_EPOCHS = 60
S1_BATCH_SIZE = 64
A0_MAX_EPOCHS = 300
A0_PATIENCE = 30
A0_MICRO_BATCH = 64
A0_ACCUM_STEPS = 2
EVAL_BATCH_SIZE = 128
FAST_VAL_CUTOFFS = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
FULL_CUTOFFS = tuple(range(1, PREFIX_LEN + 1))
BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("[1,2]", 1, 2),
    ("[3,10]", 3, 10),
    ("[1,10]", 1, 10),
    ("[11,30]", 11, 30),
    ("[31,60]", 31, 60),
    ("[61,100]", 61, 100),
    ("[1,100]", 1, 100),
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


class Phase2BMetricAccumulator:
    """Computes dual MAPE, exact same-mask m_dec MSE decomposition, prefix buckets, and per-domain R^2."""

    def __init__(self) -> None:
        self.buckets = defaultdict(lambda: {
            "n_samples": 0, "n_m": 0, "sq_m": 0.0, "abs_m": 0.0, "ape_m": 0.0, "ape_m_pts": 0,
            "n_mdec": 0, "sq_mdec": 0.0, "ape_mdec": 0.0, "ape_mdec_pts": 0,
            "anc_sq": 0.0, "chg_sq": 0.0, "cross": 0.0,
        })
        self.dom = defaultdict(lambda: {
            "n_m": 0, "sq_m": 0.0, "ape_m": 0.0, "ape_m_pts": 0,
            "n_mdec": 0, "sq_mdec": 0.0, "anc_sq": 0.0, "chg_sq": 0.0, "cross": 0.0,
            "tgt_sum": 0.0, "tgt_sq_sum": 0.0,
        })
        self.overall_tgt_sum = 0.0
        self.overall_tgt_sq_sum = 0.0
        self.battery_apes: List[float] = []

    @torch.inference_mode()
    def update(self, pred: torch.Tensor, batch: Dict[str, Any]) -> None:
        p = pred.detach().double()
        y = batch["soh_target"].detach().double()
        m = batch["pred_mask"].detach() > 0
        s_vec = batch["cutoff_s"].detach().cpu().numpy()
        origin_slot = (batch["origin_cn"] - 1).clamp_min(0)
        e_anc = p.gather(1, origin_slot[:, None]).squeeze(1) - batch["true_anchor_y"].double()
        tv = batch["true_anchor_valid"].detach() > 0
        m_dec = m & tv[:, None]

        err = p - y
        e_chg = err - e_anc[:, None]
        ea_exp = e_anc[:, None].expand_as(err)

        cnt_m = m.sum(dim=1).cpu().numpy()
        sq_m = torch.where(m, err * err, 0.0).sum(dim=1).cpu().numpy()
        abs_m = torch.where(m, err.abs(), 0.0).sum(dim=1).cpu().numpy()
        m_ape = m & (y > 0.01)
        ape_m = torch.where(m_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum(dim=1).cpu().numpy()
        cnt_ape_m = m_ape.sum(dim=1).cpu().numpy()

        cnt_dec = m_dec.sum(dim=1).cpu().numpy()
        sq_dec = torch.where(m_dec, err * err, 0.0).sum(dim=1).cpu().numpy()
        dec_ape = m_dec & (y > 0.01)
        ape_dec = torch.where(dec_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum(dim=1).cpu().numpy()
        cnt_ape_dec = dec_ape.sum(dim=1).cpu().numpy()

        anc_sq = torch.where(m_dec, ea_exp * ea_exp, 0.0).sum(dim=1).cpu().numpy()
        chg_sq = torch.where(m_dec, e_chg * e_chg, 0.0).sum(dim=1).cpu().numpy()
        cross = torch.where(m_dec, 2.0 * ea_exp * e_chg, 0.0).sum(dim=1).cpu().numpy()

        tgt_sum = torch.where(m, y, 0.0).sum(dim=1).cpu().numpy()
        tgt_sq = torch.where(m, y * y, 0.0).sum(dim=1).cpu().numpy()

        self.overall_tgt_sum += float(tgt_sum.sum())
        self.overall_tgt_sq_sum += float(tgt_sq.sum())

        B = len(s_vec)
        datasets = batch["dataset"]
        for i in range(B):
            if cnt_ape_m[i] > 0:
                self.battery_apes.append(float(100.0 * ape_m[i] / cnt_ape_m[i]))
            d = self.dom[datasets[i]]
            d["n_m"] += int(cnt_m[i])
            d["sq_m"] += float(sq_m[i])
            d["ape_m"] += float(ape_m[i])
            d["ape_m_pts"] += int(cnt_ape_m[i])
            d["n_mdec"] += int(cnt_dec[i])
            d["sq_mdec"] += float(sq_dec[i])
            d["anc_sq"] += float(anc_sq[i])
            d["chg_sq"] += float(chg_sq[i])
            d["cross"] += float(cross[i])
            d["tgt_sum"] += float(tgt_sum[i])
            d["tgt_sq_sum"] += float(tgt_sq[i])

        for bname, lo, hi in BUCKETS:
            sel = (s_vec >= lo) & (s_vec <= hi)
            if not np.any(sel):
                continue
            bk = self.buckets[bname]
            bk["n_samples"] += int(sel.sum())
            bk["n_m"] += int(cnt_m[sel].sum())
            bk["sq_m"] += float(sq_m[sel].sum())
            bk["abs_m"] += float(abs_m[sel].sum())
            bk["ape_m"] += float(ape_m[sel].sum())
            bk["ape_m_pts"] += int(cnt_ape_m[sel].sum())
            bk["n_mdec"] += int(cnt_dec[sel].sum())
            bk["sq_mdec"] += float(sq_dec[sel].sum())
            bk["ape_mdec"] += float(ape_dec[sel].sum())
            bk["ape_mdec_pts"] += int(cnt_ape_dec[sel].sum())
            bk["anc_sq"] += float(anc_sq[sel].sum())
            bk["chg_sq"] += float(chg_sq[sel].sum())
            bk["cross"] += float(cross[sel].sum())

    def summarize_bucket(self, bname: str = "[1,100]") -> Dict[str, Any]:
        bk = self.buckets[bname]
        nm = max(bk["n_m"], 1)
        nd = max(bk["n_mdec"], 1)
        tot_dec = bk["sq_mdec"] / nd
        anc_dec = bk["anc_sq"] / nd
        chg_dec = bk["chg_sq"] / nd
        crs_dec = bk["cross"] / nd
        sum_dec = anc_dec + chg_dec + crs_dec

        mean_y = self.overall_tgt_sum / nm if bname == "[1,100]" else 0.0
        ss_tot = self.overall_tgt_sq_sum - nm * (mean_y ** 2) if bname == "[1,100]" else 0.0
        overall_r2 = float(1.0 - bk["sq_m"] / ss_tot) if (bname == "[1,100]" and ss_tot > 1e-12) else None

        return {
            "n_samples": int(bk["n_samples"]),
            "n_m": int(bk["n_m"]),
            "n_mdec": int(bk["n_mdec"]),
            "official_mape_m_pct": float(100.0 * bk["ape_m"] / max(bk["ape_m_pts"], 1)),
            "official_mape_mdec_pct": float(100.0 * bk["ape_mdec"] / max(bk["ape_mdec_pts"], 1)),
            "macro_mape_pct": float(np.mean(self.battery_apes)) if self.battery_apes else float("nan"),
            "mae": float(bk["abs_m"] / nm),
            "rmse": float(math.sqrt(bk["sq_m"] / nm)),
            "total_mse_m": float(bk["sq_m"] / nm),
            "total_mse_mdec": float(tot_dec),
            "anchor_mse_mdec": float(anc_dec),
            "change_mse_mdec": float(chg_dec),
            "cross_term_mdec": float(crs_dec),
            "identity_abs_err": float(abs(tot_dec - sum_dec)),
            "overall_r2": overall_r2,
        }

    def summarize_domains(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for ds in sorted(self.dom):
            d = self.dom[ds]
            nm = max(d["n_m"], 1)
            nd = max(d["n_mdec"], 1)
            mean_y = d["tgt_sum"] / nm
            ss_tot = d["tgt_sq_sum"] - nm * (mean_y ** 2)
            r2 = float(1.0 - d["sq_m"] / ss_tot) if ss_tot > 1e-12 else None
            out[ds] = {
                "n_m": int(d["n_m"]),
                "mape_m_pct": float(100.0 * d["ape_m"] / max(d["ape_m_pts"], 1)),
                "total_mse_mdec": float(d["sq_mdec"] / nd),
                "anchor_mse_mdec": float(d["anc_sq"] / nd),
                "change_mse_mdec": float(d["chg_sq"] / nd),
                "r2": r2,
            }
        return out


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    arm: str,
    val_data: Dict[str, Any],
    scalers: Dict[str, torch.Tensor],
    cutoffs: Tuple[int, ...],
    device: torch.device,
    *,
    disable_residual: bool = False,
    collect_a3_stats: bool = False,
) -> Tuple[Phase2BMetricAccumulator, Optional[Dict[str, float]]]:
    model.eval()
    n_val = len(val_data["file_name"])
    cell_list = torch.arange(n_val, dtype=torch.long).repeat_interleave(len(cutoffs))
    s_list = torch.tensor(cutoffs, dtype=torch.long).repeat(n_val)
    total = int(len(cell_list))
    is_a0 = (arm == "A0")

    acc = Phase2BMetricAccumulator()
    a3_collect = defaultdict(list) if (arm == "A3" and collect_a3_stats) else None

    for start in range(0, total, EVAL_BATCH_SIZE):
        end = min(start + EVAL_BATCH_SIZE, total)
        b_idx = cell_list[start:end]
        b_s = s_list[start:end].to(device)
        batch = slice_phase2b_prefix_batch(val_data, b_idx, b_s, scalers, include_b0=is_a0)
        if is_a0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(batch).float()
        elif arm == "A3" and a3_collect is not None:
            comp = model.forward_components(batch, disable_residual=disable_residual)
            pred = comp["pred"]
            for pn in PARAM_NAMES:
                a3_collect[pn].append(comp[pn].detach().cpu())
            eps = comp["eps_full"]
            D = comp["D_full"]
            a3_collect["eps_max_abs"].append(eps.abs().amax(dim=-1).detach().cpu())
            a3_collect["scale"].append(comp["scale"].squeeze(-1).detach().cpu())
            for h in RESIDUAL_BUDGET_HORIZONS:
                ne = eps[:, :h].square().sum(dim=-1).sqrt()
                nd = D[:, :h].square().sum(dim=-1).sqrt().clamp_min(1e-12)
                a3_collect[f"ratio_h{h}"].append((ne / nd).detach().cpu())
        elif arm == "A3":
            pred = model(batch, disable_residual=disable_residual)
        else:
            pred = model(batch)
        acc.update(pred, batch)

    a3_stats: Optional[Dict[str, float]] = None
    if a3_collect is not None:
        a3_stats = {}
        tol = 1e-4
        for pn in PARAM_NAMES:
            vals = torch.cat(a3_collect[pn]).double()
            lo, hi = PARAM_BOUNDS[pn]
            span = max(abs(hi - lo), 1.0)
            hit = ((vals - lo).abs() <= tol * span) | ((vals - hi).abs() <= tol * span)
            q10, q50, q90 = torch.quantile(vals, torch.tensor([0.10, 0.50, 0.90], dtype=torch.float64)).tolist()
            a3_stats[f"{pn}_mean"] = float(vals.mean().item())
            a3_stats[f"{pn}_p10"] = q10
            a3_stats[f"{pn}_p50"] = q50
            a3_stats[f"{pn}_p90"] = q90
            a3_stats[f"{pn}_hit_pct"] = float(hit.float().mean().item() * 100.0)
        epm = torch.cat(a3_collect["eps_max_abs"]).double()
        scm = torch.cat(a3_collect["scale"]).double()
        a3_stats["eps_abs_mean"] = float(epm.mean().item())
        a3_stats["eps_abs_max"] = float(epm.max().item())
        a3_stats["scale_mean"] = float(scm.mean().item())
        a3_stats["scale_lt1_pct"] = float((scm < 0.9999).float().mean().item() * 100.0)
        for h in RESIDUAL_BUDGET_HORIZONS:
            rh = torch.cat(a3_collect[f"ratio_h{h}"]).double()
            a3_stats[f"l2_ratio_h{h}_mean_pct"] = float(rh.mean().item() * 100.0)
            a3_stats[f"l2_ratio_h{h}_p95_pct"] = float(torch.quantile(rh, torch.tensor(0.95, dtype=torch.float64)).item() * 100.0)
            a3_stats[f"l2_ratio_h{h}_max_pct"] = float(rh.max().item() * 100.0)
    return acc, a3_stats


def benchmark_arms(val_data: Dict[str, Any], scalers: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, Dict[str, float]]:
    """Measure forward latency (ms per batch=64) and peak VRAM (MiB) cleanly on CUDA."""
    out: Dict[str, Dict[str, float]] = {}
    idx = torch.arange(64, dtype=torch.long)
    s_b = torch.full((64,), PREFIX_LEN, dtype=torch.long, device=device)
    b_a0 = slice_phase2b_prefix_batch(val_data, idx, s_b, scalers, include_b0=True)
    b_s1 = slice_phase2b_prefix_batch(val_data, idx, s_b, scalers, include_b0=False)

    for arm in PHASE2B_ARMS:
        model = build_phase2b_arm(arm, seed=42).to(device)
        model.eval()
        inp = b_a0 if arm == "A0" else b_s1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for _ in range(3):
                if arm == "A0":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        _ = model(inp)
                else:
                    _ = model(inp)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(10):
                if arm == "A0":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        _ = model(inp)
                else:
                    _ = model(inp)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
        out[arm] = {
            "params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "fwd_ms_bs64": round(dt_ms, 3),
            "peak_vram_mb": round(peak_mb, 1),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def train_and_evaluate_run(
    arm: str,
    seed: int,
    p2b_gpu: Dict[str, Any],
    p2b_cpu: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    _set_seed(seed)
    is_a0 = (arm == "A0")

    # Keep bulky b0 tensors on CPU inside p2b_cpu and slice on-the-fly for A0 so GPU RAM stays comfortably < 5 GB
    tr_src = p2b_cpu["train"] if is_a0 else p2b_gpu["train"]
    va_src = p2b_cpu["val"] if is_a0 else p2b_gpu["val"]
    scalers = p2b_cpu["scalers"] if is_a0 else p2b_gpu["scalers"]

    model = build_phase2b_arm(arm, seed=seed).to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    n_train = len(tr_src["file_name"])
    samples_per_epoch = n_train * PREFIXES_PER_CELL_EPOCH
    rng = np.random.default_rng(seed)

    if is_a0:
        max_epochs = A0_MAX_EPOCHS
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=A0_MAX_EPOCHS, eta_min=1e-8)
    else:
        max_epochs = S1_EPOCHS
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        steps_per_epoch = math.ceil(samples_per_epoch / S1_BATCH_SIZE)
        total_steps = S1_EPOCHS * steps_per_epoch
        warmup_steps = 5 * steps_per_epoch

        def _lr_lam(st: int) -> float:
            if st < warmup_steps:
                return float(st + 1) / float(max(warmup_steps, 1))
            prog = float(st - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lam)

    best_val_mape = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    epochs_ran = 0

    for epoch in range(1, max_epochs + 1):
        epochs_ran = epoch
        model.train()
        cell_order = np.repeat(np.arange(n_train), PREFIXES_PER_CELL_EPOCH)
        s_order = rng.integers(1, PREFIX_LEN + 1, size=len(cell_order))
        perm = rng.permutation(len(cell_order))
        cell_order = torch.from_numpy(cell_order[perm]).long()
        s_order = torch.from_numpy(s_order[perm]).long().to(device)

        if is_a0:
            optimizer.zero_grad(set_to_none=True)
            mb_count = 0
            total_mbs = math.ceil(len(cell_order) / A0_MICRO_BATCH)
            for start in range(0, len(cell_order), A0_MICRO_BATCH):
                end = min(start + A0_MICRO_BATCH, len(cell_order))
                b_idx = cell_order[start:end]
                b_s = s_order[start:end]
                batch = slice_phase2b_prefix_batch(tr_src, b_idx, b_s, scalers, include_b0=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, out_n, rec_loss, align_loss, tgt_n, mask_f = model(batch, return_losses=True)
                    loss = masked_mse_loss(out_n, tgt_n, mask_f) + 100.0 * rec_loss + 10.0 * align_loss
                mb_count += 1
                is_boundary = (mb_count % A0_ACCUM_STEPS == 0) or (end == len(cell_order))
                # Normalize by exact micro-batches in this accum window
                win_len = A0_ACCUM_STEPS if (mb_count % A0_ACCUM_STEPS == 0 or (len(cell_order) - start) >= A0_MICRO_BATCH * A0_ACCUM_STEPS) else (mb_count % A0_ACCUM_STEPS or 1)
                (loss / float(win_len)).backward()
                if is_boundary:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            val_fast, _ = evaluate_model(model, arm, va_src, scalers, FAST_VAL_CUTOFFS, device)
            cur_mape = val_fast.summarize_bucket("[1,100]")["official_mape_m_pct"]
            if cur_mape <= best_val_mape:
                best_val_mape = cur_mape
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"  [A0 seed={seed} ep={epoch:3d}] fast_MAPE={cur_mape:.4f}% best={best_val_mape:.4f}%@{best_epoch} no_imp={no_improve}/{A0_PATIENCE}",
                    flush=True,
                )
            if no_improve >= A0_PATIENCE:
                print(f"  [EarlyStop] A0 seed={seed} stopped at epoch {epoch} (best_ep={best_epoch}, fast_MAPE={best_val_mape:.4f}%)")
                break
        else:
            for start in range(0, len(cell_order), S1_BATCH_SIZE):
                end = min(start + S1_BATCH_SIZE, len(cell_order))
                b_idx = cell_order[start:end]
                b_s = s_order[start:end]
                batch = slice_phase2b_prefix_batch(tr_src, b_idx, b_s, scalers, include_b0=False)
                optimizer.zero_grad(set_to_none=True)
                pred, hat_a_S, _ = model(batch, return_aux=True)
                traj_loss = masked_mse_loss(pred, batch["soh_target"], batch["pred_mask"].float())
                anc_loss = masked_mse_loss(hat_a_S, batch["true_anchor_y"], batch["true_anchor_valid"].float())
                loss = traj_loss + 1.0 * anc_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            if epoch % 2 == 0 or epoch == max_epochs:
                val_fast, _ = evaluate_model(model, arm, va_src, scalers, FAST_VAL_CUTOFFS, device)
                cur_mape = val_fast.summarize_bucket("[1,100]")["official_mape_m_pct"]
                if cur_mape < best_val_mape:
                    best_val_mape = cur_mape
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch % 20 == 0:
                    print(f"  [{arm} seed={seed} ep={epoch:2d}] fast_MAPE={cur_mape:.4f}% best={best_val_mape:.4f}%@{best_epoch}", flush=True)

    train_elapsed = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.to(device)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, CKPT_DIR / f"{arm}_seed{seed}.pt")

    # Full validation evaluations strictly on validation split
    full_acc, a3_stats = evaluate_model(model, arm, va_src, scalers, FULL_CUTOFFS, device, collect_a3_stats=(arm == "A3"))
    f100_acc, _ = evaluate_model(model, arm, va_src, scalers, (100,), device, collect_a3_stats=False)

    a3_nores_full = None
    a3_nores_f100 = None
    if arm == "A3":
        nores_acc, _ = evaluate_model(model, arm, va_src, scalers, FULL_CUTOFFS, device, disable_residual=True)
        nores_f100, _ = evaluate_model(model, arm, va_src, scalers, (100,), device, disable_residual=True)
        a3_nores_full = nores_acc
        a3_nores_f100 = nores_f100

    ov = full_acc.summarize_bucket("[1,100]")
    f100 = f100_acc.summarize_bucket("[1,100]")
    assert ov["identity_abs_err"] < 1e-10, f"MSE decomposition identity failed on {arm} seed={seed}: {ov['identity_abs_err']}"
    print(
        f"[RunDone] {arm} seed={seed} | epochs={epochs_ran} best_ep={best_epoch} | "
        f"val_MAPE_m={ov['official_mape_m_pct']:.4f}% | f100_macroMAPE={f100['macro_mape_pct']:.4f}% | "
        f"chg_MSE={ov['change_mse_mdec']:.6f} | anc_MSE={ov['anchor_mse_mdec']:.6f} | {train_elapsed:.1f}s"
    )

    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch,
        "train_elapsed_s": train_elapsed,
        "full_acc": full_acc,
        "f100_acc": f100_acc,
        "a3_stats": a3_stats,
        "a3_nores_full": a3_nores_full,
        "a3_nores_f100": a3_nores_f100,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 2B] Device={device}, Arms={PHASE2B_ARMS}, Seeds={SEEDS}, w=100.0 (FIXED)")

    p2b_cpu = prepare_phase2b_data(device=None, include_b0=True)
    print("[Phase 2B] Running Mandatory Section 0 CPU Preflight...")
    try:
        pf = run_phase2b_preflight(p2b_cpu)
    except Exception as exc:
        print(f"BLOCKED — STOP: {exc}")
        return 1
    _write_csv(OUT_DIR / "phase2b_preflight.csv", pf["rows"])
    print(f"[Preflight PASS] params={pf['param_counts']}")

    p2b_gpu = prepare_phase2b_data(device=device, include_b0=False)
    print("[Phase 2B] Benchmarking GPU forward latency & peak VRAM (batch=64)...")
    bench = benchmark_arms(p2b_cpu["val"], p2b_cpu["scalers"], device)
    print(f"[Benchmark] {bench}")

    all_runs: List[Dict[str, Any]] = []
    for arm in PHASE2B_ARMS:
        for seed in SEEDS:
            res = train_and_evaluate_run(arm, seed, p2b_gpu, p2b_cpu, device)
            all_runs.append(res)

    by_as = {(r["arm"], r["seed"]): r for r in all_runs}

    # Export CSVs
    val_rows: List[Dict[str, Any]] = []
    dom_rows: List[Dict[str, Any]] = []
    bkt_rows: List[Dict[str, Any]] = []
    a3_rows: List[Dict[str, Any]] = []

    for r in all_runs:
        arm, seed = r["arm"], r["seed"]
        ov = r["full_acc"].summarize_bucket("[1,100]")
        f100 = r["f100_acc"].summarize_bucket("[1,100]")
        val_rows.append({
            "arm": arm,
            "seed": seed,
            "trainable_params": r["params"],
            "fwd_ms_bs64": bench[arm]["fwd_ms_bs64"],
            "peak_vram_mb": bench[arm]["peak_vram_mb"],
            "epochs_ran": r["epochs_ran"],
            "best_epoch": r["best_epoch"],
            "train_elapsed_s": round(r["train_elapsed_s"], 2),
            "val_official_mape_m_pct": round(ov["official_mape_m_pct"], 5),
            "val_official_mape_mdec_pct": round(ov["official_mape_mdec_pct"], 5),
            "val_fixed100_macro_mape_pct": round(f100["macro_mape_pct"], 5),
            "val_mae": round(ov["mae"], 6),
            "val_rmse": round(ov["rmse"], 6),
            "val_total_mse_m": round(ov["total_mse_m"], 8),
            "val_total_mse_mdec": round(ov["total_mse_mdec"], 8),
            "val_anchor_mse_mdec": round(ov["anchor_mse_mdec"], 8),
            "val_change_mse_mdec": round(ov["change_mse_mdec"], 8),
            "val_cross_term_mdec": round(ov["cross_term_mdec"], 8),
            "identity_abs_err": f"{ov['identity_abs_err']:.3e}",
            "val_overall_r2": round(ov["overall_r2"], 6) if ov["overall_r2"] is not None else "",
        })

        f_doms = r["full_acc"].summarize_domains()
        f100_doms = r["f100_acc"].summarize_domains()
        for ds_name, dv in f_doms.items():
            f1d = f100_doms[ds_name]
            dom_rows.append({
                "arm": arm,
                "seed": seed,
                "dataset": ds_name,
                "multiprefix_mape_m_pct": round(dv["mape_m_pct"], 5),
                "multiprefix_total_mse_mdec": round(dv["total_mse_mdec"], 8),
                "multiprefix_anchor_mse_mdec": round(dv["anchor_mse_mdec"], 8),
                "multiprefix_change_mse_mdec": round(dv["change_mse_mdec"], 8),
                "multiprefix_r2": round(dv["r2"], 6) if dv["r2"] is not None else "",
                "fixed100_mape_m_pct": round(f1d["mape_m_pct"], 5),
                "fixed100_change_mse_mdec": round(f1d["change_mse_mdec"], 8),
                "fixed100_r2": round(f1d["r2"], 6) if f1d["r2"] is not None else "",
            })

        for bname, _, _ in BUCKETS:
            bs = r["full_acc"].summarize_bucket(bname)
            bkt_rows.append({
                "arm": arm,
                "seed": seed,
                "bucket": bname,
                "n_samples": bs["n_samples"],
                "mape_m_pct": round(bs["official_mape_m_pct"], 5),
                "mape_mdec_pct": round(bs["official_mape_mdec_pct"], 5),
                "total_mse_m": round(bs["total_mse_m"], 8),
                "total_mse_mdec": round(bs["total_mse_mdec"], 8),
                "anchor_mse_mdec": round(bs["anchor_mse_mdec"], 8),
                "change_mse_mdec": round(bs["change_mse_mdec"], 8),
                "cross_term_mdec": round(bs["cross_term_mdec"], 8),
            })

        if arm == "A3":
            nf = r["a3_nores_full"].summarize_bucket("[1,100]")
            n100 = r["a3_nores_f100"].summarize_bucket("[1,100]")
            a1_chg = by_as[("A1", seed)]["full_acc"].summarize_bucket("[1,100]")["change_mse_mdec"]
            a3_rows.append({
                "arm": arm,
                "seed": seed,
                "full_mape_m_pct": round(ov["official_mape_m_pct"], 5),
                "full_change_mse_mdec": round(ov["change_mse_mdec"], 8),
                "analytic_only_mape_m_pct": round(nf["official_mape_m_pct"], 5),
                "analytic_only_fixed100_macro_mape_pct": round(n100["macro_mape_pct"], 5),
                "analytic_only_change_mse_mdec": round(nf["change_mse_mdec"], 8),
                "analytic_only_vs_a1_chg_mse_pct": round(100.0 * nf["change_mse_mdec"] / max(a1_chg, 1e-12), 3),
                **{k: round(v, 6) for k, v in r["a3_stats"].items()},
            })

    _write_csv(OUT_DIR / "phase2b_val_summary.csv", val_rows)
    _write_csv(OUT_DIR / "phase2b_domain_summary.csv", dom_rows)
    _write_csv(OUT_DIR / "phase2b_prefix_buckets.csv", bkt_rows)
    _write_csv(OUT_DIR / "phase2b_a3_diagnostics.csv", a3_rows)

    # Independent Gate Adjudication (NEVER co-veto!)
    def _gate_eval(arm: str, *, extra_a3: bool = False) -> Dict[str, Any]:
        mape_imps = [
            by_as[("A1", s)]["full_acc"].summarize_bucket("[1,100]")["official_mape_m_pct"]
            - by_as[(arm, s)]["full_acc"].summarize_bucket("[1,100]")["official_mape_m_pct"]
            for s in SEEDS
        ]
        cmse_imps = [
            (
                by_as[("A1", s)]["full_acc"].summarize_bucket("[1,100]")["change_mse_mdec"]
                - by_as[(arm, s)]["full_acc"].summarize_bucket("[1,100]")["change_mse_mdec"]
            ) / max(by_as[("A1", s)]["full_acc"].summarize_bucket("[1,100]")["change_mse_mdec"], 1e-12)
            for s in SEEDS
        ]
        f100_imps = [
            by_as[("A1", s)]["f100_acc"].summarize_bucket("[1,100]")["macro_mape_pct"]
            - by_as[(arm, s)]["f100_acc"].summarize_bucket("[1,100]")["macro_mape_pct"]
            for s in SEEDS
        ]
        avg_mape_imp = float(np.mean(mape_imps))
        avg_cmse_imp = float(np.mean(cmse_imps))
        f100_non_deg = (float(np.mean(f100_imps)) >= -0.02) and all(x >= -0.05 for x in f100_imps)
        same_sign = all(x > 0 for x in mape_imps) and all(x > 0 for x in cmse_imps)

        ok = (avg_mape_imp >= 0.10) and (avg_cmse_imp >= 0.05) and f100_non_deg and same_sign
        extra_info = None
        if extra_a3:
            ratios = [
                by_as[("A3", s)]["a3_nores_full"].summarize_bucket("[1,100]")["change_mse_mdec"]
                / max(by_as[("A1", s)]["full_acc"].summarize_bucket("[1,100]")["change_mse_mdec"], 1e-12)
                for s in SEEDS
            ]
            nores_ok = all(rt <= 1.05 for rt in ratios)
            ok = ok and nores_ok
            extra_info = {"analytic_only_vs_a1_ratios_pct": [round(r * 100.0, 2) for r in ratios], "analytic_only_ok": nores_ok}

        return {
            "verdict": f"{arm}-GO" if ok else f"{arm}-NO-GO",
            "avg_mape_imp_pp": avg_mape_imp,
            "per_seed_mape_imp": [round(x, 5) for x in mape_imps],
            "avg_cmse_imp_pct": avg_cmse_imp * 100.0,
            "per_seed_cmse_imp_pct": [round(x * 100.0, 2) for x in cmse_imps],
            "f100_imps_pp": [round(x, 5) for x in f100_imps],
            "f100_non_deg": f100_non_deg,
            "same_sign": same_sign,
            "extra": extra_info,
        }

    g_a2 = _gate_eval("A2", extra_a3=False)
    g_a3 = _gate_eval("A3", extra_a3=True)

    _write_phase2b_report(
        pf=pf, bench=bench, val_rows=val_rows, dom_rows=dom_rows, bkt_rows=bkt_rows,
        a3_rows=a3_rows, g_a2=g_a2, g_a3=g_a3, device=device,
    )
    print(f"[Phase 2B COMPLETE] A2={g_a2['verdict']} | A3={g_a3['verdict']} | Reports -> {OUT_DIR}")
    return 0


def _write_phase2b_report(
    *,
    pf: Dict[str, Any],
    bench: Dict[str, Any],
    val_rows: List[Dict[str, Any]],
    dom_rows: List[Dict[str, Any]],
    bkt_rows: List[Dict[str, Any]],
    a3_rows: List[Dict[str, Any]],
    g_a2: Dict[str, Any],
    g_a3: Dict[str, Any],
    device: torch.device,
) -> None:
    md: List[str] = [
        "# PhaseBand-Mamba — Phase 2B Validation Report",
        "",
        f"- **Independent Gate `A2` (`PhaseBand-Mamba` vs `A1 Clean-Base`)**: **`{g_a2['verdict']}`**",
        f"- **Independent Gate `A3` (`Clean-Base + Analytic-Res` vs `A1 Clean-Base`)**: **`{g_a3['verdict']}`**",
        "- **Isolation Lock**: 两项创新独立评估、互不连带否决、禁止自动组合；严格固定 $w=100$，无超参数搜索、无 E 特征、无 Δ 路由。",
        f"- **Test Set Lock**: **`test_accessed = False`** (`578` train / `183` val; `171` test batteries strictly untouched), single GPU (`{device}`).",
        "",
        "## 0. Section 0 CPU Preflight & Compute Cost",
        "",
        "| Gate | Status | Measured Value | Threshold |",
        "|---|---|---|---|",
    ]
    for r in pf["rows"]:
        md.append(f"| `{r['gate']}` | **{r['status']}** | `{r['measured_value']}` | `{r['threshold']}` |")

    md.extend([
        "",
        "## 1. Validation Overall Summary (2-Seed Means & Compute Footprint)",
        "",
        "| Arm | Params | Fwd ms (`bs=64`) | Peak VRAM (MiB) | Avg Train Time (s) | Official MAPE (`m`) (%) | Fixed-100 Macro MAPE (%) | Total MSE (`m_dec`) | Anchor MSE (`m_dec`) | Change MSE (`m_dec`) | Cross-Term (`m_dec`) | Overall R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in PHASE2B_ARMS:
        sub = [r for r in val_rows if r["arm"] == arm]
        md.append(
            f"| `{arm}` | {sub[0]['trainable_params']:,} | {bench[arm]['fwd_ms_bs64']:.2f} | {bench[arm]['peak_vram_mb']:.1f} | "
            f"{np.mean([r['train_elapsed_s'] for r in sub]):.1f} | **{np.mean([r['val_official_mape_m_pct'] for r in sub]):.4f}** | "
            f"{np.mean([r['val_fixed100_macro_mape_pct'] for r in sub]):.4f} | {np.mean([r['val_total_mse_mdec'] for r in sub]):.6f} | "
            f"{np.mean([r['val_anchor_mse_mdec'] for r in sub]):.6f} | {np.mean([r['val_change_mse_mdec'] for r in sub]):.6f} | "
            f"{np.mean([r['val_cross_term_mdec'] for r in sub]):+.6f} | {np.mean([r['val_overall_r2'] for r in sub]):.4f} |"
        )

    md.extend([
        "",
        "### Per-Seed Run Details & Exact MSE Decomposition Identity (`m_dec`)",
        "",
        "| Arm | Seed | Epochs Ran (Best) | Train Time (s) | MAPE (`m`) (%) | MAPE (`m_dec`) (%) | Fixed-100 Macro (%) | Total MSE (`m`) | Total MSE (`m_dec`) | Anchor MSE | Change MSE | Cross-Term | `|Tot-Sum|` |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in val_rows:
        md.append(
            f"| `{r['arm']}` | {r['seed']} | {r['epochs_ran']} ({r['best_epoch']}) | {r['train_elapsed_s']:.1f} | "
            f"{r['val_official_mape_m_pct']:.4f} | {r['val_official_mape_mdec_pct']:.4f} | {r['val_fixed100_macro_mape_pct']:.4f} | "
            f"{r['val_total_mse_m']:.6f} | {r['val_total_mse_mdec']:.6f} | {r['val_anchor_mse_mdec']:.6f} | "
            f"{r['val_change_mse_mdec']:.6f} | {r['val_cross_term_mdec']:+.6f} | `{r['identity_abs_err']}` |"
        )

    md.extend([
        "",
        "## 2. Independent Gate Adjudication",
        "",
        f"### 2.1 `A2` (`PhaseBand-Mamba`) vs `A1` (`Clean-Base`) -> **`{g_a2['verdict']}`**",
        f"- Multi-prefix Official MAPE mean improvement: **`{g_a2['avg_mape_imp_pp']:+.4f} pp`** (per-seed: `{g_a2['per_seed_mape_imp']}`, threshold `>= +0.10 pp`)",
        f"- Change MSE relative mean improvement: **`{g_a2['avg_cmse_imp_pct']:+.2f}%`** (per-seed: `{g_a2['per_seed_cmse_imp_pct']}`, threshold `>= +5.0%`)",
        f"- Fixed-100 Macro MAPE delta (`A1 - A2`): `{g_a2['f100_imps_pp']}` (non-degrading: `{g_a2['f100_non_deg']}`)",
        f"- Both seeds same sign (`> 0`): `{g_a2['same_sign']}`",
        "",
        f"### 2.2 `A3` (`Clean-Base + Analytic-Res`) vs `A1` (`Clean-Base`) -> **`{g_a3['verdict']}`**",
        f"- Multi-prefix Official MAPE mean improvement: **`{g_a3['avg_mape_imp_pp']:+.4f} pp`** (per-seed: `{g_a3['per_seed_mape_imp']}`, threshold `>= +0.10 pp`)",
        f"- Change MSE relative mean improvement: **`{g_a3['avg_cmse_imp_pct']:+.2f}%`** (per-seed: `{g_a3['per_seed_cmse_imp_pct']}`, threshold `>= +5.0%`)",
        f"- Fixed-100 Macro MAPE delta (`A1 - A3`): `{g_a3['f100_imps_pp']}` (non-degrading: `{g_a3['f100_non_deg']}`)",
        f"- Both seeds same sign (`> 0`): `{g_a3['same_sign']}`",
        f"- Frozen Residual-Off Analytic-Only Change MSE vs `A1`: `{g_a3['extra']['analytic_only_vs_a1_ratios_pct']}%` (threshold `<= 105.0%` -> `{g_a3['extra']['analytic_only_ok']}`)",
        "",
        "### 2.3 `A3` Frozen Residual-Off, Analytic Parameters & Residual Energy Diagnostics",
        "",
        "| Seed | Full MAPE (`m`) | Analytic-Only MAPE (`m`) | Full ChgMSE | Analytic-Only ChgMSE | Analytic/A1 ChgMSE | `max(|eps|)` | L2 Ratio H=100/500/1k/5k (mean%) | `scale < 1` (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for r in a3_rows:
        rstr = f"{r['l2_ratio_h100_mean_pct']:.1f} / {r['l2_ratio_h500_mean_pct']:.1f} / {r['l2_ratio_h1000_mean_pct']:.1f} / {r['l2_ratio_h5000_mean_pct']:.1f}"
        md.append(
            f"| {r['seed']} | {r['full_mape_m_pct']:.4f} | {r['analytic_only_mape_m_pct']:.4f} | "
            f"{r['full_change_mse_mdec']:.6f} | {r['analytic_only_change_mse_mdec']:.6f} | {r['analytic_only_vs_a1_chg_mse_pct']:.2f}% | "
            f"{r['eps_abs_max']:.5f} | {rstr} | {r['scale_lt1_pct']:.2f}% |"
        )
    md.extend([
        "",
        "| Seed | `r0` mean (P10/P50/P90, Hit%) | `re` mean (P10/P50/P90, Hit%) | `rk` mean (P10/P50/P90, Hit%) | `lam` mean (P10/P50/P90, Hit%) | `kappa` mean (P10/P50/P90, Hit%) |",
        "|---:|---|---|---|---|---|",
    ])
    for r in a3_rows:
        cols = []
        for pn in PARAM_NAMES:
            cols.append(f"{r[f'{pn}_mean']:.5f} ({r[f'{pn}_p10']:.4f}/{r[f'{pn}_p50']:.4f}/{r[f'{pn}_p90']:.4f}, {r[f'{pn}_hit_pct']:.1f}%)")
        md.append(f"| {r['seed']} | " + " | ".join(cols) + " |")

    md.extend([
        "",
        "## 3. Prefix-Length Bucket & Per-Domain Validation Breakdown (2-Seed Means)",
        "",
        "### 3.1 Short vs Long Prefix Buckets (`Official MAPE m (%) / Change MSE m_dec`)",
        "",
        "| Bucket | `A0` (`B0-Full`) | `A1` (`Clean-Base`) | `A2` (`PhaseBand-Mamba`) | `A3` (`Analytic-Res`) |",
        "|---|---|---|---|---|",
    ])
    for bname, _, _ in BUCKETS:
        cells = []
        for arm in PHASE2B_ARMS:
            sub = [x for x in bkt_rows if x["arm"] == arm and x["bucket"] == bname]
            cells.append(f"{np.mean([x['mape_m_pct'] for x in sub]):.3f}% / {np.mean([x['change_mse_mdec'] for x in sub]):.5f}")
        md.append(f"| `{bname}` | " + " | ".join(cells) + " |")

    md.extend([
        "",
        "### 3.2 Per-Dataset Validation MAPE (`m`, %), Change MSE (`m_dec`), and `R^2` (2-Seed Means)",
        "",
        "| Dataset | `A0` MAPE / R² | `A1` MAPE / R² | `A2` MAPE / R² | `A3` MAPE / R² |",
        "|---|---|---|---|---|",
    ])
    val_domains = sorted({r["dataset"] for r in dom_rows})
    for dn in val_domains:
        cells = []
        for arm in PHASE2B_ARMS:
            sub = [x for x in dom_rows if x["arm"] == arm and x["dataset"] == dn]
            r2s = [x["multiprefix_r2"] for x in sub if x["multiprefix_r2"] != ""]
            r2_m = f"{np.mean(r2s):.4f}" if r2s else "-"
            cells.append(f"{np.mean([x['multiprefix_mape_m_pct'] for x in sub]):.3f}% / {r2_m}")
        md.append(f"| `{dn}` | " + " | ".join(cells) + " |")

    md.extend([
        "",
        "---",
        "",
        "**Phase 2B 停机状态**：已完成全部 `4 × 2 = 8` 次训练、独立门禁裁决、A3 消融与分域分析（测试集 `test_accessed = False`），等待下一步指令。",
    ])
    (OUT_DIR / "phase2b_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
