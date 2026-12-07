"""Bi-Role PR-Mamba — Phase 1 Minimal Mechanism Fast-Check (5 Arms x 2 Seeds = 10 Runs).

Single GPU, fixed Li-ion seed2024 split (578 train / 183 val; 171 test SEALED),
NO HPO, NO extra arms/domains, NO analytic decoder, NO Stage 2.
Runs mandatory Preflight before any training, executes 10 runs + frozen shuffles,
and exports concise MD/CSV validation reports under reports/birole_pr_mamba_phase1_fastcheck/.
"""
from __future__ import annotations

import copy
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import (
    DEFAULT_CACHE_PATH,
    PREFIX_LEN,
    build_or_load_cache,
    shuffle_d_soc,
    shuffle_e_cycles,
    slice_causal_prefix_batch,
)
from scripts.birole_pr_mamba_phase1.metrics import Phase1MetricAccumulator, masked_mse_loss
from scripts.birole_pr_mamba_phase1.models import PHASE1_ARMS, S1_ARMS, build_phase1_arm
from scripts.birole_pr_mamba_phase1.preflight import run_preflight

OUT_DIR = REPO_ROOT / "reports" / "birole_pr_mamba_phase1_fastcheck"
CKPT_DIR = REPO_ROOT / ".cache" / "phase1_ckpts"
SEEDS = (42, 2024)
EPOCHS = 60
PREFIXES_PER_CELL_EPOCH = 8
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 128
FAST_VAL_CUTOFFS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
FULL_VAL_CUTOFFS = tuple(range(1, PREFIX_LEN + 1))
SHUFFLE_SEEDS_D = (101, 102, 103)
SHUFFLE_SEEDS_E = (201, 202, 203)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_split_to_device(split_data: Dict[str, Any], device: torch.device, include_b0: bool = False) -> Dict[str, Any]:
    out = dict(split_data)
    gpu_keys = [
        "R", "R_mask", "E", "E_mask", "cycle_valid_mask", "qd_slot",
        "qwen3_emb", "static_meta", "soh_target", "soh_label_valid",
        "eol_cycle_number", "right_censored",
    ]
    if include_b0:
        gpu_keys.extend(["b0_mask", "b0_soh_causal", "b0_ce_ee"])
    for k in gpu_keys:
        out[k] = split_data[k].to(device)
    return out


def _evaluate_model(
    model: torch.nn.Module,
    arm: str,
    val_data: Dict[str, Any],
    scalers: Dict[str, torch.Tensor],
    cutoffs: Tuple[int, ...],
    device: torch.device,
    *,
    shuffle_mode: Optional[str] = None,
    shuffle_seed: int = 0,
    collect_telemetry: bool = False,
) -> Dict[str, Any]:
    model.eval()
    n_val = len(val_data["file_name"])
    # Build flat (cell_idx, cutoff) grid deterministically
    cell_list = torch.arange(n_val, dtype=torch.long).repeat_interleave(len(cutoffs))
    s_list = torch.tensor(cutoffs, dtype=torch.long).repeat(n_val)
    total = int(len(cell_list))
    is_b0 = (arm == "B0")

    acc = Phase1MetricAccumulator()
    gen = torch.Generator().manual_seed(shuffle_seed) if shuffle_mode is not None else None
    telem_sums: Dict[str, float] = {}
    telem_cnt = 0

    with torch.no_grad():
        for start in range(0, total, EVAL_BATCH_SIZE):
            end = min(start + EVAL_BATCH_SIZE, total)
            b_idx = cell_list[start:end]
            b_s = s_list[start:end].to(device)
            batch = slice_causal_prefix_batch(val_data, b_idx, b_s, scalers, include_b0=is_b0)
            if shuffle_mode == "d_soc":
                batch["d"] = shuffle_d_soc(batch["d"], batch["d_mask"], gen)
            elif shuffle_mode == "e_cycles":
                batch["E"] = shuffle_e_cycles(batch["E"], batch["E_mask"], gen)

            if is_b0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = model(batch).float()
            else:
                pred = model(batch)

            acc.update(
                pred,
                batch["soh_target"],
                batch["pred_mask"],
                (batch["anchor_cn"] - 1).clamp_min(0),
                batch["true_anchor_y"],
                batch["true_anchor_valid"],
                batch["dataset"],
            )
            if collect_telemetry and hasattr(model, "telemetry"):
                t = model.telemetry()
                for tk, tv in t.items():
                    telem_sums[tk] = telem_sums.get(tk, 0.0) + tv
                telem_cnt += 1

    summ = acc.summarize()
    if collect_telemetry and telem_cnt > 0:
        summ["telemetry"] = {k: v / telem_cnt for k, v in telem_sums.items()}
    else:
        summ["telemetry"] = {}
    return summ


def train_and_evaluate_run(
    arm: str,
    seed: int,
    cache: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    _set_seed(seed)
    is_b0 = (arm == "B0")
    train_dev = _move_split_to_device(cache["train"], device, include_b0=is_b0)
    val_dev = _move_split_to_device(cache["val"], device, include_b0=is_b0)
    scalers_dev = {k: v.to(device) for k, v in cache["scalers"].items()}

    model = build_phase1_arm(arm, seed=seed).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lr = 1.5e-4 if is_b0 else 1.0e-3
    wd = 0.0 if is_b0 else 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    n_train = len(cache["train"]["file_name"])
    samples_per_epoch = n_train * PREFIXES_PER_CELL_EPOCH
    steps_per_epoch = math.ceil(samples_per_epoch / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = 5 * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rng = np.random.default_rng(seed)

    best_val_mape = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    delta_d_grads: List[float] = []
    delta_e_grads: List[float] = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        # Generate N_train * 8 random prefixes uniformly from 1..100
        cell_order = np.repeat(np.arange(n_train), PREFIXES_PER_CELL_EPOCH)
        s_order = rng.integers(1, PREFIX_LEN + 1, size=len(cell_order))
        perm = rng.permutation(len(cell_order))
        cell_order = torch.from_numpy(cell_order[perm]).long()
        s_order = torch.from_numpy(s_order[perm]).long().to(device)

        ep_gd: List[float] = []
        ep_ge: List[float] = []

        for start in range(0, len(cell_order), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(cell_order))
            b_idx = cell_order[start:end]
            b_s = s_order[start:end]
            batch = slice_causal_prefix_batch(train_dev, b_idx, b_s, scalers_dev, include_b0=is_b0)

            optimizer.zero_grad(set_to_none=True)
            if is_b0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, out_n, rec_loss, align_loss, tgt_n, mask_f = model(batch, return_losses=True)
                    loss = masked_mse_loss(out_n, tgt_n, mask_f) + 100.0 * rec_loss + 10.0 * align_loss
            else:
                pred = model(batch)
                loss = masked_mse_loss(pred, batch["soh_target"], batch["pred_mask"])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            if hasattr(model, "delta_d_proj") and model.delta_d_proj[-1].weight.grad is not None:
                ep_gd.append(float(model.delta_d_proj[-1].weight.grad.detach().norm().item()))
            if hasattr(model, "delta_e_proj") and model.delta_e_proj[-1].weight.grad is not None:
                ep_ge.append(float(model.delta_e_proj[-1].weight.grad.detach().norm().item()))

            optimizer.step()
            scheduler.step()

        if ep_gd:
            delta_d_grads.append(float(np.mean(ep_gd)))
        if ep_ge:
            delta_e_grads.append(float(np.mean(ep_ge)))

        if epoch % 3 == 0 or epoch == EPOCHS:
            val_fast = _evaluate_model(model, arm, val_dev, scalers_dev, FAST_VAL_CUTOFFS, device)
            cur_mape = val_fast["official_mape_percent"]
            if cur_mape < best_val_mape:
                best_val_mape = cur_mape
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.to(device)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    safe_arm = arm.replace("Δ", "Delta")
    torch.save(best_state, CKPT_DIR / f"{safe_arm}_seed{seed}.pt")

    # Full 100-prefix official validation + fixed S=100 validation
    full_val = _evaluate_model(model, arm, val_dev, scalers_dev, FULL_VAL_CUTOFFS, device, collect_telemetry=True)
    fixed100_val = _evaluate_model(model, arm, val_dev, scalers_dev, (100,), device, collect_telemetry=False)

    # Frozen-weight mechanism controls on S1 arms (3 shuffle seeds each)
    d_shuf_res: Optional[Dict[str, float]] = None
    e_shuf_res: Optional[Dict[str, float]] = None
    if arm in S1_ARMS:
        d_runs = [_evaluate_model(model, arm, val_dev, scalers_dev, FULL_VAL_CUTOFFS, device, shuffle_mode="d_soc", shuffle_seed=sd) for sd in SHUFFLE_SEEDS_D]
        e_runs = [_evaluate_model(model, arm, val_dev, scalers_dev, FULL_VAL_CUTOFFS, device, shuffle_mode="e_cycles", shuffle_seed=se) for se in SHUFFLE_SEEDS_E]
        d_shuf_res = {
            "mape": float(np.mean([r["official_mape_percent"] for r in d_runs])),
            "change_mse": float(np.mean([r["change_mse"] for r in d_runs])),
        }
        e_shuf_res = {
            "mape": float(np.mean([r["official_mape_percent"] for r in e_runs])),
            "change_mse": float(np.mean([r["change_mse"] for r in e_runs])),
        }

    elapsed = time.perf_counter() - t0
    print(
        f"[RunDone] {arm:14s} seed={seed} | best_ep={best_epoch:2d} | "
        f"val_full_MAPE={full_val['official_mape_percent']:.4f}% | "
        f"fixed100_macroMAPE={fixed100_val['macro_mape_percent']:.4f}% | "
        f"chg_MSE={full_val['change_mse']:.6f} | {elapsed:.1f}s"
    )
    return {
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "best_epoch": best_epoch,
        "elapsed_s": elapsed,
        "full_val": full_val,
        "fixed100_val": fixed100_val,
        "d_shuffle": d_shuf_res,
        "e_shuffle": e_shuf_res,
        "delta_d_grad_mean": float(np.mean(delta_d_grads)) if delta_d_grads else None,
        "delta_e_grad_mean": float(np.mean(delta_e_grads)) if delta_e_grads else None,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 1] Device={device}, Arms={PHASE1_ARMS}, Seeds={SEEDS}")

    cache = build_or_load_cache(DEFAULT_CACHE_PATH)
    print("[Phase 1] Running mandatory Section 0 Preflight Gates...")
    try:
        pf = run_preflight(cache)
    except Exception as exc:
        print(f"BLOCKED — STOP: Preflight failed: {exc}")
        return 1
    print(f"[Preflight PASS] params={pf['param_counts']}, max_diff={pf['max_rel_param_diff']*100:.3f}%")

    # Execute exact 5 arms x 2 seeds = 10 runs
    all_runs: List[Dict[str, Any]] = []
    for arm in PHASE1_ARMS:
        for seed in SEEDS:
            res = train_and_evaluate_run(arm, seed, cache, device)
            all_runs.append(res)

    # Organize lookup (arm, seed) -> res
    by_as = {(r["arm"], r["seed"]): r for r in all_runs}

    # Evaluate GO / NO-GO Gates strictly on Validation Set
    # 1. Primary Gate: S1-IntraDelta vs S1-FUSE
    intra_mape_diffs = [by_as[("S1-FUSE", s)]["full_val"]["official_mape_percent"] - by_as[("S1-IntraDelta", s)]["full_val"]["official_mape_percent"] for s in SEEDS]
    intra_cmse_rels = [(by_as[("S1-FUSE", s)]["full_val"]["change_mse"] - by_as[("S1-IntraDelta", s)]["full_val"]["change_mse"]) / max(by_as[("S1-FUSE", s)]["full_val"]["change_mse"], 1e-12) for s in SEEDS]
    intra_f100_diffs = [by_as[("S1-FUSE", s)]["fixed100_val"]["macro_mape_percent"] - by_as[("S1-IntraDelta", s)]["fixed100_val"]["macro_mape_percent"] for s in SEEDS]
    intra_dshuf_deg = [(by_as[("S1-IntraDelta", s)]["d_shuffle"]["change_mse"] - by_as[("S1-IntraDelta", s)]["full_val"]["change_mse"]) / max(by_as[("S1-IntraDelta", s)]["full_val"]["change_mse"], 1e-12) for s in SEEDS]

    avg_intra_mape_imp = float(np.mean(intra_mape_diffs))
    avg_intra_cmse_imp = float(np.mean(intra_cmse_rels))
    avg_intra_dshuf_deg = float(np.mean(intra_dshuf_deg))
    both_seeds_intra_same = all(x > 0 for x in intra_mape_diffs) and all(x > 0 for x in intra_cmse_rels)
    f100_non_degrade_intra = float(np.mean(intra_f100_diffs)) >= -0.02 and all(x >= -0.05 for x in intra_f100_diffs)

    common_intra_cond = (
        avg_intra_cmse_imp >= 0.05
        and both_seeds_intra_same
        and f100_non_degrade_intra
        and avg_intra_dshuf_deg >= 0.03
    )
    if common_intra_cond and avg_intra_mape_imp >= 0.10:
        intra_verdict = "Intra-GO"
    elif common_intra_cond and 0.05 <= avg_intra_mape_imp < 0.10:
        intra_verdict = "Intra-CONDITIONAL-GO"
    else:
        intra_verdict = "Intra-NO-GO"

    # 2. Independent Incremental Gate: S1-BiDelta vs S1-IntraDelta (NEVER vetoes IntraDelta)
    bi_mape_diffs = [by_as[("S1-IntraDelta", s)]["full_val"]["official_mape_percent"] - by_as[("S1-BiDelta", s)]["full_val"]["official_mape_percent"] for s in SEEDS]
    bi_cmse_rels = [(by_as[("S1-IntraDelta", s)]["full_val"]["change_mse"] - by_as[("S1-BiDelta", s)]["full_val"]["change_mse"]) / max(by_as[("S1-IntraDelta", s)]["full_val"]["change_mse"], 1e-12) for s in SEEDS]
    bi_f100_diffs = [by_as[("S1-IntraDelta", s)]["fixed100_val"]["macro_mape_percent"] - by_as[("S1-BiDelta", s)]["fixed100_val"]["macro_mape_percent"] for s in SEEDS]
    bi_eshuf_deg = [(by_as[("S1-BiDelta", s)]["e_shuffle"]["change_mse"] - by_as[("S1-BiDelta", s)]["full_val"]["change_mse"]) / max(by_as[("S1-BiDelta", s)]["full_val"]["change_mse"], 1e-12) for s in SEEDS]

    avg_bi_mape_imp = float(np.mean(bi_mape_diffs))
    avg_bi_cmse_imp = float(np.mean(bi_cmse_rels))
    avg_bi_eshuf_deg = float(np.mean(bi_eshuf_deg))
    both_seeds_bi_same = all(x > 0 for x in bi_mape_diffs) and all(x > 0 for x in bi_cmse_rels)
    f100_non_degrade_bi = float(np.mean(bi_f100_diffs)) >= -0.02 and all(x >= -0.05 for x in bi_f100_diffs)

    if avg_bi_mape_imp > 0.0 and avg_bi_cmse_imp >= 0.02 and both_seeds_bi_same and f100_non_degrade_bi and avg_bi_eshuf_deg > 0.0:
        bi_verdict = "Bi-GO"
    else:
        bi_verdict = "Bi-NO-GO"

    # Write phase1_val_summary.csv
    val_rows = []
    for r in all_runs:
        fv, f100 = r["full_val"], r["fixed100_val"]
        tel = fv.get("telemetry", {})
        ds = r["d_shuffle"] or {}
        es = r["e_shuffle"] or {}
        d_deg = ((ds["change_mse"] - fv["change_mse"]) / max(fv["change_mse"], 1e-12) * 100.0) if ds else ""
        e_deg = ((es["change_mse"] - fv["change_mse"]) / max(fv["change_mse"], 1e-12) * 100.0) if es else ""
        val_rows.append({
            "arm": r["arm"],
            "seed": r["seed"],
            "trainable_params": r["params"],
            "best_epoch": r["best_epoch"],
            "elapsed_s": round(r["elapsed_s"], 2),
            "val_official_mape_pct": round(fv["official_mape_percent"], 5),
            "val_fixed100_macro_mape_pct": round(f100["macro_mape_percent"], 5),
            "val_fixed100_point_mape_pct": round(f100["official_mape_percent"], 5),
            "val_mae": round(fv["mae"], 6),
            "val_rmse": round(fv["rmse"], 6),
            "val_total_mse": round(fv["total_mse"], 8),
            "val_anchor_mse": round(fv["anchor_mse"], 8),
            "val_change_mse": round(fv["change_mse"], 8),
            "val_cross_term": round(fv["cross_term"], 8),
            "val_overall_r2": round(fv["overall_r2"], 6) if fv["overall_r2"] is not None else "",
            "d_shuffle_mape_pct": round(ds["mape"], 5) if ds else "",
            "d_shuffle_change_mse": round(ds["change_mse"], 8) if ds else "",
            "d_shuffle_change_mse_delta_pct": round(d_deg, 3) if d_deg != "" else "",
            "e_shuffle_mape_pct": round(es["mape"], 5) if es else "",
            "e_shuffle_change_mse": round(es["change_mse"], 8) if es else "",
            "e_shuffle_change_mse_delta_pct": round(e_deg, 3) if e_deg != "" else "",
            "delta_d_grad_mean": round(r["delta_d_grad_mean"], 6) if r["delta_d_grad_mean"] is not None else "",
            "delta_e_grad_mean": round(r["delta_e_grad_mean"], 6) if r["delta_e_grad_mean"] is not None else "",
            "local_sat_low": round(tel["local_sat_low"], 5) if "local_sat_low" in tel else "",
            "local_sat_high": round(tel["local_sat_high"], 5) if "local_sat_high" in tel else "",
            "hist0_sat_low": round(tel["hist0_sat_low"], 5) if "hist0_sat_low" in tel else "",
            "hist0_sat_high": round(tel["hist0_sat_high"], 5) if "hist0_sat_high" in tel else "",
            "hist1_sat_low": round(tel["hist1_sat_low"], 5) if "hist1_sat_low" in tel else "",
            "hist1_sat_high": round(tel["hist1_sat_high"], 5) if "hist1_sat_high" in tel else "",
        })
    with (OUT_DIR / "phase1_val_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(val_rows[0].keys()))
        w.writeheader()
        w.writerows(val_rows)

    # Write phase1_domain_r2.csv
    dom_rows = []
    for r in all_runs:
        for ds_name, r2_val in sorted(r["full_val"]["domain_r2"].items()):
            f100_r2 = r["fixed100_val"]["domain_r2"].get(ds_name)
            dom_rows.append({
                "arm": r["arm"],
                "seed": r["seed"],
                "dataset": ds_name,
                "val_multiprefix_r2": round(r2_val, 6) if r2_val is not None else "",
                "val_fixed100_r2": round(f100_r2, 6) if f100_r2 is not None else "",
            })
    with (OUT_DIR / "phase1_domain_r2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dom_rows[0].keys()))
        w.writeheader()
        w.writerows(dom_rows)

    # Aggregate 2-seed means for MD report
    md = [
        "# Bi-Role PR-Mamba — Phase 1 Minimal Mechanism Fast-Check (Validation Report)",
        "",
        f"- **Primary Gate (`S1-IntraΔ` vs `S1-FUSE`)**: **{intra_verdict}**",
        f"- **Incremental Gate (`S1-BiΔ` vs `S1-IntraΔ`, decoupled)**: **{bi_verdict}**",
        "- **Test Set Lock**: **`test_accessed = False`** (`171` test batteries strictly untouched).",
        f"- **Data Lock**: Li-ion `seed2024` V10 reconstructed cohort (`578` train / `183` val), `EPOCHS={EPOCHS}`, single GPU (`{device}`).",
        "",
        "## 0. Mandatory Preflight Summary",
        "",
        f"- S1 Parameter Counts & Parity: `S1-FUSE={pf['param_counts']['S1-FUSE']:,}`, `S1-IntraΔ={pf['param_counts']['S1-IntraDelta']:,}`, `S1-BiΔ={pf['param_counts']['S1-BiDelta']:,}` (max diff **`{pf['max_rel_param_diff']*100:.3f}% <= 1.0%`**).",
        f"- Zero-Init Equivalence: `max_abs_diff = {pf['zero_init_max_diff']}`.",
        f"- Step-0 `Δ` Gradients: `S1-IntraΔ d_proj={pf['S1-IntraDelta_delta_d_grad_norm']:.3e}`, `S1-BiΔ d_proj={pf['S1-BiDelta_delta_d_grad_norm']:.3e}`, `S1-BiΔ e_proj={pf['bi_delta_e_grad_norm']:.3e}` (`B/C` strictly untouched).",
        "- Missing-Cycle State Preservation, `anchor_age = S - anchor_cn`, Zero-Capacity Exclusion, Dual Metrics, and Shuffle Marginal Invariance: **ALL PASS**.",
        "",
        "## 1. Validation Performance & Error Decomposition (2-Seed Means + Per-Seed)",
        "",
        "| Arm | Params | Val Official MAPE (%) | Val Fixed-100 Macro MAPE (%) | Total MSE | Anchor MSE | Change MSE | Cross-Term | Overall R² |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in PHASE1_ARMS:
        sub = [by_as[(arm, s)] for s in SEEDS]
        m_om = float(np.mean([x["full_val"]["official_mape_percent"] for x in sub]))
        m_f1 = float(np.mean([x["fixed100_val"]["macro_mape_percent"] for x in sub]))
        m_tm = float(np.mean([x["full_val"]["total_mse"] for x in sub]))
        m_am = float(np.mean([x["full_val"]["anchor_mse"] for x in sub]))
        m_cm = float(np.mean([x["full_val"]["change_mse"] for x in sub]))
        m_xt = float(np.mean([x["full_val"]["cross_term"] for x in sub]))
        m_r2 = float(np.mean([x["full_val"]["overall_r2"] for x in sub if x["full_val"]["overall_r2"] is not None]))
        md.append(
            f"| `{arm}` | {sub[0]['params']:,} | **{m_om:.4f}** | {m_f1:.4f} | {m_tm:.6f} | {m_am:.6f} | {m_cm:.6f} | {m_xt:+.6f} | {m_r2:.4f} |"
        )

    md.extend([
        "",
        "### Per-Seed Detail, Shuffles & Δ Diagnostics",
        "",
        "| Arm | Seed | Official MAPE (%) | Fixed-100 Macro (%) | Change MSE | d-Shuf ΔChgMSE | E-Shuf ΔChgMSE | `||grad Δ_d||` | `||grad Δ_E||` | Local Sat (L/H) | Hist0 Sat (L/H) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for row in val_rows:
        loc_sat = f"{row['local_sat_low']}/{row['local_sat_high']}" if row["local_sat_low"] != "" else "-"
        h0_sat = f"{row['hist0_sat_low']}/{row['hist0_sat_high']}" if row["hist0_sat_low"] != "" else "-"
        md.append(
            f"| `{row['arm']}` | {row['seed']} | {row['val_official_mape_pct']:.4f} | {row['val_fixed100_macro_mape_pct']:.4f} | "
            f"{row['val_change_mse']:.6f} | {row['d_shuffle_change_mse_delta_pct']}% | {row['e_shuffle_change_mse_delta_pct']}% | "
            f"{row['delta_d_grad_mean'] or '-'} | {row['delta_e_grad_mean'] or '-'} | {loc_sat} | {h0_sat} |"
        )

    md.extend([
        "",
        "## 2. Gate Adjudication Details",
        "",
        f"### 2.1 Primary Gate (`S1-IntraΔ` vs `S1-FUSE`) -> **{intra_verdict}**",
        f"- Mean Official MAPE improvement: **`{avg_intra_mape_imp:+.4f} pp`** (per-seed: `{[round(x,4) for x in intra_mape_diffs]}`)",
        f"- Mean Change MSE relative improvement: **`{avg_intra_cmse_imp*100:+.2f}%`** (per-seed: `{[round(x*100,2) for x in intra_cmse_rels]}`)",
        f"- Fixed-100 Macro MAPE delta (`FUSE - IntraΔ`): `{[round(x,4) for x in intra_f100_diffs]}` (non-degrading: `{f100_non_degrade_intra}`)",
        f"- Frozen `d`-SOC Shuffle Change MSE degradation on `S1-IntraΔ`: **`{avg_intra_dshuf_deg*100:+.2f}%`** (per-seed: `{[round(x*100,2) for x in intra_dshuf_deg]}`)",
        "",
        f"### 2.2 Incremental Gate (`S1-BiΔ` vs `S1-IntraΔ`, Decoupled) -> **{bi_verdict}**",
        f"- Mean Official MAPE improvement: **`{avg_bi_mape_imp:+.4f} pp`** (per-seed: `{[round(x,4) for x in bi_mape_diffs]}`)",
        f"- Mean Change MSE relative improvement: **`{avg_bi_cmse_imp*100:+.2f}%`** (per-seed: `{[round(x*100,2) for x in bi_cmse_rels]}`)",
        f"- Fixed-100 Macro MAPE delta (`IntraΔ - BiΔ`): `{[round(x,4) for x in bi_f100_diffs]}` (non-degrading: `{f100_non_degrade_bi}`)",
        f"- Frozen `E`-cycle Shuffle Change MSE degradation on `S1-BiΔ`: **`{avg_bi_eshuf_deg*100:+.2f}%`** (per-seed: `{[round(x*100,2) for x in bi_eshuf_deg]}`)",
        "",
        "### 2.3 Per-Domain Validation `R^2` (2-Seed Means, Multi-Prefix `S=1..100`)",
        "",
    ])
    val_domains = sorted(all_runs[0]["full_val"]["domain_r2"].keys())
    md.append("| Arm | " + " | ".join(f"`{d}`" for d in val_domains) + " |")
    md.append("|---|" + "|".join("---" for _ in val_domains) + "|")
    for arm in PHASE1_ARMS:
        vals_d = []
        for dn in val_domains:
            r2s = [by_as[(arm, s)]["full_val"]["domain_r2"][dn] for s in SEEDS if by_as[(arm, s)]["full_val"]["domain_r2"][dn] is not None]
            vals_d.append(f"{float(np.mean(r2s)):.4f}" if r2s else "-")
        md.append(f"| `{arm}` | " + " | ".join(vals_d) + " |")

    (OUT_DIR / "phase1_fastcheck_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Phase 1 COMPLETE] Primary={intra_verdict}, Incremental={bi_verdict}. Reports written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
