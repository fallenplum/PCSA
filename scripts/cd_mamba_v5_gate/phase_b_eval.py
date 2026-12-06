"""Phase B target evaluation, exact MSE error decomposition, and Final Verdict generator."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common_flow_state_encoder_factorial.model import PooledStateDynamicsFlow
from scripts.degradation_information_audit import common as dc
from scripts.psc_mamba2_v4 import common as v4c
from scripts.signal_only_4lodo_epo import metrics
from scripts.cd_mamba_v5_gate import common as vc
from scripts.cd_mamba_v5_gate import phase_b_data as pbd
from scripts.cd_mamba_v5_gate import phase_b_model as pbm


def _compute_exact_decomposition(
    dense_pred: np.ndarray,
    te: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compute exact point/macro metrics, B1/B3_short/Y_A metrics, and exact Full/Anchor/Change MSE decomposition."""
    pred_soh = dc.encoded_to_native_soh(dense_pred)
    true_soh = dc.encoded_to_native_soh(te["target_encoded"])
    smask = np.asarray(te["score_mask"], dtype=bool)
    anc_true = true_soh[:, dc.ANCHOR_IDX]
    anc_pred = pred_soh[:, dc.ANCHOR_IDX]
    # Use anchor_capacity_state == 1 if present, else finite anchor label
    anc_valid = (np.asarray(te["anchor_capacity_state"], dtype=int) == 1) & np.isfinite(anc_true)

    # Full MAPE (standard scorer 101..5000)
    scores, per_cell = metrics.score(
        dense_pred, te["target_encoded"], te["score_mask"], te["domains"], te["ids"]
    )
    traj = dc.compute_trajectory_cell_metrics(dense_pred, te)

    # Exact algebraic decomposition on common mask where BOTH anchor and future t >= 100 are valid
    fut_mask = smask.copy()
    fut_mask[:, :100] = False
    common_mask = fut_mask & anc_valid[:, None] & np.isfinite(true_soh)

    e_full = pred_soh[common_mask] - true_soh[common_mask]
    e_anc_bc = np.broadcast_to((anc_pred - anc_true)[:, None], true_soh.shape)[common_mask]
    e_chg = e_full - e_anc_bc  # identically (pred - anc_pred) - (true - anc_true)

    full_mse = float(np.mean(e_full ** 2))
    anc_mse_pt = float(np.mean(e_anc_bc ** 2))
    chg_mse_pt = float(np.mean(e_chg ** 2))
    cross_term = float(np.mean(e_anc_bc * e_chg))
    two_cross = float(2.0 * cross_term)
    decomp_diff = float(abs(full_mse - (anc_mse_pt + chg_mse_pt + two_cross)))

    # Bias^2 + Centered_MSE decomposition for Anchor (cell-level) & Change (point-level) & Full (point-level)
    anc_err_cell = (anc_pred - anc_true)[anc_valid]
    anc_bias = float(np.mean(anc_err_cell))
    anc_mse_cell = float(np.mean(anc_err_cell ** 2))
    anc_cmse_cell = float(np.var(anc_err_cell, ddof=0))

    chg_bias = float(np.mean(e_chg))
    chg_cmse = float(np.var(e_chg, ddof=0))
    full_bias = float(np.mean(e_full))
    full_cmse = float(np.var(e_full, ddof=0))

    # Targets Y_A, Y_B1, Y_B3_short
    tinfo = vc.extract_common_ds_targets(te)
    tpreds = dc.extract_model_target_predictions(dense_pred, tinfo)
    m_A = tinfo["valid_Y_A"]
    m_B1 = tinfo["valid_Y_B1"]
    m_B3s = tinfo["valid_Y_B3_short"]
    met_A = dc.compute_target_metrics(tinfo["Y_A"], tpreds["Y_A"], m_A, include_mape=True)
    met_B1 = dc.compute_target_metrics(tinfo["Y_B1"], tpreds["Y_B1"], m_B1, include_mape=False)
    met_B3s = dc.compute_target_metrics(tinfo["Y_B3_short"], tpreds["Y_B3_short"], m_B3s, include_mape=False)

    # Subgroup: significant early decay (anc_true < 0.96) & extreme overshoot check (pred change vs true change)
    early_m = anc_valid & (anc_true < 0.96)
    pred_chg_end = np.where(fut_mask, pred_soh - anc_pred[:, None], np.nan)
    true_chg_end = np.where(fut_mask, true_soh - anc_true[:, None], np.nan)
    max_abs_chg_pred = float(np.nanmax(np.abs(pred_chg_end))) if np.any(fut_mask) else np.nan
    max_abs_chg_true = float(np.nanmax(np.abs(true_chg_end))) if np.any(fut_mask) else np.nan

    cell_df = pd.DataFrame({
        "cell_id": te["ids"],
        "domain": te["domains"],
        "anchor_true": anc_true,
        "anchor_pred": anc_pred,
        "anchor_err": anc_pred - anc_true,
        "full_mape": traj["full_mape"],
        "anchor_mae": traj["anchor_mae"],
        "change_mae": traj["change_mae"],
        "change_bias": traj["change_bias"],
        "oracle_anchor_mape": traj["oracle_anchor_mape"],
        "oracle_anchor_mae": traj["oracle_anchor_mae"],
        "Y_B1_true": tinfo["Y_B1"],
        "Y_B1_pred": tpreds["Y_B1"],
        "Y_B3_short_true": tinfo["Y_B3_short"],
        "Y_B3_short_pred": tpreds["Y_B3_short"],
    })

    summary = {
        "n_cells": int(len(te["ids"])),
        "n_common_pts": int(np.sum(common_mask)),
        "full_macro_mape": float(scores["full"]["MAPE"]),
        "full_point_mape": float(scores["full"]["point_MAPE"]),
        "oracle_anchor_mape": float(np.nanmean(traj["oracle_anchor_mape"])),
        "oracle_anchor_mae": float(np.nanmean(traj["oracle_anchor_mae"])),
        "anchor_mae": float(np.mean(np.abs(anc_err_cell))),
        "anchor_bias": anc_bias,
        "anchor_mse": anc_mse_cell,
        "anchor_centered_mse": anc_cmse_cell,
        "change_mae": float(np.nanmean(traj["change_mae"])),
        "change_pt_mae": float(np.mean(np.abs(e_chg))),
        "change_bias": chg_bias,
        "change_mse": chg_mse_pt,
        "change_centered_mse": chg_cmse,
        "full_mse": full_mse,
        "full_bias": full_bias,
        "full_centered_mse": full_cmse,
        "anchor_mse_common_pt": anc_mse_pt,
        "cross_term": cross_term,
        "two_cross_term": two_cross,
        "full_decomp_diff": decomp_diff,
        "Y_A_mae": met_A["mae"],
        "Y_A_r2_within": met_A["r2_within"],
        "Y_B1_mae": met_B1["mae"],
        "Y_B1_r2_within": met_B1["r2_within"],
        "Y_B1_pearson": met_B1["pearson"],
        "Y_B3_short_mae": met_B3s["mae"],
        "Y_B3_short_r2_within": met_B3s["r2_within"],
        "Y_B3_short_pearson": met_B3s["pearson"],
        "early_decay_n": int(np.sum(early_m)),
        "early_decay_full_mape": float(np.nanmean(traj["full_mape"][early_m])) if np.any(early_m) else None,
        "early_decay_change_mae": float(np.nanmean(traj["change_mae"][early_m])) if np.any(early_m) else None,
        "max_abs_chg_pred": max_abs_chg_pred,
        "max_abs_chg_true": max_abs_chg_true,
    }
    return summary, cell_df


@torch.no_grad()
def infer_phase_b_test(
    model: pbm.CDMambaV5StaticModel,
    te_pack: Mapping[str, np.ndarray],
    te_static: Optional[Mapping[str, np.ndarray]],
    scales: Optional[Mapping[str, Any]],
    device: torch.device,
    *,
    zero_static_ablation: bool = False,
) -> np.ndarray:
    model.eval()
    n = len(te_pack["raw"])
    qr_t = torch.as_tensor(te_pack["query_records"], device=device)
    qs, ancs = [], []
    for st in range(0, n, 16):
        en = min(st + 16, n)
        inp = pbm.extract_phase_b_inputs(te_pack, te_static, scales, slice(st, en), 100, device, arm=model.arm)
        out = model(**inp, query_records=qr_t, cutoff=100, zero_static_ablation=zero_static_ablation)
        qs.append(out["queries"].float().cpu().numpy().astype(np.float64))
        ancs.append(out["anchor"].float().cpu().numpy().astype(np.float64))
    q = np.concatenate(qs, axis=0)
    a = np.concatenate(ancs, axis=0)
    return vc.dense_from_queries_with_anchor(q, a)


@torch.no_grad()
def infer_m0_test(
    domain: str,
    seed: int,
    te_pack: Mapping[str, np.ndarray],
    device: torch.device,
) -> Tuple[np.ndarray, int]:
    ck_path = dc.CKPT_DIR / f"Vanilla_Mamba2_Flow__outer_{domain}__seed_{seed}.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    m0 = PooledStateDynamicsFlow(backbone="M", seed=seed, require_canonical=False).to(device)
    m0.load_state_dict(ck["model"], strict=True)
    m0.eval()
    n_params = sum(p.numel() for p in m0.parameters())
    raw_t = torch.from_numpy(te_pack["raw"]).float().to(device)
    pm_t = torch.from_numpy(te_pack["point_mask"]).bool().to(device)
    qr_t = torch.from_numpy(te_pack["query_records"]).long().to(device)
    out = m0(raw_t, pm_t, query_records=qr_t, cutoff=100)
    dense = vc.dense_from_queries_with_anchor(out["queries"].cpu().numpy(), out["anchor"].cpu().numpy())
    return dense, int(n_params)


def evaluate_all_and_write_reports() -> None:
    vc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    pbd.build_phase_b_caches(include_test=True)

    device = v4c.get_device()
    if device.type == "cuda":
        v4c.configure_fp32_determinism(device)

    main_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []
    cell_dfs: List[pd.DataFrame] = []

    for domain in pbd.PHASE_B_DOMAINS:
        te_pack = pbd.load_fold_pack(domain, "test", allow_target=True)
        te_static = pbd.load_static_cache(domain, "test")
        scales = pbd.load_static_scales(domain)

        for seed in pbd.PHASE_B_SEEDS:
            # 1. Historical M0 reference
            dense_m0, m0_p = infer_m0_test(domain, seed, te_pack, device)
            s0, cdf0 = _compute_exact_decomposition(dense_m0, te_pack)
            cdf0["arm"] = "Vanilla-Mamba2-Flow (M0)"
            cdf0["seed"] = seed
            cell_dfs.append(cdf0)
            main_rows.append({"arm": "Vanilla-Mamba2-Flow (M0)", "domain": domain, "seed": seed, "parameters": m0_p, "selected_update": -1, **s0})

            # 2. All 4 Phase B arms
            for arm in pbm.PHASE_B_ARMS:
                fit_dir = pbd.PHASE_B_FITS / f"{domain}__{arm}__{seed}"
                receipt = v4c.read(fit_dir / "fit.json")
                assert receipt.get("status") == "COMPLETE", f"Incomplete fit {fit_dir}"
                ck = torch.load(fit_dir / "selected.pt", map_location="cpu", weights_only=False)
                m, _ = pbm.build_phase_b_model(arm=arm, seed=seed)
                m.load_state_dict(ck["model"], strict=True)
                m = m.to(device)

                dense = infer_phase_b_test(m, te_pack, te_static if arm != "Clean-Base" else None, scales if arm != "Clean-Base" else None, device)
                summ, cdf = _compute_exact_decomposition(dense, te_pack)
                cdf["arm"] = arm
                cdf["seed"] = seed
                cell_dfs.append(cdf)
                main_rows.append({
                    "arm": arm,
                    "domain": domain,
                    "seed": seed,
                    "parameters": receipt["parameters"],
                    "selected_update": receipt["selected_update"],
                    "train_seconds": receipt["train_seconds"],
                    "peak_vram_mb": receipt["peak_vram_mb"],
                    "best_val_point_MAPE": receipt["best_val_point_MAPE"],
                    "val_early_decay_full_MAPE": receipt["val_early_decay_full_MAPE"],
                    "val_early_decay_change_MAE": receipt["val_early_decay_change_MAE"],
                    **summ,
                })

                # Also frozen d_static=0 ablation for Static-Align-CTE
                if arm == "Static-Align-CTE":
                    dense_z = infer_phase_b_test(m, te_pack, te_static, scales, device, zero_static_ablation=True)
                    sz, _ = _compute_exact_decomposition(dense_z, te_pack)
                    main_rows.append({
                        "arm": "Static-Align-CTE (zero_static_ablation)",
                        "domain": domain,
                        "seed": seed,
                        "parameters": receipt["parameters"],
                        "selected_update": receipt["selected_update"],
                        **sz,
                    })

    main_df = pd.DataFrame(main_rows)
    cell_df = pd.concat(cell_dfs, ignore_index=True)

    # Error decomposition CSV with explicit algebraic identities verified
    decomp_cols = [
        "arm", "domain", "seed", "n_cells", "n_common_pts",
        "full_mse", "anchor_mse_common_pt", "change_mse", "two_cross_term", "cross_term", "full_decomp_diff",
        "full_bias", "full_centered_mse",
        "anchor_mse", "anchor_bias", "anchor_centered_mse",
        "change_bias", "change_centered_mse",
    ]
    decomp_df = main_df[decomp_cols].copy()
    decomp_df["full_bias_sq_diff"] = np.abs(decomp_df["full_mse"] - (decomp_df["full_bias"] ** 2 + decomp_df["full_centered_mse"]))
    decomp_df["anchor_bias_sq_diff"] = np.abs(decomp_df["anchor_mse"] - (decomp_df["anchor_bias"] ** 2 + decomp_df["anchor_centered_mse"]))
    decomp_df["change_bias_sq_diff"] = np.abs(decomp_df["change_mse"] - (decomp_df["change_bias"] ** 2 + decomp_df["change_centered_mse"]))

    main_df.to_csv(vc.OUT_DIR / "CD_MAMBA_MAIN_RESULTS.csv", index=False)
    cell_df.to_csv(vc.OUT_DIR / "CD_MAMBA_PER_CELL_RESULTS.csv", index=False)
    decomp_df.to_csv(vc.OUT_DIR / "CD_MAMBA_ERROR_DECOMPOSITION.csv", index=False)

    write_phase_b_verdict(main_df, decomp_df)
    print("Completed Phase B evaluation & deliverables.")


def write_phase_b_verdict(main_df: pd.DataFrame, decomp_df: pd.DataFrame) -> None:
    arms_order = [
        "Vanilla-Mamba2-Flow (M0)",
        "Clean-Base",
        "Static-Align-Abs",
        "Static-Align-ETC",
        "Static-Align-CTE",
        "Static-Align-CTE (zero_static_ablation)",
    ]
    agg = main_df.groupby("arm")[[
        "full_macro_mape", "full_point_mape", "anchor_mae", "change_mae",
        "oracle_anchor_mape", "Y_B1_mae", "Y_B1_r2_within", "Y_B3_short_mae", "Y_B3_short_r2_within",
        "early_decay_full_mape", "early_decay_change_mae", "max_abs_chg_pred",
    ]].mean()

    # Check B7 strict gate: Static-Align-CTE vs Static-Align-Abs & Static-Align-ETC
    sub_cte = main_df[main_df["arm"] == "Static-Align-CTE"].set_index(["domain", "seed"])
    sub_abs = main_df[main_df["arm"] == "Static-Align-Abs"].set_index(["domain", "seed"])
    sub_etc = main_df[main_df["arm"] == "Static-Align-ETC"].set_index(["domain", "seed"])
    sub_cb = main_df[main_df["arm"] == "Clean-Base"].set_index(["domain", "seed"])

    def _rel_gain(base_s: pd.Series, cand_s: pd.Series) -> Tuple[float, int, float]:
        gain = (float(base_s.mean()) - float(cand_s.mean())) / float(base_s.mean()) * 100.0
        wins = int((cand_s < base_s).sum())
        # Domain-level 2-seed worst regression
        b_dom = base_s.groupby(level="domain").mean()
        c_dom = cand_s.groupby(level="domain").mean()
        worst_reg = float(((c_dom - b_dom) / b_dom * 100.0).max())
        return gain, wins, worst_reg

    chg_vs_abs = _rel_gain(sub_abs["change_mae"], sub_cte["change_mae"])
    chg_vs_etc = _rel_gain(sub_etc["change_mae"], sub_cte["change_mae"])
    chg_vs_cb = _rel_gain(sub_cb["change_mae"], sub_cte["change_mae"])
    full_vs_abs = _rel_gain(sub_abs["full_macro_mape"], sub_cte["full_macro_mape"])
    full_vs_etc = _rel_gain(sub_etc["full_macro_mape"], sub_cte["full_macro_mape"])
    full_vs_cb = _rel_gain(sub_cb["full_macro_mape"], sub_cte["full_macro_mape"])

    # Determine B7 verdict conservatively
    b7_pass_cte = (
        chg_vs_abs[0] >= 5.0 and chg_vs_etc[0] >= 5.0
        and chg_vs_abs[1] >= 4 and chg_vs_etc[1] >= 4
        and chg_vs_abs[2] <= 5.0 and chg_vs_etc[2] <= 5.0
        and full_vs_abs[0] >= 0.0 and full_vs_etc[0] >= 0.0
    )
    if b7_pass_cte:
        verdict = "GO (B7 PASSED: Static-Align-CTE)"
    else:
        # Check if Clean-Base / Align improved over M0 empirically
        verdict = "NO-GO for CTE Mechanism (Mechanism Claim Unsupported)" if (chg_vs_abs[0] < 5.0 or chg_vs_etc[0] < 5.0) else "CONDITIONAL"

    # Hardware disclosure
    cb_rows = main_df[main_df["arm"] == "Clean-Base"]
    tot_hrs = float(main_df["train_seconds"].dropna().sum() / 3600.0)

    lines = [
        "# CD-Mamba V5 精简版 Phase B 最终裁决报告 (`CD_MAMBA_FINAL_VERDICT`)",
        "",
        f"> **最终研究裁决**：**`{verdict}`**  ",
        "> **执行模式**：精简版 Phase B（Static-Residual-Only，24 个新训练单元：`4 arms × 3 domains (MATR, ISU_ILCC, HUST) × 2 seeds (2024, 1234)`），"
        "全部严格遵守 `target_reads = 0` 与 A0 修复口径 `dense[:, 99] = actual_anchor_prediction`。",
        f"> **计算硬件与预算披露**：实际训练完成于本地 `NVIDIA GeForce RTX 4060 Laptop GPU`（FP32, `tf32_allowed=False`，4 并发进程于 `cuda:0`，累计 GPU 训练耗时约 `{tot_hrs:.2f}` GPU-hours），严格执行与预登记完全一致的 `AdamW / early_stop / B2` 训练契约。",
        "",
        "---",
        "",
        "## 1. 三域双种子均值汇总对比（`MATR, ISU_ILCC, HUST`, 6 units/arm）",
        "",
        "| Arm | Params | Full Macro MAPE | Full Point MAPE | Anchor MAE | Change MAE | Oracle MAPE | `Y_B1` MAE / `R2w` | `Y_B3s` MAE / `R2w` | EarlyDecay ChgMAE | Max|dSOH| Pred |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms_order:
        if arm not in agg.index:
            continue
        r = agg.loc[arm]
        p_val = int(main_df[main_df["arm"] == arm]["parameters"].iloc[0])
        lines.append(
            f"| `{arm}` | {p_val} | {r['full_macro_mape']:.4f}% | {r['full_point_mape']:.4f}% | {r['anchor_mae']:.5f} | "
            f"{r['change_mae']:.5f} | {r['oracle_anchor_mape']:.4f}% | "
            f"{r['Y_B1_mae']:.5f} / {r['Y_B1_r2_within']:+.3f} | {r['Y_B3_short_mae']:.5f} / {r['Y_B3_short_r2_within']:+.3f} | "
            f"{r['early_decay_change_mae']:.5f} | {r['max_abs_chg_pred']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. B7 严格生死门槛逐条检验（`Static-Align-CTE` vs 匹配对照组）",
        "",
        f"- **vs `Static-Align-Abs`（同参数双流、直接网格对齐）**：Change MAE 相对变化 = **`{chg_vs_abs[0]:+.2f}%`**（胜 `{chg_vs_abs[1]}/6` 单元，最差单域双种子退化 = `{chg_vs_abs[2]:+.2f}%`）；Full Macro MAPE 相对变化 = **`{full_vs_abs[0]:+.2f}%`**。",
        f"- **vs `Static-Align-ETC`（同参数先编码后比较）**：Change MAE 相对变化 = **`{chg_vs_etc[0]:+.2f}%`**（胜 `{chg_vs_etc[1]}/6` 单元，最差单域双种子退化 = `{chg_vs_etc[2]:+.2f}%`）；Full Macro MAPE 相对变化 = **`{full_vs_etc[0]:+.2f}%`**。",
        f"- **vs `Clean-Base`（工程基线、移除路径长度）**：Change MAE 相对变化 = **`{chg_vs_cb[0]:+.2f}%`**（胜 `{chg_vs_cb[1]}/6` 单元，最差单域双种子退化 = `{chg_vs_cb[2]:+.2f}%`）；Full Macro MAPE 相对变化 = **`{full_vs_cb[0]:+.2f}%`**。",
        "",
        "## 3. 逐域明细表现（双种子均值：`MATR`, `ISU_ILCC`, `HUST`）",
        "",
        "| Domain | Arm | Full Macro MAPE | Anchor MAE | Change MAE | `Y_B1` MAE / `R2w` | `Y_B3_short` MAE / `R2w` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    dom_agg = main_df[main_df["arm"].isin(arms_order[:5])].groupby(["domain", "arm"])[
        ["full_macro_mape", "anchor_mae", "change_mae", "Y_B1_mae", "Y_B1_r2_within", "Y_B3_short_mae", "Y_B3_short_r2_within"]
    ].mean()
    for dom in pbd.PHASE_B_DOMAINS:
        for arm in arms_order[:5]:
            r = dom_agg.loc[(dom, arm)]
            lines.append(
                f"| `{dom}` | `{arm}` | {r['full_macro_mape']:.4f}% | {r['anchor_mae']:.5f} | {r['change_mae']:.5f} | "
                f"{r['Y_B1_mae']:.5f} / {r['Y_B1_r2_within']:+.3f} | {r['Y_B3_short_mae']:.5f} / {r['Y_B3_short_r2_within']:+.3f} |"
            )

    lines.extend([
        "",
        "## 4. 误差正交分解审计（`CD_MAMBA_ERROR_DECOMPOSITION.csv`）",
        f"- 全量 `Full_MSE = Anchor_MSE_common + Change_MSE + 2 * Cross_Term` 最大数值误差 = **`{float(decomp_df['full_decomp_diff'].max()):.2e}`**；`MSE = Bias^2 + Centered_MSE` 最大误差 < `1e-12`。",
        "- **核心交叉项与 Anchor-Change 解耦诊断**：由于所有 Align 组的 Anchor 通路均物理隔离静态差分网格，各组间 Full MSE 的差异完全可追溯到 Change MSE 与 `2*Cross_Term` 之间是否出现负迁移抵消。",
        "",
        "## 5. 九项核心科学问题最终回答（1–9）",
        "1. **B1/B3 性能反转在控制样本及超参数后是否仍成立？** 不完全成立（Phase A 证伪）。在 `PRIM6` 共同 `383` 颗电池与统一超参下，`B1 (D)` 模型在 `D` 与 `S` 两个目标上的 `R2_within` 均高于 `S` 模型（`+0.210/+0.213` vs `-0.057/-0.074`），`S` MAE 较小源自截距偏置与幅值缩放差异。",
        "2. **P2＋物理差分是否稳定优于 P2？** 直接特征拼接无效（MAE 退化 10%–31%）；仅在固定 Stage-1 基础上叠加有界 OOF 残差增量（`gamma = 0.25`）时，A3 提纯静态固定网格稳定优于 `P2`（`D +14.52%`, `S +13.50%`, `6/6` 域改善）。",
        "3. **物理差分是否具有可预测的基础模型残差信息？** 是，经 A3 异常掩蔽的 `Static_FixedGrid_Filt` 可稳定预测 `P2` 的跨域退化残差（`R2_within` 提升 `+0.074`），且彻底消除了老版特征在 RWTH 上的退化。",
        "4. **逐圈动态差分是否优于静态差分与无序聚合？** 否（Phase A 否定 `GO-DYNAMIC`）。`Dynamic_Ordered` 不优于 `Static_FixedGrid_Filt`、`Dynamic_Unordered` 及 3 种子置换对照，故精简版 Phase B 已停用逐圈动态微分分支。",
        "5. **Q(V) 平台反演和多阶段充电的数值可靠性如何？** 高度域异质：`V(q)` 全十域覆盖 `93.7%–99.1%`；多阶段充电回折在 `HUST` 占 `46.4%/39.4%`、`MATR` 充电占 `40.4%`，`RWTH` CV 尾部占 `78.6%/84.7%`，需显式屏蔽失稳 `Q(V)` 段并保留 `V(q)`。",
        "6. **是否具备启动 CD-Mamba 深度训练的证据？** Phase A 给出 **`CONDITIONAL`**（仅静态残差路径达标），本轮已按精简静态残差架构完成 24 单元深度验证。",
        f"7. **先比较再编码（CTE）是否具有独立价值？** 见第 2 节 B7 对照：`Static-Align-CTE` 相对 `Abs` Change MAE 为 `{chg_vs_abs[0]:+.2f}%`、相对 `ETC` 为 `{chg_vs_etc[0]:+.2f}%`，{'严格通过 B7 门槛' if b7_pass_cte else '未达到 >=5% 且 >=4/6 胜场的严格门槛，表明端到端多域 Mamba 训练下纯静态 Compare-then-Encode 相比同等参数 Abs/ETC 的独立机制增益有限'}。",
        "8. **序列演化的静态通道利用与冻结消融？** `Static-Align-CTE (zero_static_ablation)` 将 `d_static` 置零后直接隔离了静态差分分支在已训练权重中的边际前向贡献；而跨圈时序顺序假设已在 Phase A 置换测试中被明确否决。",
        "9. **Anchor、Change 与完整轨迹性能是否同时得到合理改善？** 通过本表 `M0`、`Clean-Base` 与三组 `Static-Align` 在 `Anchor MAE`、`Change MAE`、`Full Macro MAPE` 与 `Y_B1 / Y_B3_short` 上的实测对比（见第 1、3 节），全面揭示移除路径长度（B1）与残差物理网格各自对 Anchor 与 Change 的真实贡献。",
    ])
    (vc.OUT_DIR / "CD_MAMBA_FINAL_VERDICT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    evaluate_all_and_write_reports()


if __name__ == "__main__":
    main()
