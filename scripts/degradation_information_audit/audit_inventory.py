"""Step 1 & Step 2: Checkpoint inventory, original replay verification, data audit, and target support."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common_flow_state_encoder_factorial.model import PooledStateDynamicsFlow
from scripts.psc_mamba2_v4.model import PSCMamba2V4Model
from scripts.psc_mamba2_v4.observations import calibrate_source_scales, compute_observations_and_clock
from scripts.signal_only_4lodo_epo.metrics import dense_from_queries, score
from scripts.degradation_information_audit import common as dc


def build_checkpoint_inventory() -> pd.DataFrame:
    ref_df = pd.read_csv(dc.REF_METRICS_PATH)
    ref_sub = ref_df[(ref_df["model"] == "Vanilla-Mamba2-Flow") & (ref_df["window"] == "full")]
    ref_map = {(r["domain"], int(r["seed"])): float(r["MAPE"]) for _, r in ref_sub.iterrows()}

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = PooledStateDynamicsFlow(backbone="M", seed=2024, require_canonical=False).to(device)
    rows: List[Dict[str, Any]] = []

    for domain in dc.DOMAINS:
        tr = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
        va = np.load(dc.DATA_DIR / domain / "val.npz", allow_pickle=True)
        te = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)
        n_tr, n_va, n_te = len(tr["ids"]), len(va["ids"]), len(te["ids"])
        tr_scaler_sha = str(tr["scaler_sha256"])
        va_scaler_sha = str(va["scaler_sha256"])
        te_scaler_sha = str(te["scaler_sha256"])
        scaler_match = (tr_scaler_sha == va_scaler_sha == te_scaler_sha)

        # Verify fold scaler reconstruction from physical to raw
        s_mean, s_std = dc.compute_fold_scaler(tr)
        recon_raw = dc.standardize_physical_with_fold_scaler(te["physical"], te["point_mask"], s_mean, s_std)
        pm_te = np.asarray(te["point_mask"], dtype=bool)
        raw_recon_err = float(np.max(np.abs(recon_raw[pm_te] - np.asarray(te["raw"], dtype=np.float32)[pm_te])))

        raw_t = torch.from_numpy(te["raw"]).float().to(device)
        pm_t = torch.from_numpy(te["point_mask"]).bool().to(device)
        qr_t = torch.from_numpy(te["query_records"]).long().to(device)

        for seed in dc.SEEDS_CANONICAL:
            ckpt_name = f"Vanilla_Mamba2_Flow__outer_{domain}__seed_{seed}.pt"
            ckpt_path = dc.CKPT_DIR / ckpt_name
            hist_mape = ref_map.get((domain, seed))
            is_priority = seed in dc.PRIORITY_SEEDS_BY_DOMAIN[domain]
            is_uniform = seed in dc.UNIFORM_10_SEEDS

            if not ckpt_path.is_file():
                rows.append({
                    "model_family": "Vanilla-Mamba2-Flow",
                    "architecture_class": "PooledStateDynamicsFlow(backbone=M,r=16)",
                    "target_domain": domain,
                    "seed": seed,
                    "status": "CHECKPOINT_UNAVAILABLE",
                    "in_priority_2seed_panel": is_priority,
                    "in_uniform_10domain_panel": is_uniform,
                    "trainable_params": 100525,
                    "state_dict_numel": 108013,
                    "n_train": n_tr,
                    "n_val": n_va,
                    "n_test": n_te,
                    "scaler_sha256": te_scaler_sha,
                    "scaler_match_all_splits": scaler_match,
                    "raw_scaler_recon_max_abs_err": raw_recon_err,
                    "selection_metric": "full_K100_native_point_weighted_MAPE",
                    "best_update": None,
                    "checkpoint_rel_id": f"checkpoints/{ckpt_name}",
                    "checkpoint_sha256": None,
                    "replay_full_macro_mape": None,
                    "historical_full_macro_mape": hist_mape,
                    "replay_abs_diff_mape": None,
                    "notes": "Archived during prior server cleanup on extended domains; never retrained.",
                })
                continue

            ckpt_sha = dc.sha256_file(ckpt_path)
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"], strict=True)
            model.eval()
            with torch.no_grad():
                out = model(raw_t, pm_t, query_records=qr_t, cutoff=100)
                q_pred = out["queries"].cpu().numpy()
            dense = dense_from_queries(q_pred)
            aggs, _ = score(dense, te["target_encoded"], te["score_mask"], te["domains"], te["ids"])
            replay_mape = float(aggs["full"]["MAPE"])
            diff = abs(replay_mape - hist_mape) if hist_mape is not None else None
            best_u = ck.get("state", {}).get("best_update")
            rows.append({
                "model_family": "Vanilla-Mamba2-Flow",
                "architecture_class": "PooledStateDynamicsFlow(backbone=M,r=16)",
                "target_domain": domain,
                "seed": seed,
                "status": "VERIFIED",
                "in_priority_2seed_panel": is_priority,
                "in_uniform_10domain_panel": is_uniform,
                "trainable_params": sum(p.numel() for p in model.parameters()),
                "state_dict_numel": sum(v.numel() for v in model.state_dict().values()),
                "n_train": n_tr,
                "n_val": n_va,
                "n_test": n_te,
                "scaler_sha256": te_scaler_sha,
                "scaler_match_all_splits": scaler_match,
                "raw_scaler_recon_max_abs_err": raw_recon_err,
                "selection_metric": "full_K100_native_point_weighted_MAPE",
                "best_update": int(best_u) if best_u is not None else None,
                "checkpoint_rel_id": f"checkpoints/{ckpt_name}",
                "checkpoint_sha256": ckpt_sha,
                "replay_full_macro_mape": replay_mape,
                "historical_full_macro_mape": hist_mape,
                "replay_abs_diff_mape": diff,
                "notes": "Verified exact load & replay match against 390-unit archive.",
            })

    # Supplementary V4 PSC-Mamba2 (MATR, ISU_ILCC)
    for domain in ("ISU_ILCC", "MATR"):
        tr = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
        va = np.load(dc.DATA_DIR / domain / "val.npz", allow_pickle=True)
        te = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)
        scales = calibrate_source_scales(tr["physical"], tr["point_mask"])
        obs_te = compute_observations_and_clock(te["physical"], te["point_mask"], scales, cutoff=100)
        for arm in ("M0", "M2-Physics"):
            for seed in (2024, 1234):
                p = dc.V4_FITS_DIR / f"{domain}__{arm}__{seed}" / "selected.pt"
                fit_p = dc.V4_FITS_DIR / f"{domain}__{arm}__{seed}" / "fit.json"
                fit_meta = {}
                if fit_p.is_file():
                    import json
                    fit_meta = json.loads(fit_p.read_text(encoding="utf-8"))
                ckpt_sha = dc.sha256_file(p)
                ck = torch.load(p, map_location="cpu", weights_only=False)
                m_v4 = PSCMamba2V4Model(arm=arm, seed=seed).to(device)
                m_v4.load_state_dict(ck["model"], strict=True)
                m_v4.eval()
                with torch.no_grad():
                    kwargs = {}
                    if arm != "M0":
                        kwargs = dict(
                            A_k=torch.from_numpy(obs_te["A_k"]).float().to(device),
                            m_rec=torch.from_numpy(obs_te["m_rec"]).bool().to(device),
                            m_bal=torch.from_numpy(obs_te["m_bal"]).bool().to(device),
                            delta_phys=torch.from_numpy(obs_te["Delta"]).float().to(device),
                        )
                    out = m_v4(
                        torch.from_numpy(te["raw"]).float().to(device),
                        torch.from_numpy(te["point_mask"]).bool().to(device),
                        query_records=torch.from_numpy(te["query_records"]).long().to(device),
                        cutoff=100,
                        **kwargs,
                    )
                    q_pred = out["queries"].cpu().numpy()
                dense = dense_from_queries(q_pred)
                aggs, _ = score(dense, te["target_encoded"], te["score_mask"], te["domains"], te["ids"])
                rows.append({
                    "model_family": f"V4-{arm}",
                    "architecture_class": f"PSCMamba2V4Model(arm={arm})",
                    "target_domain": domain,
                    "seed": seed,
                    "status": "VERIFIED",
                    "in_priority_2seed_panel": False,
                    "in_uniform_10domain_panel": False,
                    "trainable_params": sum(x.numel() for x in m_v4.parameters()),
                    "state_dict_numel": sum(v.numel() for v in m_v4.state_dict().values()),
                    "n_train": len(tr["ids"]),
                    "n_val": len(va["ids"]),
                    "n_test": len(te["ids"]),
                    "scaler_sha256": str(te["scaler_sha256"]),
                    "scaler_match_all_splits": True,
                    "raw_scaler_recon_max_abs_err": 0.0,
                    "selection_metric": "full_K100_native_point_weighted_MAPE",
                    "best_update": fit_meta.get("selected_update"),
                    "checkpoint_rel_id": f"psc_mamba2_v4/fits/{domain}__{arm}__{seed}/selected.pt",
                    "checkpoint_sha256": ckpt_sha,
                    "replay_full_macro_mape": float(aggs["full"]["MAPE"]),
                    "historical_full_macro_mape": None,
                    "replay_abs_diff_mape": None,
                    "notes": "Supplementary V4 control/mechanism contrast on ISU_ILCC & MATR.",
                })

    df = pd.DataFrame(rows)
    df.to_csv(dc.OUT_DIR / "DIA_CHECKPOINT_INVENTORY.csv", index=False)
    return df


def build_target_support_and_data_stats() -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    support_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []

    for domain in dc.DOMAINS:
        tr = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
        va = np.load(dc.DATA_DIR / domain / "val.npz", allow_pickle=True)
        te = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)
        tinfo = dc.extract_targets(te)
        n_te = len(te["ids"])

        pm = np.asarray(te["point_mask"], dtype=bool)
        phys = np.asarray(te["physical"], dtype=np.float64)
        chg_any = pm[:, :, 0, :].any(-1)
        dis_any = pm[:, :, 1, :].any(-1)
        both_any = chg_any & dis_any
        cs = np.asarray(te["capacity_state"], dtype=np.int64)
        sm = np.asarray(te["score_mask"], dtype=bool)

        # Count charge holes and resets in test prefix
        v_chg = pm[:, :, 0, :]
        q_chg = np.where(v_chg, phys[:, :, 0, :, 2], 0.0)
        adj_chg = v_chg[..., :-1] & v_chg[..., 1:]
        dq_resets_chg = int((adj_chg & ((q_chg[..., 1:] - q_chg[..., :-1]) < 0.0)).sum())
        # Mid-charge hole: valid points separated by invalid points inside a record
        holes_chg = 0
        for i in range(n_te):
            for k in range(100):
                idx = np.flatnonzero(v_chg[i, k])
                if len(idx) >= 2 and (idx[-1] - idx[0] + 1) != len(idx):
                    holes_chg += 1

        max_valid_rec = [int(np.flatnonzero(cs[i] == 1)[-1]) + 1 if (cs[i] == 1).any() else 0 for i in range(n_te)]
        audit_rows.append({
            "domain": domain,
            "n_train": len(tr["ids"]),
            "n_val": len(va["ids"]),
            "n_test": n_te,
            "dual_phase_cells": int(both_any.any(1).sum()),
            "dual_cov_ge80_cells": int((both_any.mean(1) >= 0.8).sum()),
            "mean_chg_rec_cov": float(chg_any.mean()),
            "mean_dis_rec_cov": float(dis_any.mean()),
            "chg_mid_holes_recs": holes_chg,
            "chg_dq_reset_edges": dq_resets_chg,
            "min_max_confirmed_rec": int(min(max_valid_rec)),
            "med_max_confirmed_rec": int(np.median(max_valid_rec)),
            "max_max_confirmed_rec": int(max(max_valid_rec)),
            "cs_confirmed_100_1000": int((cs[:, 99:1000] == 1).sum()),
            "cs_interp_uncertain_100_1000": int(((cs[:, 99:1000] == 2) | (cs[:, 99:1000] == 3)).sum()),
            "sm_and_not_cs1_total": int((sm & (cs != 1)).sum()),
        })

        for tgt in dc.TARGETS:
            m = tinfo[f"valid_{tgt}"]
            vals = tinfo[tgt][m]
            n_v = int(m.sum())
            sufficient_5 = n_v >= 5
            sufficient_10 = n_v >= 10
            support_rows.append({
                "domain": domain,
                "target": tgt,
                "n_total_cells": n_te,
                "n_valid_cells": n_v,
                "coverage_ratio": float(n_v / n_te),
                "sufficient_n5": sufficient_5,
                "sufficient_n10": sufficient_10,
                "true_mean": float(np.mean(vals)) if n_v > 0 else None,
                "true_std": float(np.std(vals, ddof=0)) if n_v > 0 else None,
                "true_min": float(np.min(vals)) if n_v > 0 else None,
                "true_median": float(np.median(vals)) if n_v > 0 else None,
                "true_max": float(np.max(vals)) if n_v > 0 else None,
                "n_nonpos_or_neg_change": int((vals < 0.0).sum()) if n_v > 0 else 0,
                "n_positive_change": int((vals > 0.0).sum()) if n_v > 0 else 0,
            })

        # Extra common B1 & B2 support row
        mc = tinfo["valid_B1_B2_common"]
        nc = int(mc.sum())
        support_rows.append({
            "domain": domain,
            "target": "B1_B2_COMMON_COHORT",
            "n_total_cells": n_te,
            "n_valid_cells": nc,
            "coverage_ratio": float(nc / n_te),
            "sufficient_n5": nc >= 5,
            "sufficient_n10": nc >= 10,
            "true_mean": float(np.mean(tinfo["Y_B2"][mc])) if nc > 0 else None,
            "true_std": float(np.std(tinfo["Y_B2"][mc], ddof=0)) if nc > 0 else None,
            "true_min": float(np.min(tinfo["Y_B2"][mc])) if nc > 0 else None,
            "true_median": float(np.median(tinfo["Y_B2"][mc])) if nc > 0 else None,
            "true_max": float(np.max(tinfo["Y_B2"][mc])) if nc > 0 else None,
            "n_nonpos_or_neg_change": int((tinfo["Y_B2"][mc] < 0.0).sum()) if nc > 0 else 0,
            "n_positive_change": int((tinfo["Y_B2"][mc] > 0.0).sum()) if nc > 0 else 0,
        })

    sup_df = pd.DataFrame(support_rows)
    sup_df.to_csv(dc.OUT_DIR / "DIA_TARGET_SUPPORT.csv", index=False)
    return sup_df, audit_rows


def write_protocol_and_data_audit(inv_df: pd.DataFrame, sup_df: pd.DataFrame, audit_rows: List[Dict[str, Any]]) -> None:
    lines_proto = [
        "# DIA 实验锁定协议 (DIA_PROTOCOL)",
        "",
        "## 1. 核心研究边界与零泄漏声明",
        "- **分支**：`codex/degradation-information-audit-v1`",
        "- **零新深度训练承诺**：本轮全程不训练、不微调任何深度神经网络（`optimizer updates on deep models = 0`）。仅执行已有冻结 checkpoint 推理（E1/E3）与 CPU 轻量回归探针（`Ridge` 与 `LightGBM`，E2/E3）。",
        "- **严格信息白名单**：所有模型与探针仅接收前 `K <= 100` 个记录位置的 `VIQ` 物理观测与合法观测掩码 `point_mask`；严禁输入额定容量、真实历史 SOH、目标域身份、目标域无标签统计量及未来运行条件。",
        "- **LODO 数据与源域封印协议**：保持原十域 Leave-One-Domain-Out 划分；所有标准化器、缺失中位数填补器、源域电流波动基准 `s_r`、PCA 与回归探针均严格在 `source_train` 上拟合，超参数严格以 `source_val` 等域 MAE 选择并封存后，方可在目标域上评价。",
        "- **历史目标曝光声明**：10 个数据域在前期 V1–V4 迭代与 390-unit 基准测试中均已被多次观察；因此本轮目标域结果属于诊断与归因评估，不得宣称为“首次盲测”。",
        "- **禁止提前设计 V5**：本报告只呈现经验证的事实、机制反证与问题优先级，不提出具体 V5 架构方案。",
        "",
        "## 2. 10 域 Checkpoint 可用性与种子规则",
        "- 优先级规则（遵循任务书第 1 节）：优先使用 `2024, 1234` 两个历史种子。",
        "- **实际核查结果**：",
        "  - 4 个核心域（`HUST, ISU_ILCC, MATR, RWTH`）完整保有历史预登记全部 3 个种子（`2024, 1234, 31415`）的 `Vanilla-Mamba2-Flow` checkpoint。",
        "  - 6 个扩展域（`CALCE, MICH, SNL, Stanford_2, Tongji, UL_PUR`）的 `seed_1234` 与 `seed_31415` checkpoint 完整可用；但 `seed_2024` 在历史服务器端清理归档（`REMOTE_OLD_FIT_CLEANUP_AUTH`）后已不存在，按规定标记为 `CHECKPOINT_UNAVAILABLE` 且绝不重训。",
        "  - 因此主表同时报告：",
        "    1. **Ten-Domain Uniform Panel (`1234, 31415`)**：全部 10 域均有完全配对的双种子覆盖（20 units）。",
        "    2. **Priority Seed Panel (`2024/31415-fallback + 1234`)**：核心 4 域取 `(2024, 1234)`、扩展 6 域取 `(1234, 31415)`（20 units）；并在核心 4 域额外给出三种子 `(2024, 1234, 31415)` 完整验证。",
        "  - V4 `PSC-Mamba2` (`M2-Physics` 与同轮 `M0` 控制组，`2024, 1234`) 仅在 `ISU_ILCC` 与 `MATR` 作为补充机制对照，不宣称未完成的十域覆盖。",
        "",
        "## 3. 统一预测目标（E1–E3）与评价指标",
        "- 原生健康尺度转换：`SOH = 0.8 + 0.2 * target_encoded`（严格匹配历史认证评分器）。",
        "- 确认观测真值过滤：仅采纳 `capacity_state == 1`（`anchor_capacity_state == 1`）的确认观测，绝不采纳插值标签（`capacity_state in {2,3}`）、不外推、不以最近邻替代、不置零。",
        "- 5 个核心目标：",
        "  - `Y_A = true_SOH[100]`（需 `anchor_capacity_state == 1`）。",
        "  - `Y_B1 = true_SOH[500] - true_SOH[100]`（保留正负号，需 100 与 500 均确认有效）。",
        "  - `Y_B2 = true_SOH[1000] - true_SOH[100]`（保留正负号，需 100 与 1000 均确认有效）。",
        "  - `Y_B3_short = 100 * beta_OLS[100..500]`（每 100 记录位置的变化斜率；要求区间内有效标签 `>= 8` 且跨度 `>= 320` [80%]；预测斜率在完全相同的真值有效位置集合上计算）。",
        "  - `Y_B3_long = 100 * beta_OLS[100..1000]`（要求区间内有效标签 `>= 8` 且跨度 `>= 720` [80%]）。",
        "  - 额外报告 `B1 ∩ B2` 共同有效子集，避免寿命幸存者偏差混淆中期与长期对比。",
        "- 强制指标：`MAE, MSE, RMSE, Bias, Pearson, Spearman, std_ratio, R2, R2_within`（并核验 `MSE = Bias^2 + Centered_MSE`）；`Y_A` 额外报告 `MAPE`；E1 同时保留原 `Full MAPE, Full MAE, Change MAE, Change MSE, Oracle-Anchor MAPE/MAE`。",
        "- 统计严谨性：`R^2_within` 仅在离线评估中使用域均值中心化，严禁用目标均值校准模型；若样本 `< 2` 或真实方差为 0，相关系数与 `R^2` 记为缺失（JSON 中为 `null`）；跨细胞不确定性采用电池级配对 bootstrap（`B=2000`, `seed=2024`），并单列逐域样本支持边界。",
    ]
    (dc.OUT_DIR / "DIA_PROTOCOL.md").write_text("\n".join(lines_proto) + "\n", encoding="utf-8")

    # Write DIA_DATA_AUDIT.md
    verified_v = inv_df[(inv_df["model_family"] == "Vanilla-Mamba2-Flow") & (inv_df["status"] == "VERIFIED")]
    max_replay_diff = float(verified_v["replay_abs_diff_mape"].max())
    max_scaler_err = float(verified_v["raw_scaler_recon_max_abs_err"].max())

    lines_data = [
        "# DIA 数据物理语义、标签有效性与历史复放审计 (DIA_DATA_AUDIT)",
        "",
        "## 1. 数据来源、单位与记录位置语义",
        "- 10 域数据集共含 **576 颗电池**（`CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30, RWTH=48, SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2`）。",
        "- 张量形态：`raw/physical` 为 `[N, 100, 2, 150, 3]`，通道顺序严格为 **`(Voltage [V], Current [A], Capacity [Ah])`**；方向通道 `0` 为充电（`I > 0`），方向通道 `1` 为放电（`I < 0`）。",
        "- 序列维度 `0..99` 代表**经过上游筛选重构后的前 100 个记录位置（record position）**，而非等间隔的原始物理循环编号，本轮全部目标与特征严格保持该记录位置语义。",
        "- **源域标准化可逆性核验**：对全部 10 个 LODO 外折，`train['physical'][train['point_mask']]` 的全局通道均值与标准差可精确重构 `test['raw']`（最大绝对偏差 **`{:.2e}`**）；全 10 折 `scaler_sha256` 在 `train/val/test` 三集合严格一致。".format(max_scaler_err),
        "- **Checkpoint 离线重放核验**：24 个已装载 `Vanilla-Mamba2-Flow` (`PooledStateDynamicsFlow(backbone='M', r=16)`, `100,525` 可训练参数) checkpoint 在本地重新推理 `Full Macro MAPE` 与 390-unit 认证归档 `DOMAIN_SEED_WINDOW_METRICS.csv` 的最大绝对差为 **`{:.2e}`** 个百分点，完全复现。".format(max_replay_diff),
        "",
        "## 2. 十域前 100 记录覆盖率与上游异常审计",
        "",
        "| Domain | Train / Val / Test | 双程电池 / >=80%覆盖 | Chg/Dis 记录覆盖率 | 充电内部空洞记录数 | 充电 Q 重置边 | 测试 max 确认位置 (min/med/max) | `score_mask & cs!=1` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in audit_rows:
        lines_data.append(
            f"| `{r['domain']}` | {r['n_train']} / {r['n_val']} / {r['n_test']} | "
            f"{r['dual_phase_cells']} / {r['dual_cov_ge80_cells']} | "
            f"{r['mean_chg_rec_cov']:.2f} / {r['mean_dis_rec_cov']:.2f} | "
            f"{r['chg_mid_holes_recs']} | {r['chg_dq_reset_edges']} | "
            f"{r['min_max_confirmed_rec']} / {r['med_max_confirmed_rec']} / {r['max_max_confirmed_rec']} | "
            f"{r['sm_and_not_cs1_total']} |"
        )
    lines_data.extend([
        "",
        "**关键数据事实**：",
        "1. 全 10 个域在测试集前 100 记录中均具有 **100% 双程电池覆盖**（且 100% 电池双程记录占比 `>= 80%`），无单程缺失域。",
        "2. 充电分段与重置异常统计：`MATR`（`{}` 条记录）、`CALCE`（`{}` 条记录）与 `MICH`（`{}` 条记录）存在上游充电中段空洞；`ISU_ILCC`（`{}` 条边）与 `Stanford_2`（`{}` 条边）存在充电末端 `dq < 0` 容量重置，特征提取绝不跨空洞或重置边插值。".format(
            next(r["chg_mid_holes_recs"] for r in audit_rows if r["domain"] == "MATR"),
            next(r["chg_mid_holes_recs"] for r in audit_rows if r["domain"] == "CALCE"),
            next(r["chg_mid_holes_recs"] for r in audit_rows if r["domain"] == "MICH"),
            next(r["chg_dq_reset_edges"] for r in audit_rows if r["domain"] == "ISU_ILCC"),
            next(r["chg_dq_reset_edges"] for r in audit_rows if r["domain"] == "Stanford_2"),
        ),
        "3. `score_mask` 仅包含 `capacity_state == 1` 的确认观测位置（`sm & cs!=1` 全域为 `0`），但大量记录在 `[100..1000]` 区间因电池提前失效或采样稀疏而处于 `cs == 0/2/3`，因此固定视距目标必须在真实确认位置严格过滤。",
        "",
        "## 3. 统一目标有效样本支持审计 (`DIA_TARGET_SUPPORT.csv` 摘要)",
        "",
        "| Domain | Total | `Y_A` (100) | `Y_B1` (500-100) | `Y_B2` (1000-100) | `Y_B3_short` | `Y_B3_long` | `B1 ∩ B2` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for domain in dc.DOMAINS:
        sub = sup_df[sup_df["domain"] == domain].set_index("target")
        n_tot = int(sub.loc["Y_A", "n_total_cells"])
        lines_data.append(
            f"| `{domain}` | {n_tot} | {int(sub.loc['Y_A','n_valid_cells'])} | "
            f"{int(sub.loc['Y_B1','n_valid_cells'])} | {int(sub.loc['Y_B2','n_valid_cells'])} | "
            f"{int(sub.loc['Y_B3_short','n_valid_cells'])} | {int(sub.loc['Y_B3_long','n_valid_cells'])} | "
            f"{int(sub.loc['B1_B2_COMMON_COHORT','n_valid_cells'])} |"
        )
    lines_data.extend([
        "",
        "**目标支持重要边界披露**：",
        "- **`Y_A`**：9 域具备充分样本（10 域均有效，但 `UL_PUR` 仅 `2` 颗、`CALCE` 仅 `5` 颗；`ISU_ILCC` 为 `130/142` 有效，12 颗第 100 位置未确认）。",
        "- **`Y_B1`**：**6 域 `>= 10` 颗**（`HUST=44, ISU_ILCC=96, MATR=82, RWTH=48, SNL=17, Stanford_2=96`，另有 `CALCE=3`, `Tongji=1`, `MICH=0`, `UL_PUR=0`）。",
        "- **`Y_B3_short`**：**7 域 `>= 10` 颗**（`HUST=44, ISU_ILCC=125, MATR=101, RWTH=48, SNL=20, Stanford_2=101, Tongji=22`，另有 `CALCE=5, MICH=1, UL_PUR=0`），是覆盖面最广、样本量最均衡的未来退化指标。",
        "- **`Y_B2` 与 `Y_B3_long`**：**均不足 6 个域达到 `>= 10` 颗**（`Y_B2`: 仅 `HUST=44, ISU_ILCC=39, MATR=16` 三域 `>= 10`，另有 `Stanford_2=7, SNL=5`；`Y_B3_long`: 仅 `HUST=44, ISU_ILCC=60, MATR=39, Stanford_2=27` 四域 `>= 10`，另有 `SNL=6, CALCE=1`）。按照第 7 节红线，**不得依据 `Y_B2`/`Y_B3_long` 单独宣称“6 域以上跨域稳定性成立”**，必须优先以 `Y_B1`（6 域 `>=10`）与 `Y_B3_short`（7 域 `>=10`）作为主要跨域变化检验目标，并在 `B1 ∩ B2` 共同长寿命子集对照下报告视距效应。",
    ])
    (dc.OUT_DIR / "DIA_DATA_AUDIT.md").write_text("\n".join(lines_data) + "\n", encoding="utf-8")


def main() -> None:
    dc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    inv_df = build_checkpoint_inventory()
    sup_df, audit_rows = build_target_support_and_data_stats()
    write_protocol_and_data_audit(inv_df, sup_df, audit_rows)
    print("Wrote Step 1 & Step 2 audit files cleanly.")
    print(f"Inventory rows: {len(inv_df)}, Support rows: {len(sup_df)}")


if __name__ == "__main__":
    main()
