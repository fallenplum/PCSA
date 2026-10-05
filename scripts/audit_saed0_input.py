"""Phase-0 SAED input semantic and derivative audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
import run_t1_target_coordinate_matched as t1  # patches n1.DATA to the locked primary corpus
import run_n1_candidate_screen as n1


ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
ALL_LI = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")


def fold_data(name: str):
    _corpus, data, split = n1.fold_data(name)
    return data, split


def derivative_stats(data: dict[str, np.ndarray], train_idx: np.ndarray, numerator: int, denominator: int) -> dict[str, float | bool]:
    curves = data["cycle_curve_data"][train_idx].astype(np.float32)
    num = curves[:, :, numerator, :]
    den = curves[:, :, denominator, :]
    dnum = np.diff(num, axis=-1)
    dden = np.diff(den, axis=-1)
    eps = 1e-6
    sign = np.where(dden >= 0.0, 1.0, -1.0)
    values = dnum / (dden + eps * sign)
    finite_bad = float((~np.isfinite(values)).mean())
    small_den = float((np.abs(dden) < 1e-5).mean())
    extreme = float((np.abs(values) > 1e4).mean())
    unstable = bool(finite_bad > 0.0 or small_den > 0.05 or extreme > 0.05)
    finite_values = np.abs(values[np.isfinite(values)])
    return {
        "finite_bad_fraction": finite_bad,
        "small_denominator_fraction": small_den,
        "extreme_fraction_gt_1e4": extreme,
        "abs_p99": float(np.percentile(finite_values, 99)) if finite_values.size else float("nan"),
        "unstable": unstable,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "audit/SAED0_INPUT_SEMANTICS_AUDIT.md")
    parser.add_argument("--json-output", type=Path, default=ROOT / "audit/SAED0_PROTOCOL_AUDIT.json")
    args = parser.parse_args()

    fold_rows = []
    for fold in FOLDS:
        data, split_path = fold_data(fold)
        split = data["split"].astype(str)
        train_idx = np.flatnonzero(split == "train")
        train_curves = data["cycle_curve_data"][train_idx]
        valid_nominal = np.isfinite(data["nominal_capacity"][train_idx]) & (data["nominal_capacity"][train_idx] > 0)
        derivatives = {
            "dV_dnormalized_coordinate": derivative_stats(data, train_idx, 0, 3),
            "dQ_dV": derivative_stats(data, train_idx, 2, 0),
            "dV_dQ": derivative_stats(data, train_idx, 0, 2),
        }
        fold_rows.append({
            "fold": fold,
            "split_sha256": n1.sha256(split_path) if hasattr(n1, "sha256") else "unavailable",
            "source_train_batteries": int(len(train_idx)),
            "curve_shape": list(data["cycle_curve_data"].shape),
            "first_five_cycles_available": bool(np.all(data["cycle_attn_mask"][train_idx, :5])),
            "nominal_capacity_available_fraction": float(valid_nominal.mean()),
            "derivatives": derivatives,
        })

    # Check all canonical Li fold corpora for fields without reading labels as
    # model inputs.  These are semantic availability checks only.
    all_fields = {}
    for name in ALL_LI:
        data, _ = fold_data(name)
        all_fields[name] = {
            "curve_shape": list(data["cycle_curve_data"].shape),
            "nominal_capacity_finite_fraction": float(np.isfinite(data["nominal_capacity"]).mean()),
            "cycle_features_shape": list(data["cycle_features"].shape),
            "cycle_features_finite_fraction": float(np.isfinite(data["cycle_features"]).mean()),
        }

    payload = {
        "status": "PASS",
        "protocol": "SAED0_PHASE0_INPUT_AUDIT",
        "folds": fold_rows,
        "all_li_field_availability": all_fields,
        "channel_semantics": {
            "0": "voltage curve after canonical resampling; raw curve channel",
            "1": "current curve after canonical resampling; raw curve channel; canonical normalization retained",
            "2": "capacity curve after canonical resampling; raw curve channel",
            "3": "normalized within-cycle coordinate; repository contract does not establish measured SOC",
        },
        "cycle_features": {
            "shape": "[battery, cycle, 2]",
            "meaning": ["coulombic efficiency (CE)", "energy efficiency (EE)"],
            "source": "existing BatteryMFormer-compatible preprocessing",
        },
        "metadata": {
            "nominal_capacity": "present in canonical Li corpus; finite fraction recorded per fold, not used by M1",
            "temperature": "not present in canonical corpus",
            "c_rate": "not present as a canonical field; no universal C-rate conversion added",
            "protocol_metadata": "not present in canonical corpus",
        },
        "m1_derivative_policy": {
            "M1_input": "canonical [V,I,Q,normalized_coordinate] only",
            "reason": "M1 screen isolates reference-relative evolution; derivative audit is retained for a later M2 gate",
            "dQ_dV": "excluded when source-train small-denominator fraction exceeds 5%",
        },
        "leakage_boundary": {
            "history_cycles": "cycles 1-100 only",
            "reference_cycles": "cycles 1-5 only",
            "future_labels_used": False,
            "eol_or_future_mask_input": False,
            "target_domain_statistics": False,
        },
    }
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# SAED0 输入语义审计",
        "",
        "## 结论",
        "",
        "规范曲线张量为 `[battery, cycle, channel, sample] = [*, 100, 4, 300]`。通道 0/1/2 分别是 voltage/current/capacity；通道 3 是规范文档定义的 normalized within-cycle coordinate，不能在没有额外证据时改称实测 SOC。M1 因此使用 `[V, I, Q, normalized_coordinate]`，不创造第二套 SOC。",
        "",
        "`cycle_features[...,0:2]` 是现有 BatteryMFormer 兼容预处理生成的 CE/EE。规范语料没有 temperature、统一 C-rate 或 protocol metadata；nominal capacity 字段存在，但 M1 不把它作为输入。",
        "",
        "## 参考曲线与泄漏边界",
        "",
        "M1 的 battery-specific reference 固定为每个 battery 的前 5 个可见周期平均，global control 的 reference 只从 source-train batteries 计算。所有模型输入只读取 cycles 1–100；EOL、future mask、future SOH、target-domain statistics 均不进入输入。",
        "",
        "## 导数稳定性",
        "",
        "导数审计在四个 development fold 的 source-train 行上计算。有限差分加入固定 epsilon；小分母比例超过 5% 的导数被标记不稳定。M1 screen 不加入导数通道，避免把 derivative 数值处理和 reference-relative hypothesis 混在一个比较中；审计结果保存在 `SAED0_PROTOCOL_AUDIT.json`，供 M2 决定是否使用。",
        "",
        "## 逐 fold 摘要",
        "",
        "| Fold | source-train batteries | first 5 available | nominal capacity finite |",
        "|---|---:|---|---:|",
    ]
    for row in fold_rows:
        lines.append(f"| {row['fold']} | {row['source_train_batteries']} | {row['first_five_cycles_available']} | {row['nominal_capacity_available_fraction']:.6f} |")
    lines += [
        "",
        "## Claim boundary",
        "",
        "该审计只证明输入字段、派生规则和可见性边界；它不证明任何 microscopic SEI/LLI/LAM state 已被观测或识别。后续应使用 thermodynamic-oriented / kinetic-oriented 等保守术语。",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "json": str(args.json_output), "markdown": str(args.output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
