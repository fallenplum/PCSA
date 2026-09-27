"""Summarize completed authorized F8/F9 exploratory cells without claims."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "results" / "pcsa_f8_f9_exploratory_hypothesis_r1"
REPORT = ROOT / "report" / "PCSA_F8_F9_EXPLORATORY_HYPOTHESIS_R1.md"
FOLDS = ("CALCE", "MICH")
F8 = ("S+D", "S+A", "M+D", "M+A")
F9 = ("z_t", "z_t_first", "z_t_previous", "z_t_first_previous")


def read_cell(phase: str, fold: str, variant: str) -> dict:
    path = OUTPUT_ROOT / phase / fold / variant / "seed2024"
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    return {
        "phase": phase,
        "fold": fold,
        "variant": variant,
        "val_k100_mape_percent": float(summary["val_k100_mape_percent"]),
        "best_epoch": int(summary["best_epoch"]),
        "model_parameters": int(manifest["model_parameters"]),
        "trainable_model_parameters": int(manifest["trainable_model_parameters"]),
        "delta_projection_input_width": int(manifest["delta_projection_input_width"]),
        "stage_pooling": manifest["stage_pooling"],
        "latent_delta_mode": manifest["latent_delta_mode"],
        "test_status": summary["test_status"],
        "protocol_deviation": manifest["protocol_deviation"],
        "claim_boundary": manifest["claim_boundary"],
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> int:
    rows = [read_cell("F8", fold, variant) for fold in FOLDS for variant in F8]
    rows += [read_cell("F9", fold, variant) for fold in FOLDS for variant in F9]
    if not all(row["protocol_deviation"] and row["test_status"] == "sealed_not_evaluated" for row in rows):
        raise RuntimeError("Exploratory metadata or sealed-test boundary is invalid")

    f8 = {variant: {fold: next(row for row in rows if row["phase"] == "F8" and row["variant"] == variant and row["fold"] == fold) for fold in FOLDS} for variant in F8}
    f8_effects = []
    for fold in FOLDS:
        sd = f8["S+D"][fold]["val_k100_mape_percent"]
        sa = f8["S+A"][fold]["val_k100_mape_percent"]
        md = f8["M+D"][fold]["val_k100_mape_percent"]
        ma = f8["M+A"][fold]["val_k100_mape_percent"]
        f8_effects.append({
            "fold": fold,
            "pyramid_main_effect_pp": ((md - sd) + (ma - sa)) / 2,
            "dual_main_effect_pp": ((sa - sd) + (ma - md)) / 2,
            "dual_coordinate_effect_at_pyramid_pp": sa - sd,
            "mean_pooling_effect_with_dual_pp": sd - md,
            "dual_coordinate_effect_at_mean_pp": ma - md,
            "mean_pooling_effect_with_absolute_pp": sa - ma,
            "interaction_pp": (sa - sd) - (ma - md),
        })
    f8_effects.append({key: mean([row[key] for row in f8_effects]) if key != "fold" else "mean" for key in f8_effects[0]})

    f9_rows = [row for row in rows if row["phase"] == "F9"]
    f9_mean = {variant: mean([row["val_k100_mape_percent"] for row in f9_rows if row["variant"] == variant]) for variant in F9}
    duplicate_config_gap = {
        fold: {
            "f8_s_plus_d": f8["S+D"][fold]["val_k100_mape_percent"],
            "f9_full_delta": next(row["val_k100_mape_percent"] for row in f9_rows if row["variant"] == "z_t_first_previous" and row["fold"] == fold),
        }
        for fold in FOLDS
    }
    for value in duplicate_config_gap.values():
        value["absolute_gap_pp"] = abs(value["f8_s_plus_d"] - value["f9_full_delta"])
    payload = {
        "protocol": "PCSA_F8_F9_EXPLORATORY_HYPOTHESIS_R1",
        "protocol_deviation": True,
        "claim_boundary": "HYPOTHESIS_ONLY; not a prompt-compliant mechanism claim",
        "upstream_gate_status": "F4 negative/inconclusive; F5/F6 not run",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cell_count": len(rows),
        "folds": list(FOLDS),
        "seed": 2024,
        "selection_metric": "context_100_mape_percent",
        "test_status": "sealed_not_evaluated",
        "cells": rows,
        "f8_effects": f8_effects,
        "f9_mean_val_k100_mape_percent": f9_mean,
        "duplicate_config_gap": duplicate_config_gap,
    }
    out_json = OUTPUT_ROOT / "EXPLORATORY_SUMMARY.json"
    out_csv = OUTPUT_ROOT / "EXPLORATORY_CELLS.csv"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# PCSA F8/F9 探索分支（HYPOTHESIS_ONLY）",
        "",
        "> 本报告记录经用户授权的协议偏离探索。上游 F4 gate 为 negative/inconclusive，因此以下结果不构成机制结论，也不修改正式 forensic 判定。",
        "",
        f"- 单元：{len(rows)}（F8 8 个，F9 8 个）；fold：CALCE、MICH；seed：2024。",
        "- 选择指标：validation K=100 MAPE；测试集：sealed_not_evaluated。",
        "- F8 基准为 T-Mod_NoSum 对应的 state/pattern/summary/decoder 设置，仅切换 StagePyramid 聚合和 DualCoordinate absolute-only。",
        "- F9 固定 StagePyramid + DualCoordinate，逐项审计 `[z_t]`、`[z_t,z_t-z_1]`、`[z_t,z_t-z_(t-1)]`、三者全量。",
        "",
        "## F8 validation K=100 MAPE（%）",
        "",
        "| Fold | S+D | S+A | M+D | M+A |",
        "|---|---:|---:|---:|---:|",
    ]
    for fold in FOLDS:
        lines.append("| " + fold + " | " + " | ".join(f"{f8[v][fold]['val_k100_mape_percent']:.6f}" for v in F8) + " |")
    lines += [
        "",
        "F8 effects are MAPE reductions in percentage points (positive means the named option has lower MAPE). Interaction = Dual benefit at Pyramid minus Dual benefit at Mean:",
        "",
        "| Fold | Pyramid main | Dual main | Dual @ Pyramid | Mean pooling @ Dual | Dual @ Mean | Mean pooling @ Absolute | Interaction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in f8_effects:
        lines.append("| " + row["fold"] + " | " + " | ".join(f"{row[key]:.6f}" for key in ("pyramid_main_effect_pp", "dual_main_effect_pp", "dual_coordinate_effect_at_pyramid_pp", "mean_pooling_effect_with_dual_pp", "dual_coordinate_effect_at_mean_pp", "mean_pooling_effect_with_absolute_pp", "interaction_pp")) + " |")
    lines += [
        "",
        "## F9 validation K=100 MAPE（%）",
        "",
        "| Variant | CALCE | MICH | Mean | projection input width | model params | trainable params |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in F9:
        subset = [row for row in f9_rows if row["variant"] == variant]
        lines.append(f"| {variant} | {subset[0]['val_k100_mape_percent']:.6f} | {subset[1]['val_k100_mape_percent']:.6f} | {f9_mean[variant]:.6f} | {subset[0]['delta_projection_input_width']} | {subset[0]['model_parameters']} | {subset[0]['trainable_model_parameters']} |")
    lines += [
        "",
        "## 边界、优势与风险",
        "",
        "- 优势：Stage pooling 与 latent delta 现在是显式可审计开关；F8 不再使用会同时绕过 conditioner 的 `no_stage`；F9 报告输入宽度和参数差异。",
        "- 风险：只有一个 seed、两个 development folds，且上游 state 机制 gate 未通过；验证集差异可能来自初始化或训练噪声。不能外推到全 Li LODO、多 seed 或测试集。",
        f"- 复现风险：F8 `S+D` 与 F9 三路 delta 的配置除输出目录外相同，CALCE 验证 K100 相差 {duplicate_config_gap['CALCE']['absolute_gap_pp']:.6f} pp，MICH 相差 {duplicate_config_gap['MICH']['absolute_gap_pp']:.6f} pp；具体来源尚未定位。单 seed 变体排序不稳定。",
        "- 正式结论保持：F8/F9 未满足 prompt-gated 机制证据条件；本报告只提供假设线索。",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(rows), "report": str(REPORT), "summary": str(out_json)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

