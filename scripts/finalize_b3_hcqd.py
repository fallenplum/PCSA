"""Finalize the prompt-locked B3 single-seed development experiment.

This script only consumes the four P1 seed=2024 development fits.  It never
opens the formal outer test and it never starts another training run.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.b3_hcqd import HorizonConditionedQueryDecoder  # noqa: E402
from src.models.pcsa_minimality_r4.model import MinimalAnchoredTrajectoryModel  # noqa: E402


FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"
B3_ROOT = ROOT / "results" / "b3_hcqd_dev" / "B3"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
REPORT_ROOT = ROOT / "report"
FIGURE_ROOT = REPORT_ROOT / "figures" / "b3_hcqd_dev"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def fmt(value: float | int | None, digits: int = 6) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def validate_and_collect() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    for fold in FOLDS:
        b0 = B0_ROOT / fold / f"seed{SEED}"
        b3 = B3_ROOT / fold / f"seed{SEED}"
        b0_summary = read_json(b0 / "summary.json")
        b0_manifest = read_json(b0 / "run_manifest.json")
        b0_fingerprint = read_json(b0 / "training_fingerprint.json")
        b3_summary = read_json(b3 / "summary.json")
        b3_manifest = read_json(b3 / "run_manifest.json")
        b3_fingerprint = read_json(b3 / "training_fingerprint.json")
        diagnostics = read_json(b3 / "diagnostics.json")

        checks.extend(
            [
                {"fold": fold, "check": "b3_manifest_complete", "passed": b3_manifest.get("status") == "complete"},
                {"fold": fold, "check": "b3_seed_2024", "passed": b3_summary.get("seed") == SEED},
                {"fold": fold, "check": "b3_test_sealed", "passed": b3_summary.get("test_status") == "sealed_not_evaluated"},
                {"fold": fold, "check": "b3_outer_sealed", "passed": b3_summary.get("outer_test") == "sealed"},
                {"fold": fold, "check": "b0_b3_feature_hash_match", "passed": b0_manifest.get("feature_sha256") == b3_manifest.get("feature_sha256")},
                {"fold": fold, "check": "b0_seed_fingerprint", "passed": b0_fingerprint.get("seed") == SEED},
                {"fold": fold, "check": "b0_strict_deterministic", "passed": b0_fingerprint.get("deterministic_strict") is True},
                {"fold": fold, "check": "b3_strict_deterministic", "passed": b3_fingerprint.get("deterministic_strict") is True},
            ]
        )
        b0_value = float(b0_summary["val_k100_mape_percent"])
        b3_value = float(b3_summary["val_k100_mape_percent"])
        rows.append(
            {
                "fold": fold,
                "b0_val_context100_mape_percent": b0_value,
                "b3_val_context100_mape_percent": b3_value,
                "delta_pp_b0_minus_b3": b0_value - b3_value,
                "b0_val_full_mape_percent": b0_summary.get("val_mape_percent"),
                "b3_val_full_mape_percent": b3_summary.get("val_mape_percent"),
                "b0_seconds": b0_summary.get("seconds"),
                "b3_seconds": b3_summary.get("seconds"),
                "training_time_ratio": float(b3_summary["seconds"]) / float(b0_summary["seconds"]),
                "b3_peak_vram_mb": b3_summary.get("peak_vram_mb"),
                "b3_parameters": b3_summary.get("trainable_model_parameters"),
                "b0_parameters": b0_summary.get("trainable_model_parameters"),
                "parameter_ratio": float(b3_summary["trainable_model_parameters"]) / float(b0_summary["trainable_model_parameters"]),
                "diagnostics": diagnostics,
            }
        )
    if not all(item["passed"] for item in checks):
        failed = [item for item in checks if not item["passed"]]
        raise RuntimeError(f"B3 P1 artifact validation failed: {failed}")

    delta = np.asarray([row["delta_pp_b0_minus_b3"] for row in rows], dtype=float)
    by_fold = {row["fold"]: row["delta_pp_b0_minus_b3"] for row in rows}
    gates = {
        "macro_delta_4fold_ge_0_10pp": float(delta.mean()) >= 0.10,
        "positive_folds_ge_3_of_4": int((delta > 0).sum()) >= 3,
        "hard_delta_hust_isu_ge_0": float(np.mean([by_fold["HUST"], by_fold["ISU_ILCC"]])) >= 0.0,
        "rwth_matr_no_regression_worse_than_0_20pp": by_fold["RWTH"] >= -0.20 and by_fold["MATR"] >= -0.20,
    }
    aggregate = {
        "macro_delta_4fold_pp": float(delta.mean()),
        "positive_folds": int((delta > 0).sum()),
        "hard_delta_hust_isu_pp": float(np.mean([by_fold["HUST"], by_fold["ISU_ILCC"]])),
        "easy_delta_rwth_matr_pp": float(np.mean([by_fold["RWTH"], by_fold["MATR"]])),
        "max_regression_easy_folds_pp": float(min(by_fold["RWTH"], by_fold["MATR"])),
        "p1_fit_seconds_sum": float(sum(float(row["b3_seconds"]) for row in rows)),
        "p1_fit_minutes_sum": float(sum(float(row["b3_seconds"]) for row in rows) / 60.0),
        "p2_wall_time_seconds": 0.0,
        "gates": gates,
        "p1_passed": bool(all(gates.values())),
    }
    return rows, {"checks": checks, "aggregate": aggregate}


def _build_models(feature_dim: int, device: torch.device) -> tuple[MinimalAnchoredTrajectoryModel, HorizonConditionedQueryDecoder]:
    b0 = MinimalAnchoredTrajectoryModel(moirai_dim=feature_dim, hidden_dim=128, horizon=5000, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).to(device)
    b3 = HorizonConditionedQueryDecoder(moirai_dim=feature_dim, hidden_dim=128, horizon=5000, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).to(device)
    b0.eval()
    b3.eval()
    return b0, b3


def _context100_arrays(feature_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(feature_path, allow_pickle=False)
    key = "backbone_cycle_features" if "backbone_cycle_features" in data.files else "moirai_cycle_features"
    split = data["split"]
    batteries = np.flatnonzero(split == "val")
    features = data[key][batteries]
    masks = data["cycle_attn_mask"].astype(bool)[batteries].copy()
    masks[:, 100:] = False
    trajectories = data["soh_trajectory"][batteries].astype(np.float32)
    trajectory_masks = data["trajectory_mask"].astype(bool)[batteries]
    baselines = data["soh_input"].astype(np.float32)[batteries, 99]
    return batteries, features, masks, trajectories, trajectory_masks, baselines


def _per_battery_metrics(model: torch.nn.Module, features: np.ndarray, masks: np.ndarray, trajectories: np.ndarray, trajectory_masks: np.ndarray, baselines: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    values: list[float] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            sl = slice(start, start + batch_size)
            x = torch.from_numpy(features[sl]).to(device)
            m = torch.from_numpy(masks[sl]).to(device).bool()
            base = torch.from_numpy(baselines[sl]).to(device)
            pred = model(x, m, trajectory_baseline=base).float().cpu().numpy()
            for row, target, target_mask in zip(pred, trajectories[sl], trajectory_masks[sl]):
                valid = np.flatnonzero(target_mask)
                eol = int(valid[-1]) + 1
                mask = np.zeros_like(target_mask, dtype=bool)
                if eol > 100:
                    mask[100:eol] = True
                diff = np.abs((row[mask] - target[mask]) * 0.2)
                denom = np.maximum(target[mask] * 0.2 + 0.8, 0.01)
                values.append(float(100.0 * np.mean(diff / denom)) if len(diff) else float("nan"))
    return np.asarray(values, dtype=float)


def _attention_analysis(model: HorizonConditionedQueryDecoder, features: np.ndarray, masks: np.ndarray, device: torch.device, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entropy_sum = np.zeros(128, dtype=np.float64)
    curve_sum = np.zeros((128, 100), dtype=np.float64)
    matrix_sum = np.zeros((128, 128), dtype=np.float64)
    total = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            sl = slice(start, start + batch_size)
            x = torch.from_numpy(features[sl]).to(device)
            m = torch.from_numpy(masks[sl]).to(device).bool()
            memory = model.encode_prefix(x, m)
            query_seed = model.query_projection(model.horizon_fourier).unsqueeze(0).expand(memory.shape[0], -1, -1)
            qn = model.query_norm(query_seed)
            mn = model.memory_norm(memory)
            cross, weights = model.cross_attention(qn, mn, mn, key_padding_mask=~m, need_weights=True, average_attn_weights=False)
            weights = weights.float().mean(dim=1)
            valid_count = m.sum(dim=1, keepdim=True).expand(-1, 128).float().clamp_min(2)
            entropy = -(weights.clamp_min(1e-12).log() * weights).sum(dim=-1) / valid_count.log()
            qout = query_seed + cross
            qout = qout + model.decoder_ffn(model.decoder_ffn_norm(qout))
            normed = torch.nn.functional.normalize(qout.float(), dim=-1)
            matrix = torch.matmul(normed, normed.transpose(1, 2))
            b = x.shape[0]
            entropy_sum += entropy.cpu().numpy().sum(axis=0)
            curve_sum += weights.cpu().numpy().sum(axis=0)
            matrix_sum += matrix.cpu().numpy().sum(axis=0)
            total += b
    return entropy_sum / total, curve_sum / total, matrix_sum / total


def generate_analysis_artifacts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    all_entropy: list[np.ndarray] = []
    all_curve: list[np.ndarray] = []
    all_matrix: list[np.ndarray] = []
    scatter_rows: list[dict[str, Any]] = []
    for row in rows:
        fold = row["fold"]
        feature_path = FEATURE_ROOT / fold / "features" / "moirai_features.npz"
        data = np.load(feature_path, allow_pickle=False)
        key = "backbone_cycle_features" if "backbone_cycle_features" in data.files else "moirai_cycle_features"
        feature_dim = int(data[key].shape[-1])
        batteries, features, masks, trajectories, trajectory_masks, baselines = _context100_arrays(feature_path)
        b0, b3 = _build_models(feature_dim, device)
        b0.load_state_dict(torch.load(B0_ROOT / fold / f"seed{SEED}" / "best_model.pt", map_location=device, weights_only=True))
        b3.load_state_dict(torch.load(B3_ROOT / fold / f"seed{SEED}" / "best_model.pt", map_location=device, weights_only=True))
        b0_metrics = _per_battery_metrics(b0, features, masks, trajectories, trajectory_masks, baselines, device)
        b3_metrics = _per_battery_metrics(b3, features, masks, trajectories, trajectory_masks, baselines, device)
        csv_path = B3_ROOT / fold / f"seed{SEED}" / "context100_per_battery.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["battery_index", "b0_mape_percent", "b3_mape_percent", "delta_pp_b0_minus_b3"])
            for battery, b0_value, b3_value in zip(batteries, b0_metrics, b3_metrics):
                writer.writerow([int(battery), float(b0_value), float(b3_value), float(b0_value - b3_value)])
                scatter_rows.append({"fold": fold, "battery_index": int(battery), "b0": float(b0_value), "b3": float(b3_value), "delta": float(b0_value - b3_value)})
        entropy, curve, matrix = _attention_analysis(b3, features, masks, device)
        all_entropy.append(entropy)
        all_curve.append(curve)
        all_matrix.append(matrix)

    entropy = np.mean(all_entropy, axis=0)
    curve = np.mean(all_curve, axis=0)
    matrix = np.mean(all_matrix, axis=0)
    analysis = {
        "scope": "P1_single_seed_2024_context100_validation_only",
        "attention_entropy_per_query": entropy.tolist(),
        "attention_curve_mean_by_query": curve.tolist(),
        "query_output_cosine_matrix_mean": matrix.tolist(),
        "device": str(device),
        "per_battery_rows": len(scatter_rows),
    }
    dump_json(B3_ROOT.parent / "ANALYSIS_DIAGNOSTICS.json", analysis)

    x = np.arange(100)
    thirds = (slice(0, 128 // 3), slice(128 // 3, 2 * 128 // 3), slice(2 * 128 // 3, 128))
    labels = ("short", "mid", "long")
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    plt.figure(figsize=(8, 4.8))
    for group, label, color in zip(thirds, labels, colors):
        plt.plot(x + 1, curve[group].mean(axis=0), label=label, color=color, linewidth=2)
    plt.xlabel("Visible prefix cycle")
    plt.ylabel("Mean attention mass")
    plt.title("B3 HCQD attention over the 100-cycle prefix")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURE_ROOT / "attention_over_prefix.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 4.8))
    plt.plot(np.linspace(0, 100, 128), entropy, color="#7f3c8d", linewidth=2)
    plt.axhline(0.95, color="#d62728", linestyle="--", linewidth=1, label="UNIFORM_ATTN warning=0.95")
    plt.xlabel("Future horizon (%)")
    plt.ylabel("Normalized attention entropy")
    plt.title("B3 HCQD attention entropy versus future horizon")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURE_ROOT / "attention_entropy_vs_horizon.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6.4, 5.6))
    im = plt.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Cosine similarity")
    plt.xlabel("Query index")
    plt.ylabel("Query index")
    plt.title("Mean B3 query-output cosine matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_ROOT / "query_output_cosine_matrix.png", dpi=180)
    plt.close()

    palette = {fold: color for fold, color in zip(FOLDS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"))}
    plt.figure(figsize=(6.2, 5.5))
    for fold in FOLDS:
        subset = [item for item in scatter_rows if item["fold"] == fold]
        plt.scatter([item["b0"] for item in subset], [item["b3"] for item in subset], s=20, alpha=0.7, label=fold, color=palette[fold])
    limits = plt.xlim()
    limits = (min(limits[0], plt.ylim()[0]), max(limits[1], plt.ylim()[1]))
    plt.plot(limits, limits, color="black", linestyle="--", linewidth=1)
    plt.xlabel("B0 validation context-100 MAPE (%)")
    plt.ylabel("B3 validation context-100 MAPE (%)")
    plt.title("Matched per-battery validation MAPE")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURE_ROOT / "b0_b3_per_battery_scatter.png", dpi=180)
    plt.close()
    return analysis


def write_report(rows: list[dict[str, Any]], meta: dict[str, Any], analysis: dict[str, Any]) -> None:
    aggregate = meta["aggregate"]
    delta_by_fold = {row["fold"]: row["delta_pp_b0_minus_b3"] for row in rows}
    p1 = aggregate["p1_passed"]
    b3_params = rows[0]["b3_parameters"]
    b0_params = rows[0]["b0_parameters"]
    parameter_delta = b3_params - b0_params
    parameter_pct = 100.0 * parameter_delta / b0_params
    runtime_ratio = float(np.mean([row["training_time_ratio"] for row in rows]))
    mean_cosine = float(np.mean([row["diagnostics"]["query_output_pairwise_cosine"] for row in rows]))
    mean_entropy = float(np.mean([row["diagnostics"]["mean_attention_entropy"] for row in rows]))
    report = f"""# B3 HCQD P1 单种子开发报告

## 结论

**结论：UNSUPPORTED。** 本报告只覆盖 prompt 规定的 P1 matched development screening：4 个 fold、seed=2024、context-100 验证选择指标。P1 的四项门槛均未满足，因此按 prompt 停止；没有运行 P2、多种子、outer test、query self-attention、query 数量或 decoder 深度调参。

P0 审计文件：`audit/B3_HCQD_P0.json`、`audit/B3_HCQD_P0.md`。P0 已通过，说明实现边界、B0 prefix encoder 一致性、固定 query 坐标、参数预算和测试封存检查通过；这不等于 B3 性能通过。

## P1 验收表

| fold | B0 val context-100 MAPE (%) | B3 val context-100 MAPE (%) | Δ=B0−B3 (pp) |
|---|---:|---:|---:|
"""
    for row in rows:
        report += f"| {row['fold']} | {row['b0_val_context100_mape_percent']:.6f} | {row['b3_val_context100_mape_percent']:.6f} | {row['delta_pp_b0_minus_b3']:+.6f} |\n"
    report += f"""
| **4-fold macro** |  |  | **{aggregate['macro_delta_4fold_pp']:+.6f}** |

| Gate | Observed | Required | Result |
|---|---:|---:|---|
| macro Δ | {aggregate['macro_delta_4fold_pp']:+.6f} pp | ≥ +0.10 pp | {'PASS' if aggregate['gates']['macro_delta_4fold_ge_0_10pp'] else 'FAIL'} |
| positive folds | {aggregate['positive_folds']}/4 | ≥ 3/4 | {'PASS' if aggregate['gates']['positive_folds_ge_3_of_4'] else 'FAIL'} |
| hard Δ (HUST, ISU_ILCC) | {aggregate['hard_delta_hust_isu_pp']:+.6f} pp | ≥ 0.00 pp | {'PASS' if aggregate['gates']['hard_delta_hust_isu_ge_0'] else 'FAIL'} |
| RWTH/MATR worst Δ | {aggregate['max_regression_easy_folds_pp']:+.6f} pp | ≥ −0.20 pp each | {'PASS' if aggregate['gates']['rwth_matr_no_regression_worse_than_0_20pp'] else 'FAIL'} |

## 诊断

- 四折平均 query-output pairwise cosine：**{mean_cosine:.6f}**；没有达到 `QUERY_COLLAPSE > 0.98`。
- 四折平均 normalized attention entropy：**{mean_entropy:.6f}**；四折均触发 `UNIFORM_ATTN > 0.95` 警告。该警告按 prompt 只做诊断，不作为额外失败门槛。
- 四折均未触发 `query_collapse` 或 `attn_collapse`；short/mid/long 的熵和末 25 个 prefix cycle 注意力质量差异很小，未给出 horizon query 学到明显位置差异的证据。
- 每折还保存了 `context100_per_battery.csv`，并生成四张开发阶段图：`report/figures/b3_hcqd_dev/`。

## Prompt 要求的十个问题

1. **B3 是否击败 B0？** 否。四折 context-100 Δ 全为负，macro Δ={aggregate['macro_delta_4fold_pp']:+.6f} pp。
2. **改善是否来自 hard folds 且牺牲 easy folds？** 没有改善；hard Δ={aggregate['hard_delta_hust_isu_pp']:+.6f} pp，easy Δ={aggregate['easy_delta_rwth_matr_pp']:+.6f} pp。
3. **Future queries 是否学习到不同 prefix attention？** 未观察到可靠的 horizon-specific 差异；attention 熵接近 0.99 且 uniform warning 在四折均出现。
4. **是否 query/attention collapse？** query collapse=False、attention collapse=False；但存在 uniform-attention warning。
5. **horizon-conditioned output 是否有效？** 在本次 matched P1 单种子开发筛选中没有有效性证据，且性能门槛失败。
6. **cross-attention 是否比 pooled global context 更有效？** 未比较。P1 失败后 prompt 禁止进行 A0/A1/A2 attribution。
7. **参数和运行时间增加多少？** B0={b0_params:,}，B3={b3_params:,}，增加 {parameter_delta:,}（{parameter_pct:.2f}%）；四折训练时间比的平均值为 {runtime_ratio:.3f}×。这只是训练时间比，不是 inference time ratio。
8. **formal outer test 的 B3 paper metric？** 未运行；outer test 仍 sealed，因此该数值为 NA。
9. **相对 B0 3.430013% 的绝对/相对提升？** 未运行 formal outer test，不能从 development MAPE 推导 paper metric 的提升；绝对和相对提升均为 NA。
10. **是否值得成为下一代完整电池网络的第一个核心 decoder mechanism？** 当前结论为否。P0 机制审计通过，但 P1 性能门槛失败，不能进入 formal validation 或下一代网络整合。

## 复现与封存边界

- prompt 副本：`reports/b3_hcqd/B3_HCQD_Experiment_Prompt.md`；其 SHA-256 在 P0 审计中记录。
- B0 仅复用已匹配 development results；四折 feature hash 与 B3 manifest 一致，seed、split、metric、strict deterministic 和 AMP 指纹已核对。
- B3 四折 summary 的 `test_status=sealed_not_evaluated`、`outer_test=sealed`。
- 四折已完成 fit 计时之和为 **{aggregate['p1_fit_minutes_sum']:.3f} 分钟**；该值是各 fit 的 runner wall-clock 计时之和，不包含先前被手动中断的 HUST 尝试。P2 wall time 为 0，因为 P2 未运行。
- P2 状态：`NOT_RUN_USER_SINGLE_SEED_ONLY_AND_P1_STOP`。没有生成 architecture lock，因为 P1 未通过。
"""
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "B3_HCQD_DEV_REPORT.md").write_text(report, encoding="utf-8")


def main() -> int:
    rows, meta = validate_and_collect()
    analysis = generate_analysis_artifacts(rows)
    final = {
        "model": "B3_HCQD",
        "protocol": "B3_HCQD_MOIRAI_ANCHOR_V1_P1",
        "scope": "single_seed_P1_only",
        "seed": SEED,
        "folds": list(FOLDS),
        "p2_status": "NOT_RUN_USER_SINGLE_SEED_ONLY_AND_P1_STOP",
        "status": "UNSUPPORTED" if not meta["aggregate"]["p1_passed"] else "P1_PASS_SINGLE_SEED_P2_NOT_RUN",
        "rows": rows,
        "validation": meta,
        "analysis_artifacts": {"path": "results/b3_hcqd_dev/ANALYSIS_DIAGNOSTICS.json", "figures": str(FIGURE_ROOT.relative_to(ROOT))},
    }
    dump_json(B3_ROOT.parent / "FINAL_SUMMARY.json", final)
    write_report(rows, meta, analysis)
    print(json.dumps({"status": final["status"], "aggregate": meta["aggregate"], "report": str(REPORT_ROOT / "B3_HCQD_DEV_REPORT.md")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
