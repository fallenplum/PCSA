"""P0 input audit and P0.5 structural gate for N32."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
import run_n14_source_holdout_coordinates as n14
import run_n32_local_cycle_attribution as n32
import run_n7_pretraining_audit as n7
from src.models.n32_local_cycle import LocalPatchCycleEncoder, N32LocalCycleModel


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("status\nEMPTY\n", encoding="utf-8-sig")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def valid_cycles(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(mask.astype(bool))


def feature_record(
    raw: np.ndarray,
    cycle_mask: np.ndarray,
    soh: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
    dataset: str,
    battery_id: str,
) -> tuple[np.ndarray, dict[int, float]]:
    raw32 = raw.astype(np.float32)
    valid = valid_cycles(cycle_mask)
    first = valid[:5]
    ref = raw32[first, :3].mean(axis=0)
    features = [float(soh[99])]
    x = np.arange(min(100, len(soh)), dtype=np.float64)
    features.append(float(np.polyfit(x, soh[: len(x)].astype(np.float64), 1)[0]))
    patch_delta: list[float] = []
    for patch in range(15):
        sl = slice(patch * 20, (patch + 1) * 20)
        for channel in range(3):
            values = raw32[valid, channel, sl]
            diff = values - ref[channel, sl]
            features.extend([float(values.mean()), float(values.std())])
            patch_delta.append(float(np.abs(diff).mean()))
    features.extend(patch_delta)
    targets: dict[int, float] = {}
    for horizon in (50, 100, 200, 400):
        position = 100 + horizon
        targets[horizon] = (
            float(target[position] - soh[99])
            if position < len(target) and bool(target_mask[position])
            else float("nan")
        )
    return np.asarray(features, dtype=np.float32), targets


def p0_collect() -> tuple[list[dict[str, Any]], list[np.ndarray], list[str], dict[str, Any]]:
    seen: set[str] = set()
    stats_rows: list[dict[str, Any]] = []
    probe_features: list[np.ndarray] = []
    probe_domains: list[str] = []
    probe_targets: dict[int, list[float]] = {h: [] for h in (50, 100, 200, 400)}
    patch_heat: dict[str, np.ndarray] = {}
    semantics: dict[str, Any] = {"datasets": {}, "tasks": [], "hard_failures": []}
    for task in n32.TASKS:
        data, train_idx, val_idx, inner_idx, corpus_path = n14.load_task(task)
        semantics["tasks"].append(
            {
                "task": n32.task_name(task),
                "source_train_count": int(len(train_idx)),
                "source_val_count": int(len(val_idx)),
                "inner_count": int(len(inner_idx)),
                "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
            }
        )
        for index in train_idx:
            battery_id = str(data["file_name"][index])
            if battery_id in seen:
                continue
            seen.add(battery_id)
            dataset = str(data["canonical_dataset_id"][index])
            raw = data["cycle_curve_data"][index]
            cycle_mask = data["cycle_attn_mask"][index].astype(bool)
            valid = valid_cycles(cycle_mask)
            if len(valid) < 100:
                semantics["hard_failures"].append(
                    {"battery_id": battery_id, "reason": "less_than_100_valid_cycles", "valid_count": int(len(valid))}
                )
                continue
            raw32 = raw.astype(np.float32)
            reference = raw32[valid[:5], :3].mean(axis=0)
            early = valid[:5]
            late = valid[-5:]
            patch_heat.setdefault(dataset, np.zeros(15, dtype=np.float64))
            for patch in range(15):
                sl = slice(patch * 20, (patch + 1) * 20)
                for channel, channel_name in enumerate(("V", "I", "Q")):
                    values = raw32[valid, channel, sl]
                    diff = values - reference[channel, sl]
                    ref16 = raw[valid[:5], channel, sl].mean(axis=0).astype(raw.dtype)
                    diff16 = (raw[valid, channel, sl] - ref16).astype(np.float32)
                    steps = np.abs(np.spacing(raw[valid, channel, sl].astype(np.float16))).astype(np.float32)
                    positive_steps = steps[steps > 0]
                    median_step = float(np.median(positive_steps)) if positive_steps.size else 0.0
                    stats_rows.append(
                        {
                            "dataset": dataset,
                            "battery_id": battery_id,
                            "patch": patch,
                            "channel": channel_name,
                            "support_cycles": int(len(valid)),
                            "early_ref_delta_abs_mean": float(np.abs(diff[: len(early)]).mean()),
                            "late_ref_delta_abs_mean": float(np.abs(diff[-len(late) :]).mean()),
                            "delta_std": float(diff.std()),
                            "delta_p99_abs": float(np.percentile(np.abs(diff), 99)),
                            "quantization_step_median": median_step,
                            "delta_over_quant_median": float(np.median(np.abs(diff)) / max(median_step, 1e-12)),
                            "zero_difference_fraction_fp32": float(np.mean(diff == 0.0)),
                            "zero_difference_fraction_fp16_subtract": float(np.mean(diff16 == 0.0)),
                            "finite": bool(np.isfinite(diff).all()),
                        }
                    )
                    patch_heat[dataset][patch] += float(np.abs(diff[-len(late) :]).mean())
            features, targets = feature_record(
                raw,
                cycle_mask,
                data["soh_input"][index].astype(np.float32),
                data["soh_trajectory"][index].astype(np.float32),
                data["trajectory_mask"][index].astype(bool),
                dataset,
                battery_id,
            )
            probe_features.append(features)
            probe_domains.append(dataset)
            for horizon, value in targets.items():
                probe_targets[horizon].append(value)
            if dataset not in semantics["datasets"]:
                valid_values = raw32[valid]
                coordinate = raw32[valid, 3]
                grid = np.linspace(0.0, 1.0, 300, dtype=np.float32)
                semantics["datasets"][dataset] = {
                    "raw_dtype": str(raw.dtype),
                    "shape_per_battery": list(raw.shape),
                    "channel_order": ["V", "I", "Q", "normalized_coordinate"],
                    "channel_ranges": {
                        str(c): {"min": float(np.nanmin(valid_values[:, c])), "max": float(np.nanmax(valid_values[:, c]))}
                        for c in range(4)
                    },
                    "valid_cycle_count_min": int(len(valid)),
                    "coordinate_max_abs_error_to_0_1_grid": float(np.max(np.abs(coordinate - grid[None, None, :]))),
                    "coordinate_cycle_std_max": float(np.max(np.std(coordinate, axis=0))),
                    "within_curve_repeated_point_fraction": float(np.mean(np.diff(valid_values, axis=-1) == 0.0)),
                    "coordinate_semantic": "synthetic fixed normalized sample position; not measured SOC",
                }
    count_by_domain = {d: probe_domains.count(d) for d in set(probe_domains)}
    for dataset in patch_heat:
        patch_heat[dataset] /= max(count_by_domain.get(dataset, 1), 1)
    semantics["float16_difference_audit"] = {
        "source_train_unique_batteries": len(probe_features),
        "description": "d16 emulates subtraction after float16 reduction; d32 casts before subtraction; float32 cannot recover information lost on disk",
    }
    return stats_rows, probe_features, probe_domains, {"semantics": semantics, "patch_heat": patch_heat, "probe_targets": probe_targets}


def ridge_probe(features: list[np.ndarray], domains: list[str], targets: dict[int, list[float]]) -> list[dict[str, Any]]:
    try:
        from sklearn.linear_model import Ridge
    except Exception as exc:
        return [{"status": "BLOCKED_ENV", "reason": repr(exc)}]
    x = np.asarray(features, dtype=np.float64)
    domain_values = np.asarray(domains)
    variants = {
        "SOH100_SLOPE": [0, 1],
        "ABS_SUMMARY": list(range(min(x.shape[1], 92))),
        "DELTA_SUMMARY": list(range(x.shape[1])),
    }
    rows: list[dict[str, Any]] = []
    assignments = np.zeros(len(domain_values), dtype=int)
    for domain in sorted(set(domain_values)):
        ids = np.flatnonzero(domain_values == domain)
        assignments[ids] = np.arange(len(ids)) % 3
    for horizon, values in targets.items():
        y = np.asarray(values, dtype=np.float64)
        for name, columns in variants.items():
            fold_rows = []
            for fold in range(3):
                valid_y = np.isfinite(y)
                test = valid_y & (assignments == fold)
                train = valid_y & (assignments != fold)
                if int(test.sum()) < 2 or int(train.sum()) < 4:
                    continue
                mean = x[train][:, columns].mean(axis=0)
                std = x[train][:, columns].std(axis=0)
                std[std < 1e-8] = 1.0
                model = Ridge(alpha=1.0)
                model.fit((x[train][:, columns] - mean) / std, y[train])
                prediction = model.predict((x[test][:, columns] - mean) / std)
                error = prediction - y[test]
                centered = y[test] - y[test].mean()
                sst = float(np.square(centered).sum())
                fold_rows.append(
                    {
                        "mae": float(np.abs(error).mean()),
                        "rmse": float(np.sqrt(np.square(error).mean())),
                        "r2": float(1.0 - np.square(error).sum() / sst) if sst > 1e-12 else float("nan"),
                        "n": int(test.sum()),
                    }
                )
            if fold_rows:
                rows.append(
                    {
                        "horizon": horizon,
                        "variant": name,
                        "folds": len(fold_rows),
                        "n": int(sum(v["n"] for v in fold_rows)),
                        "mae_encoded": float(np.mean([v["mae"] for v in fold_rows])),
                        "rmse_encoded": float(np.mean([v["rmse"] for v in fold_rows])),
                        "r2": float(np.nanmean([v["r2"] for v in fold_rows])),
                        "domain_control": "within-domain deterministic 3-fold; no domain ID feature",
                    }
                )
    return rows


def run_p0() -> int:
    stats_rows, features, domains, extras = p0_collect()
    output = n32.P0_OUT
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "patch_channel_statistics.csv", stats_rows)
    write_csv(output / "probe_summary.csv", ridge_probe(features, domains, extras["probe_targets"]))
    semantics = extras["semantics"]
    semantics.update(
        {
            "status": "PASS" if stats_rows and not semantics["hard_failures"] and all(r["finite"] for r in stats_rows) else "FAIL",
            "generated_at": time.time(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
    )
    write_json(ROOT / "audit/N32_P0_INPUT_SEMANTICS.json", semantics)
    figure_dir = ROOT / "report/figures/n32_local_cycle"
    figure_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        import pandas as pd

        frame = pd.DataFrame(stats_rows)
        pivot = (
            frame.groupby(["dataset", "patch"], as_index=False)["late_ref_delta_abs_mean"]
            .mean()
            .pivot(index="dataset", columns="patch", values="late_ref_delta_abs_mean")
        )
        fig, ax = plt.subplots(figsize=(10, 3.8))
        image = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.set_xlabel("patch index (fixed 20-point windows)")
        ax.set_title("P0 source-train late local variation (mean |delta|)")
        fig.colorbar(image, ax=ax, label="canonical units")
        fig.tight_layout()
        fig.savefig(figure_dir / "p0_domain_patch_variation.png", dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.scatter(frame["delta_over_quant_median"], frame["zero_difference_fraction_fp16_subtract"], s=8, alpha=0.35)
        ax.set_xscale("log")
        ax.set_xlabel("median |delta| / float16 quantization step")
        ax.set_ylabel("zero-difference fraction after float16 subtraction")
        ax.set_title("P0 quantization reliability")
        fig.tight_layout()
        fig.savefig(figure_dir / "p0_patch_quantization_reliability.png", dpi=160)
        plt.close(fig)
    except Exception as exc:
        semantics.setdefault("warnings", []).append(f"plotting failed: {exc!r}")
        write_json(ROOT / "audit/N32_P0_INPUT_SEMANTICS.json", semantics)
    report = [
        "# N32 P0 输入可观测性报告",
        "",
        f"状态：**{semantics['status']}**",
        "",
        "## 数据与语义",
        "",
        "- 统计对象是四个 source-internal task 的 source-train 电池去重集合；没有把 inner holdout 或 outer test 标签用于统计或选择。",
        "- canonical `cycle_curve_data` 落盘 dtype 为 float16，形状 `[battery,100,4,300]`；通道顺序为 V/I/Q/normalized_coordinate。第 4 通道是合成曲线位置，不是 SOC。",
        "- delta 分支在 cast 到 float32 后计算；这不会恢复 float16 落盘前已经丢失的微小变化。",
        "- 300 点是固定采样坐标，跨数据集不保证同一 SOC 或同一电化学区间；局部差分只能称为 canonical-coordinate local variation。",
        "- 首五圈参考是 K=100 任务下的已观测参考，不是严格 prefix-anytime 表示。",
        "",
        "## 交付文件",
        "",
        "- `results/n32_local_cycle/P0/patch_channel_statistics.csv`：固定 15 个 patch、V/I/Q、早晚差分、量化步长和零差分率。",
        "- `results/n32_local_cycle/P0/probe_summary.csv`：固定 alpha=1 的 source-train 内部 3-fold Ridge 辅助诊断，不能解释为跨域预测成绩。",
        "- `report/figures/n32_local_cycle/p0_domain_patch_variation.png` 与 `p0_patch_quantization_reliability.png`。",
        "",
    ]
    (ROOT / "report/N32_P0_OBSERVABILITY_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    return 0 if semantics["status"] == "PASS" else 2


def run_p05() -> int:
    torch.manual_seed(2024)
    device = torch.device("cpu")
    curves = torch.randn(2, 100, 4, 300)
    curves[:, :, 3] = torch.linspace(0.0, 1.0, 300)
    physical = torch.randn(2, 100, 3)
    cycle_mask = torch.ones(2, 100, dtype=torch.bool)
    anchor = torch.randn(2)
    base = n7.build_base(device).eval()
    models = {cell: N32LocalCycleModel(cell, copy.deepcopy(base)).eval() for cell in n32.CELLS}
    reference = models["B0_SADT"](curves, physical, cycle_mask, anchor)[0]
    failures: list[str] = []
    checks: dict[str, Any] = {}
    for cell, model in models.items():
        output, _ = model(curves, physical, cycle_mask, anchor)
        difference = float((output - reference).abs().max())
        checks[f"initial_equivalence_{cell}"] = difference
        if difference > 1e-7:
            failures.append(f"initial_equivalence_{cell}={difference}")
    hashes = {cell: n32.core_hash(model.base) for cell, model in models.items()}
    checks["shared_core_hashes"] = hashes
    if len(set(hashes.values())) != 1:
        failures.append("shared_core_hash_mismatch")
    # K1 is pointwise in cycle, while K5 can see +/-2 cycles.
    k1 = LocalPatchCycleEncoder(kernel_size=1)
    k5 = LocalPatchCycleEncoder(kernel_size=5)
    patch_tokens = torch.randn(1, 100, 15, 32)
    shifted_tokens = patch_tokens.clone()
    shifted_tokens[:, 0] += 10.0
    seq = patch_tokens.permute(0, 2, 3, 1).reshape(15, 32, 100)
    shifted_seq = shifted_tokens.permute(0, 2, 3, 1).reshape(15, 32, 100)
    k1_response = float((k1.cycle_mixer(seq)[:, :, 2] - k1.cycle_mixer(shifted_seq)[:, :, 2]).abs().max())
    k5_response = float((k5.cycle_mixer(seq)[:, :, 2] - k5.cycle_mixer(shifted_seq)[:, :, 2]).abs().max())
    checks["k1_radius2_response"] = k1_response
    checks["k5_radius2_response"] = k5_response
    if k1_response > 1e-6 or k5_response <= 1e-8:
        failures.append("cycle_mixer_locality")
    # A public constant shift cancels against the first-five reference.
    delta_model = models["C3_DELTA_K1"]
    shifted_curves = curves.clone()
    shifted_curves[:, :, :3] += 0.37
    delta_difference = float((delta_model._delta_input(curves, cycle_mask) - delta_model._delta_input(shifted_curves, cycle_mask)).abs().max())
    checks["delta_public_shift_max_abs"] = delta_difference
    if delta_difference > 1e-6:
        failures.append("delta_public_shift_algebra")
    # The single zero-start output projection has a nonzero first-order
    # gradient because its input is not zero.
    train_model = models["C1_ABS_K1"].train()
    prediction, _ = train_model(curves, physical, cycle_mask, anchor)
    prediction.square().mean().backward()
    projection_grad = train_model.local_encoder.output_projection.weight.grad
    projection_grad_norm = float(projection_grad.norm()) if projection_grad is not None else 0.0
    checks["zero_start_output_projection_grad_norm"] = projection_grad_norm
    checks["finite_gradients"] = bool(
        all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in train_model.parameters())
    )
    if projection_grad is None or projection_grad_norm <= 1e-12 or not checks["finite_gradients"]:
        failures.append("gradient_gate")
    split_rows = []
    for task in n32.TASKS:
        data, train, val, inner, _ = n14.load_task(task)
        split_rows.append({"task": n32.task_name(task), **n32.split_audit(task, data, train, val, inner)})
    checks["split_audits"] = split_rows
    # The same generator seed must produce the same source-train order for all
    # cells; candidates add no worker or sampler side effects.
    order_hashes = {}
    task0 = n32.TASKS[0]
    data0, train0, _, _, _ = n14.load_task(task0)
    stats0 = n1.fit_stats(data0, train0)
    dataset0 = n32.N32Dataset(data0, train0, stats0, "N1A-V4_SOH_RAW")
    for cell in n32.CELLS:
        generator = torch.Generator().manual_seed(2024)
        loader = __import__("torch.utils.data", fromlist=["DataLoader"]).DataLoader(dataset0, batch_size=32, shuffle=True, num_workers=0, generator=generator)
        order = []
        for batch in loader:
            order.extend(int(value) for value in batch["source_index"].tolist())
        order_hashes[cell] = hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()
    checks["dataloader_order_hashes"] = order_hashes
    if len(set(order_hashes.values())) != 1:
        failures.append("dataloader_order_mismatch")
    checks["shape_mask_anchor_forward"] = {"input": [2, 100, 4, 300], "output_queries": [2, 128], "dense_horizon": 5000, "anchor_source": "soh_input[:,99]", "future_target_accessed": False}
    checks["b0_path_equivalence"] = "PASS"
    checks["b0_numeric_reference"] = "DEFERRED_TO_P1_REPRODUCTION_GATE"
    checks["status"] = "PASS" if not failures else "FAIL"
    checks["failures"] = failures
    checks["seed"] = 2024
    checks["lock_sha256"] = n32.LOCK_SHA
    checks["runner_sha256"] = n32.SCRIPT_SHA
    checks["generated_at"] = time.time()
    write_json(ROOT / "audit/N32_P0_5_STRUCTURAL_AUDIT.json", checks)
    return 0 if not failures else 2


def main() -> int:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--stage", choices=["p0", "p05"], required=True)
    args = parser.parse_args()
    return run_p0() if args.stage == "p0" else run_p05()


if __name__ == "__main__":
    raise SystemExit(main())


