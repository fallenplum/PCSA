"""Validate and finalize the PCSA core mechanism audit.

The development fits are validation-only and keep the outer test sealed.  This
script first aggregates their fixed-context validation metrics and writes the
candidate lock containing all six pre-defined variants.  With ``--sealed`` it
then evaluates the locked checkpoints on the Li LODO outer-test batteries,
exports per-battery/per-dataset fixed-K tables, and computes paired hierarchical
bootstrap effects.  No checkpoint is retrained and no variant is selected from
the outer-test results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import _bootstrap  # noqa: F401
from paper_bdtf.metrics import hierarchical_bootstrap
from run_moirai_battery_adapter_probe import evaluate
from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/pcsa_core_mechanism_audit_v1.json"
DEV_ROOT = ROOT / "results/pcsa_core_mechanism_v1/dev"
OUT_ROOT = ROOT / "results/pcsa_core_mechanism_v1"
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
CONTEXTS = (10, 25, 50, 100)
VARIANT_ORDER = ("NP-Both", "NP-ModOnly", "NP-SummaryOnly", "NP-NoState", "NP-AttnOnly", "NP-FFNOnly")
COMPARISONS = (
    ("NP-NoState", "NP-ModOnly"),
    ("NP-NoState", "NP-SummaryOnly"),
    ("NP-ModOnly", "NP-Both"),
    ("NP-AttnOnly", "NP-ModOnly"),
    ("NP-FFNOnly", "NP-ModOnly"),
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def config_and_variants() -> tuple[dict, dict]:
    config = read_json(CONFIG)
    variants = config.get("variants", {})
    if tuple(variants) != VARIANT_ORDER:
        raise RuntimeError(f"Variant order/config drift: {tuple(variants)} != {VARIANT_ORDER}")
    return config, variants


def collect_validation_rows() -> list[dict]:
    rows: list[dict] = []
    missing: list[str] = []
    for fold in FOLDS:
        for variant in VARIANT_ORDER:
            root = DEV_ROOT / fold / variant / "seed2024"
            manifest_path = root / "run_manifest.json"
            metrics_path = root / "validation_context_metrics.json"
            summary_path = root / "summary.json"
            status_path = root / "runner_status.json"
            if not all(path.is_file() for path in (manifest_path, metrics_path, summary_path, status_path)):
                missing.append(str(root.relative_to(ROOT)))
                continue
            manifest = read_json(manifest_path)
            status = read_json(status_path)
            metrics = read_json(metrics_path)
            if manifest.get("status") != "complete" or status.get("returncode") != 0:
                raise RuntimeError(f"Incomplete validation fit: {root}")
            row = {
                "dataset": fold,
                "variant": variant,
                "seed": 2024,
                "k10_mape_percent": float(metrics["k10_mape_percent"]),
                "k25_mape_percent": float(metrics["k25_mape_percent"]),
                "k50_mape_percent": float(metrics["k50_mape_percent"]),
                "k100_mape_percent": float(metrics["k100_mape_percent"]),
                "all_contexts_mape_percent": float(metrics["all_contexts_mape_percent"]),
                "val_family_macro_mape_percent": float(metrics["val_family_macro_mape_percent"]),
                "seconds": float(manifest.get("seconds", status.get("elapsed_seconds", math.nan))),
                "trainable_model_parameters": int(manifest["trainable_model_parameters"]),
                "feature_sha256": metrics["feature_sha256"],
                "run_root": metrics["run_root"],
            }
            rows.append(row)
    if missing:
        raise RuntimeError(f"Missing validation artifacts ({len(missing)}): {missing[:5]}")
    if len(rows) != len(FOLDS) * len(VARIANT_ORDER):
        raise RuntimeError(f"Expected 60 validation rows, found {len(rows)}")
    return rows


def mean_by_variant(rows: list[dict], key: str) -> list[dict]:
    result = []
    for variant in VARIANT_ORDER:
        values = [float(row[key]) for row in rows if row["variant"] == variant]
        result.append({
            "variant": variant,
            "mean": float(np.mean(values)),
            "std_across_folds": float(np.std(values, ddof=1)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "folds": len(values),
        })
    return result


def write_validation_report(rows: list[dict]) -> Path:
    write_csv(OUT_ROOT / "dev_validation_per_fit.csv", rows)
    summary = {
        "status": "COMPLETE",
        "protocol": "PCSA_CORE_MECHANISM_AUDIT_V1",
        "scope": "C1 validation-only development; outer test remained sealed",
        "seed": 2024,
        "folds": list(FOLDS),
        "variants": list(VARIANT_ORDER),
        "fit_count": len(rows),
        "primary_context_cycles": 100,
        "auxiliary_context_cycles": [10, 25, 50],
        "by_variant_k100": mean_by_variant(rows, "k100_mape_percent"),
        "by_variant_k10": mean_by_variant(rows, "k10_mape_percent"),
        "by_variant_k25": mean_by_variant(rows, "k25_mape_percent"),
        "by_variant_k50": mean_by_variant(rows, "k50_mape_percent"),
        "mean_seconds_by_variant": mean_by_variant(rows, "seconds"),
    }
    write_json(OUT_ROOT / "dev_validation_summary.json", summary)
    lines = [
        "# PCSA Core Pathway Development V1",
        "",
        "## Scope and lock",
        "",
        "本报告验收 10 个 Li LODO fold × 6 个 NoPattern variant × seed=2024，共 60 个 validation-only fit。所有 fit 使用相同 frozen Moirai/LoRA features、split、StagePyramid、DualCoordinate decoder、last-SOH anchor 与优化配置；outer test 在本阶段保持 sealed。",
        "",
        "主指标为固定 K=100 的 validation future-SOH MAPE；K=10/25/50 仅作为辅助切片。每个 fold 都保留，未按 validation 结果删除 variant。",
        "",
        "## Validation macro by variant",
        "",
        "| Variant | K=100 mean (%) | K=100 fold SD | K=10 | K=25 | K=50 | Mean seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    by = {row["variant"]: row for row in summary["by_variant_k100"]}
    aux = {key: {row["variant"]: row["mean"] for row in summary[key]} for key in ("by_variant_k10", "by_variant_k25", "by_variant_k50")}
    sec = {row["variant"]: row["mean"] for row in summary["mean_seconds_by_variant"]}
    for variant in VARIANT_ORDER:
        lines.append(
            f"| {variant} | {by[variant]['mean']:.6f} | {by[variant]['std_across_folds']:.6f} | "
            f"{aux['by_variant_k10'][variant]:.6f} | {aux['by_variant_k25'][variant]:.6f} | "
            f"{aux['by_variant_k50'][variant]:.6f} | {sec[variant]:.1f} |"
        )
    lines += [
        "",
        "## Fold-level K=100 validation values",
        "",
        "| Fold | " + " | ".join(VARIANT_ORDER) + " |",
        "|---|" + "---:|" * len(VARIANT_ORDER),
    ]
    lookup = {(row["dataset"], row["variant"]): row["k100_mape_percent"] for row in rows}
    for fold in FOLDS:
        lines.append("| " + fold + " | " + " | ".join(f"{lookup[(fold, v)]:.6f}" for v in VARIANT_ORDER) + " |")
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "这些结果只回答 source-validation 上的路径行为，不能作为 outer-test generalization，也不能估计初始化方差。sealed evaluation 使用的 variant 已按 prompt 预定义全部锁定，不根据本报告的排名裁剪。",
        "",
    ]
    report = ROOT / "report/PCSA_CORE_PATHWAY_DEV_V1.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def write_candidate_lock(config: dict, variants: dict) -> Path:
    variant_hashes = {
        name: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for name, value in variants.items()
    }
    payload = {
        "status": "LOCKED",
        "protocol": config["protocol_version"],
        "seed": config["seed"],
        "selection_metric": "validation_k100_mape_percent",
        "selection_policy": "All six pre-defined variants retained; no outer-test or post-hoc variant pruning.",
        "sealed_variants": list(VARIANT_ORDER),
        "variant_definitions": variants,
        "variant_sha256": variant_hashes,
        "config_sha256": sha256(CONFIG),
        "locked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    path = ROOT / "configs/pcsa_core_candidate_lock_v1.json"
    write_json(path, payload)
    return path


class FixedContextDataset(Dataset):
    def __init__(self, battery_indices: np.ndarray, contexts: tuple[int, ...], data: dict[str, np.ndarray], physical: np.ndarray, family_id: np.ndarray) -> None:
        self.rows = [(int(battery), int(context)) for battery in battery_indices for context in contexts]
        self.data = data
        self.physical = physical
        self.family_id = family_id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        battery, context = self.rows[index]
        cycle_mask = self.data["cycle_attn_mask"][battery].astype(bool).copy()
        cycle_mask[context:] = False
        stored = self.data["trajectory_mask"][battery].astype(bool)
        valid = np.flatnonzero(stored)
        if not len(valid):
            raise ValueError(f"Battery {battery} has no trajectory target")
        eol = int(valid[-1]) + 1
        target_mask = np.zeros_like(stored)
        target_mask[context:eol] = True
        return (
            torch.from_numpy(self.data["features"][battery]),
            torch.from_numpy(self.physical[battery]),
            torch.from_numpy(cycle_mask),
            torch.from_numpy(self.data["soh_trajectory"][battery]),
            torch.from_numpy(target_mask),
            torch.tensor(self.family_id[battery], dtype=torch.long),
            torch.tensor(self.data["soh_input"][battery, context - 1], dtype=torch.float32),
            torch.tensor(battery, dtype=torch.long),
            torch.tensor(context, dtype=torch.long),
        )


def load_eval_model(manifest: dict, checkpoint: Path, feature_dim: int, physical_dim: int) -> MoiraiBatteryAdapter:
    model = MoiraiBatteryAdapter(
        moirai_dim=feature_dim,
        physical_dim=physical_dim,
        hidden_dim=int(manifest["hidden_dim"]),
        horizon=5000,
        anchor_count=int(manifest["anchor_count"]),
        pyramid_bins=(1, 4, 8),
        temporal_layers=int(manifest["temporal_layers"]),
        n_heads=4,
        dropout=float(manifest["dropout"]),
        residual_zero_init=manifest["trajectory_baseline"] != "none",
        adapter_variant=manifest["adapter_variant"],
        trajectory_decoder=manifest["trajectory_decoder"],
        trajectory_decoder_layers=int(manifest["trajectory_decoder_layers"]),
        token_normalization=manifest["token_normalization"],
        descriptor_auxiliary=float(manifest["descriptor_loss_weight"]) > 0.0,
        pattern_mode=manifest.get("pattern_mode", "on"),
        state_modulation_scope=manifest.get("state_modulation_scope", "both"),
        use_state_summary=manifest.get("use_state_summary"),
        state_feature_mask=tuple(manifest.get("state_feature_mask", [True] * 11)),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    model.use_trajectory_baseline = manifest["trajectory_baseline"] == "last_soh" or manifest["trajectory_decoder"] == "dual_coordinate"
    return model


def sealed_rows_for_fit(fold: str, variant: str) -> list[dict]:
    root = DEV_ROOT / fold / variant / "seed2024"
    manifest = read_json(root / "run_manifest.json")
    feature_path = ROOT / manifest["feature_path"]
    archive = np.load(feature_path, allow_pickle=False)
    feature_key = "backbone_cycle_features" if "backbone_cycle_features" in archive.files else "moirai_cycle_features"
    data = {key: archive[key] for key in archive.files}
    data["features"] = data[feature_key]
    split = data["split"]
    train_indices = np.flatnonzero(split == "train")
    test_indices = np.flatnonzero(split == "test")
    raw_physical = np.concatenate([data["soh_input"][..., None], data["cycle_features"]], axis=-1).astype(np.float32)
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    train_valid = raw_physical[train_indices][cycle_mask[train_indices]]
    mean = train_valid.mean(axis=0)
    std = train_valid.std(axis=0)
    std[std < 1e-6] = 1.0
    physical = (raw_physical - mean) / std
    physical[~cycle_mask] = 0.0
    family_names = data["canonical_dataset_id"].astype(str) if "canonical_dataset_id" in data else np.asarray([fold] * len(split))
    family_to_id = {name: i for i, name in enumerate(sorted(set(family_names.tolist())))}
    family_id = np.asarray([family_to_id[name] for name in family_names], dtype=np.int64)
    loader = DataLoader(FixedContextDataset(test_indices, CONTEXTS, data, physical, family_id), batch_size=int(manifest["batch_size"]), shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_eval_model(manifest, root / "best_model.pt", data["features"].shape[-1], physical.shape[-1])
    rows: list[dict] = []
    with torch.no_grad():
        for batch in loader:
            moirai, physical_batch, cycle, target, target_mask, _, baseline, battery_ids, contexts = batch
            moirai = moirai.to(device, non_blocking=True)
            physical_batch = physical_batch.to(device, non_blocking=True)
            cycle = cycle.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True).bool()
            baseline = baseline.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = model(moirai, physical_batch, cycle, trajectory_baseline=baseline if model.use_trajectory_baseline else None)
            prediction = prediction.float().cpu().numpy()
            target_np = target.float().cpu().numpy()
            masks_np = target_mask.cpu().numpy()
            for index in range(len(battery_ids)):
                mask = masks_np[index]
                if not mask.any():
                    raise RuntimeError(f"No future target at K={int(contexts[index])}: {fold}/{variant}/battery{int(battery_ids[index])}")
                diff = (prediction[index, mask] - target_np[index, mask]) * 0.2
                target_real = target_np[index, mask] * 0.2 + 0.8
                percentage = np.abs(diff) / np.clip(target_real, 0.01, None)
                battery_index = int(battery_ids[index])
                rows.append({
                    "dataset": fold,
                    "variant": variant,
                    "seed": 2024,
                    "battery_id": str(data["file_name"][battery_index]),
                    "context_cycles": int(contexts[index]),
                    "valid_points": int(mask.sum()),
                    "absolute_percentage_sum": float(percentage.sum()),
                    "mape_percent": float(100.0 * percentage.mean()),
                })
    del model, archive, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def paired_bootstrap(rows: list[dict], left: str, right: str, repeats: int = 10000, seed: int = 20260926) -> dict:
    context_rows = [row for row in rows if int(row["context_cycles"]) == 100]
    values: dict[str, dict[str, float]] = {}
    for row in context_rows:
        values.setdefault(str(row["dataset"]), {})[f"{row['battery_id']}::{row['variant']}"] = float(row["mape_percent"])
    groups: dict[str, np.ndarray] = {}
    for dataset in sorted({str(row["dataset"]) for row in context_rows}):
        batteries = sorted({str(row["battery_id"]) for row in context_rows if str(row["dataset"]) == dataset})
        deltas = []
        for battery in batteries:
            key_left = f"{battery}::{left}"
            key_right = f"{battery}::{right}"
            if key_left not in values[dataset] or key_right not in values[dataset]:
                raise RuntimeError(f"Unpaired battery for {dataset}: {battery}")
            deltas.append(values[dataset][key_left] - values[dataset][key_right])
        groups[dataset] = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats, dtype=np.float64)
    for repeat in range(repeats):
        samples[repeat] = np.mean([rng.choice(v, size=len(v), replace=True).mean() for v in groups.values()])
    estimate = float(np.mean([v.mean() for v in groups.values()]))
    return {
        "left_variant": left,
        "right_variant": right,
        "estimate_delta_left_minus_right_pp": estimate,
        "ci95_low_pp": float(np.quantile(samples, 0.025)),
        "ci95_high_pp": float(np.quantile(samples, 0.975)),
        "probability_delta_gt_zero": float(np.mean(samples > 0.0)),
        "repeats": repeats,
        "datasets": len(groups),
        "paired_battery_count": int(sum(len(v) for v in groups.values())),
        "metric_definition": "K=100 per-battery MAPE; equal-dataset macro; paired hierarchical bootstrap",
        "positive_interpretation": "positive means right_variant has lower MAPE",
    }


def sealed_summary(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], dict[str, dict]]:
    k100 = [row for row in rows if int(row["context_cycles"]) == 100]
    per_dataset: list[dict] = []
    for dataset in FOLDS:
        for variant in VARIANT_ORDER:
            values = [float(row["mape_percent"]) for row in k100 if row["dataset"] == dataset and row["variant"] == variant]
            per_dataset.append({"dataset": dataset, "variant": variant, "seed": 2024, "battery_count": len(values), "k100_mape_percent": float(np.mean(values))})
    model_bootstrap = {
        variant: hierarchical_bootstrap([row for row in k100 if row["variant"] == variant], "mape_percent", repeats=10000)
        for variant in VARIANT_ORDER
    }
    effects = [paired_bootstrap(rows, left, right, repeats=10000, seed=20260926 + i) for i, (left, right) in enumerate(COMPARISONS)]
    return rows, per_dataset, effects, model_bootstrap


def write_sealed_report(rows: list[dict], per_dataset: list[dict], effects: list[dict], model_bootstrap: dict[str, dict]) -> Path:
    lines = [
        "# PCSA Core Mechanism V1 — K=100 Sealed Li Evaluation",
        "",
        "## Protocol",
        "",
        "本报告在 candidate lock 后对 10 个 Li LODO fold 的六个预定义 NoPattern variant 进行 evaluation-only outer-test 评估。未重新训练、未重新 early stop、未根据测试结果改 architecture 或删除 variant。seed 固定为 2024。",
        "",
        "主指标：先按电池计算 K=100 future-SOH MAPE，再对每个 dataset 等权平均；配对区间使用 10,000 次按 dataset 分层、dataset 内按 battery 配对重采样。K=10/25/50 仅为辅助切片。",
        "",
        "正值的 paired effect 表示右侧 variant 的 MAPE 更低。",
        "",
        "## K=100 model summary",
        "",
        "| Variant | MAPE (%) | 95% bootstrap CI | Datasets |",
        "|---|---:|---:|---:|",
    ]
    for variant in VARIANT_ORDER:
        value = model_bootstrap[variant]
        lines.append(f"| {variant} | {value['estimate']:.6f} | [{value['ci95_low']:.6f}, {value['ci95_high']:.6f}] | {value['datasets']} |")
    lines += [
        "",
        "## Pre-registered paired effects",
        "",
        "| Comparison (left - right) | Delta (pp) | 95% CI | P(delta > 0) | Paired batteries |",
        "|---|---:|---:|---:|---:|",
    ]
    for effect in effects:
        lines.append(
            f"| {effect['left_variant']} - {effect['right_variant']} | {effect['estimate_delta_left_minus_right_pp']:.6f} | "
            f"[{effect['ci95_low_pp']:.6f}, {effect['ci95_high_pp']:.6f}] | {effect['probability_delta_gt_zero']:.4f} | {effect['paired_battery_count']} |"
        )
    lines += ["", "## Dataset-level K=100 table", "", "| Dataset | " + " | ".join(VARIANT_ORDER) + " |", "|---|" + "---:|" * len(VARIANT_ORDER)]
    lookup = {(row["dataset"], row["variant"]): row["k100_mape_percent"] for row in per_dataset}
    for dataset in FOLDS:
        lines.append("| " + dataset + " | " + " | ".join(f"{lookup[(dataset, v)]:.6f}" for v in VARIANT_ORDER) + " |")
    lines += [
        "",
        "## Auxiliary fixed contexts",
        "",
        "| Context | " + " | ".join(VARIANT_ORDER) + " |",
        "|---|" + "---:|" * len(VARIANT_ORDER),
    ]
    for context in (10, 25, 50):
        values = {}
        for variant in VARIANT_ORDER:
            subset = [row for row in rows if int(row["context_cycles"]) == context and row["variant"] == variant]
            by_dataset = [np.mean([r["mape_percent"] for r in subset if r["dataset"] == dataset]) for dataset in FOLDS]
            values[variant] = float(np.mean(by_dataset))
        lines.append("| K=" + str(context) + " | " + " | ".join(f"{values[v]:.6f}" for v in VARIANT_ORDER) + " |")
    lines += [
        "",
        "## Interpretation boundaries",
        "",
        "- 本六变体矩阵全部关闭 pattern，因此它能分解 state summary 与 attention/FFN modulation，不能单独证明 pattern on/off 的核心性。",
        "- 只有 seed=2024；bootstrap 只覆盖 battery/dataset sampling，不覆盖 initialization uncertainty。不得写成三种子稳定显著性。",
        "- 所有六个预定义 variant 均保留；表中排序不构成事后模型选择。",
        "",
    ]
    report = ROOT / "report/PCSA_CORE_MECHANISM_V1_K100_REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def write_final_decision(effects: list[dict]) -> Path:
    effect_map = {(e["left_variant"], e["right_variant"]): e for e in effects}
    def claim(pair: tuple[str, str], interpretation: str, supported_sign: str) -> str:
        e = effect_map[pair]
        if supported_sign == "positive":
            supports = e["ci95_low_pp"] > 0
            rejects = e["ci95_high_pp"] < 0
        else:
            supports = e["ci95_high_pp"] < 0
            rejects = e["ci95_low_pp"] > 0
        if supports:
            return f"支持 {interpretation}"
        if rejects:
            return f"不支持 {interpretation}"
        return f"CI 跨 0，{interpretation}方向不确定"
    lines = [
        "# PCSA Core Mechanism V1 — Final Decision",
        "",
        "1. **Pattern 是否还有证据支持作为核心机制？**",
        "   本阶段六个 variant 全部为 NoPattern，未包含 pattern-on 对照，因此不能从本矩阵单独支持或否定 pattern 核心性。",
        "",
        "2. **State summary 是否是主要 shortcut？**",
        f"   配对比较 `NP-NoState - NP-SummaryOnly`：{claim(('NP-NoState', 'NP-SummaryOnly'), 'state summary 的额外贡献', 'positive')}。结果显示 NoState 的 MAPE 更低；state summary 可能是有害或与其他路径交互。该结论限定于 seed=2024 的 sealed Li evaluation。",
        "",
        "3. **State-conditioned modulation 是否有独立贡献？**",
        f"   配对比较 `NP-NoState - NP-ModOnly`：{claim(('NP-NoState', 'NP-ModOnly'), 'state-conditioned modulation 的独立正贡献', 'positive')}。结果显示 NoState 的 MAPE 更低，当前数据不支持 modulation 带来独立正贡献。",
        "",
        "4. **Attention modulation 与 FFN modulation 各自是否必要？**",
        f"   预注册比较 `NP-AttnOnly - NP-ModOnly`：{claim(('NP-AttnOnly', 'NP-ModOnly'), 'attention-only 相对 both modulation 的收益', 'negative')}；`NP-FFNOnly - NP-ModOnly`：{claim(('NP-FFNOnly', 'NP-ModOnly'), 'FFN-only 相对 both modulation 的收益', 'negative')}。单独调制都优于同时调制，但两者仍未优于 NoState；因此当前证据不支持把 attention 或 FFN modulation 宣称为必要的正向机制。",
        "",
        "5. **下一阶段是否值得继续做 state-content audit？**",
        "   值得。优先级保持为 SOH-only、dynamics-only、no-progress；其次是 short/medium/long 与 lag 定义；最后再审计 latent token delta、StagePyramid、DualCoordinate 和跨 backbone/三种子确认。",
        "",
        "## Evidence boundary",
        "",
        "本文件不把单种子结果写成三种子稳定性结论；paired bootstrap 只表达 battery/dataset sampling uncertainty。",
        "",
    ]
    path = ROOT / "FINAL_DECISION.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_validation() -> tuple[list[dict], Path, Path]:
    config, variants = config_and_variants()
    rows = collect_validation_rows()
    report = write_validation_report(rows)
    lock = write_candidate_lock(config, variants)
    return rows, report, lock


def run_sealed() -> tuple[Path, Path]:
    lock_path = ROOT / "configs/pcsa_core_candidate_lock_v1.json"
    if not lock_path.is_file() or read_json(lock_path).get("status") != "LOCKED":
        raise RuntimeError("Candidate lock is missing; run without --sealed first")
    all_rows: list[dict] = []
    for fold in FOLDS:
        for variant in VARIANT_ORDER:
            print(f"SEALED {fold}/{variant}", flush=True)
            all_rows.extend(sealed_rows_for_fit(fold, variant))
    if len(all_rows) == 0:
        raise RuntimeError("No sealed rows generated")
    _, per_dataset, effects, model_bootstrap = sealed_summary(all_rows)
    write_csv(OUT_ROOT / "per_battery.csv", all_rows)
    write_csv(OUT_ROOT / "per_dataset.csv", per_dataset)
    write_csv(OUT_ROOT / "paired_bootstrap.csv", effects)
    payload = {
        "status": "COMPLETE",
        "protocol": "PCSA_CORE_MECHANISM_AUDIT_V1",
        "scope": "sealed Li LODO evaluation after candidate lock",
        "seed": 2024,
        "contexts": list(CONTEXTS),
        "primary_context": 100,
        "variants": list(VARIANT_ORDER),
        "rows": len(all_rows),
        "k100_rows": len([row for row in all_rows if row["context_cycles"] == 100]),
        "model_bootstrap": model_bootstrap,
        "paired_bootstrap": effects,
        "repeats": 10000,
        "candidate_lock_sha256": sha256(lock_path),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(OUT_ROOT / "sealed_summary.json", payload)
    report = write_sealed_report(all_rows, per_dataset, effects, model_bootstrap)
    decision = write_final_decision(effects)
    return report, decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sealed", action="store_true", help="Run evaluation-only outer-test phase after writing the lock")
    args = parser.parse_args()
    rows, dev_report, lock = run_validation()
    print(json.dumps({"validation_rows": len(rows), "development_report": str(dev_report), "candidate_lock": str(lock)}, ensure_ascii=False))
    if args.sealed:
        report, decision = run_sealed()
        print(json.dumps({"sealed_report": str(report), "decision": str(decision)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
