"""Resumable executor for PCSA R4 Phase M4 (10-fold development)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FULL_PROBE = ROOT / "scripts" / "run_moirai_battery_adapter_probe.py"
MINIMAL_PROBE = ROOT / "scripts" / "run_pcsa_minimal_model_r4.py"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "outputs" / "li_lodo"
R4_STATUS = ROOT / "results" / "PCSA_MINIMALITY_STATUS_R4.json"
M3_STATUS = ROOT / "results" / "PCSA_MINIMALITY_M3_STATUS_R4.json"
M3_ANALYSIS = ROOT / "results" / "pcsa_minimal_model_r4" / "M3_ANALYSIS.json"
CONFIG = ROOT / "configs" / "pcsa_minimality_m4_r4.json"
LOCK = ROOT / "configs" / "PCSA_MINIMALITY_M4_LOCK_R4.json"
PRECHECK = ROOT / "audit" / "PCSA_MINIMALITY_M4_PRECHECK_R4.md"
OUT_ROOT = ROOT / "results" / "pcsa_minimality_m4_r4"
STATUS = ROOT / "results" / "PCSA_MINIMALITY_M4_STATUS_R4.json"
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEED = 2024
FULL_VARIANTS = {
    "FM-ABS": ("none", "feature_matched_generic", "anchor_mlp", "pyramid"),
    "FM-REL-TRUE": ("last_soh", "feature_matched_generic", "anchor_mlp", "pyramid"),
    "FM-DUAL-TRUE": ("last_soh", "feature_matched_generic", "dual_coordinate", "pyramid"),
    "NoExplicitODS-DUAL-TRUE": ("last_soh", "stage_conditioned_pattern", "dual_coordinate", "pyramid"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_path(fold: str) -> Path:
    path = FEATURE_ROOT / fold / "_shared" / "seed2024" / "features" / "moirai_features.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def source_hashes() -> dict[str, str]:
    return {
        "full_probe.py": sha256(FULL_PROBE),
        "minimal_probe.py": sha256(MINIMAL_PROBE),
        "minimal_model.py": sha256(ROOT / "src/models/pcsa_minimality_r4/model.py"),
        "degradation_queryformer_model.py": sha256(ROOT / "src/models/degradation_queryformer/model.py"),
        "r4_prompt": sha256(ROOT.parent / "PCSA_MINIMALITY_ATTRIBUTION_R4_Codex_Prompt.md"),
    }


def write_status(payload: dict[str, Any]) -> None:
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    STATUS.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def decide_variants() -> tuple[dict[str, str], dict[str, Any]]:
    if not M3_STATUS.exists() or not M3_ANALYSIS.exists():
        raise RuntimeError("M4 requires completed M3 artifacts")
    m3_status = json.loads(M3_STATUS.read_text(encoding="utf-8"))
    m3_analysis = json.loads(M3_ANALYSIS.read_text(encoding="utf-8"))
    if m3_status.get("status") != "COMPLETE" or m3_analysis.get("status") != "COMPLETE":
        raise RuntimeError("M3 is not complete")
    # The prompt says to include MINIMAL-REL-TRUE when it is competitive.
    # Use a pre-registered development comparison: no more than 0.20 pp worse
    # than FM-REL-TRUE on the six M3/R4 matched development cells.
    r4 = json.loads((ROOT / "results/pcsa_minimality_attribution_r4/M1_M2_ANALYSIS.json").read_text(encoding="utf-8"))
    r4_by = {(r["fold"], r["seed"], r["variant"]): r for r in r4["rows"]}
    m3_by = {(r["fold"], r["seed"], r["variant"]): r for r in m3_analysis["rows"]}
    gaps = []
    for fold in ("CALCE", "MICH"):
        for seed in (42, 2024, 3407):
            minimal = m3_by.get((fold, seed, "MINIMAL-REL-TRUE"))
            reference = r4_by.get((fold, seed, "FM-REL-TRUE"))
            if minimal and reference:
                gaps.append(minimal["val_k100_mape_percent"] - reference["val_k100_mape_percent"])
    mean_gap = sum(gaps) / max(1, len(gaps))
    include_minimal = bool(gaps) and mean_gap <= 0.20
    variants = dict(FULL_VARIANTS)
    if include_minimal:
        variants["MINIMAL-REL-TRUE"] = ("last_soh", "minimal", "anchor_mlp", "mean")
    return variants, {"m3_reference_gaps_pp": gaps, "m3_mean_gap_pp": mean_gap, "minimal_included": include_minimal}


def tasks(variants: dict[str, tuple[str, str, str, str]]) -> list[tuple[str, str]]:
    return [(fold, variant) for fold in FOLDS for variant in variants]


def persistence_metrics(fold: str) -> dict[str, float]:
    """Compute SOH_K persistence on future targets only.

    ``context`` is one-based (context=100 means SOH_100 is visible), while
    the stored arrays are zero-based.  The first future target is therefore
    ``target[context]``; using ``context - 1`` would score the observed
    anchor itself and make persistence look artificially better.
    """
    data = np.load(feature_path(fold), allow_pickle=False)
    split = data["split"]
    val_indices = np.flatnonzero(split == "val")
    soh = data["soh_input"].astype(np.float64)
    target = data["soh_trajectory"].astype(np.float64)
    masks = data["trajectory_mask"].astype(bool)
    total_sum = total_count = k100_sum = k100_count = 0.0
    for battery in val_indices:
        valid = np.flatnonzero(masks[battery])
        if len(valid) == 0:
            continue
        eol = int(valid[-1]) + 1
        for context in range(1, 101):
            anchor_index = context - 1
            future_start = context
            if future_start >= eol:
                continue
            prediction = soh[battery, anchor_index]
            truth = target[battery, future_start:eol]
            diff = np.abs((prediction - truth) * 0.2)
            denom = np.maximum(truth * 0.2 + 0.8, 0.01)
            value_sum = float((diff / denom).sum() * 100.0)
            total_sum += value_sum
            total_count += truth.size
            if context == 100:
                k100_sum += value_sum
                k100_count += truth.size
    return {"val_mape_percent": total_sum / max(1.0, total_count), "val_k100_mape_percent": k100_sum / max(1.0, k100_count)}


def command_for(fold: str, variant: str, target: Path, variants: dict[str, tuple[str, str, str, str]]) -> list[str]:
    baseline, adapter, decoder, pooling = variants[variant]
    if adapter == "minimal":
        return [
            sys.executable, "-u", str(MINIMAL_PROBE), "--feature-path", str(feature_path(fold)),
            "--output-root", str(target), "--seed", str(SEED), "--trajectory-baseline", baseline,
            "--epochs", "40", "--patience", "15", "--batch-size", "512", "--learning-rate", "0.0005",
            "--hidden-dim", "128", "--anchor-count", "128", "--temporal-layers", "2", "--dropout", "0.2",
            "--selection-metric", "context_100_mape_percent", "--skip-test", "--deterministic-strict", "--amp", "on",
            "--training-fingerprint-path", str(target / "training_fingerprint.json"),
        ]
    return [
        sys.executable, "-u", str(FULL_PROBE), "--feature-path", str(feature_path(fold)),
        "--output-root", str(target), "--seed", str(SEED), "--epochs", "40", "--patience", "15",
        "--batch-size", "512", "--learning-rate", "0.0005", "--hidden-dim", "128", "--anchor-count", "128",
        "--temporal-layers", "2", "--dropout", "0.2", "--selection-metric", "context_100_mape_percent",
        "--trajectory-baseline", baseline, "--adapter-variant", adapter, "--trajectory-decoder", decoder,
        "--trajectory-decoder-layers", "2", "--functional-ablation", "none", "--pattern-mode", "off",
        "--state-modulation-scope", "none", "--no-state-summary", "--no-state-summary-slot", "--state-mode", "off",
        "--state-summary-mode", "off", "--state-feature-mask", "1,1,1,1,1,1,1,1,1,1,1",
        "--stage-pooling", pooling, "--latent-delta-mode", "both", "--first-delta-mode", "true", "--previous-delta-mode", "true",
        "--skip-test", "--deterministic-strict", "--amp", "on", "--training-fingerprint-path", str(target / "training_fingerprint.json"),
    ]


def complete_cell(target: Path, fold: str, variant: str, variants: dict[str, tuple[str, str, str, str]]) -> bool:
    if variant == "PERSIST-TRUE":
        try:
            summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
            return (
                summary.get("test_status") == "sealed_not_evaluated"
                and summary.get("persistence_target_indexing")
                == "target[context:eol], context is one-based"
            )
        except (OSError, ValueError, json.JSONDecodeError):
            return False
    try:
        manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
        diagnostic = json.loads((target / "diagnostic_command.json").read_text(encoding="utf-8"))
        return manifest.get("status") == "complete" and summary.get("test_status") == "sealed_not_evaluated" and diagnostic.get("fold") == fold and diagnostic.get("variant") == variant and diagnostic.get("source_hashes") == source_hashes()
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def write_persistence_cell(fold: str, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    metrics = persistence_metrics(fold)
    manifest = {"status": "complete", "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M4", "fold": fold, "variant": "PERSIST-TRUE", "seed": SEED, "outer_test": "sealed", "feature_path": str(feature_path(fold)), "feature_sha256": sha256(feature_path(fold)), "val_only": True, "model_parameters": 0, "trainable_model_parameters": 0, "trajectory_baseline": "last_soh", "anchor_source": "current_visible_soh", "persistence_target_indexing": "target[context:eol], context is one-based"}
    summary = {"model": "persistence_current_soh", "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M4", "seed": SEED, "best_epoch": 0, "val_mape_percent": metrics["val_mape_percent"], "val_k100_mape_percent": metrics["val_k100_mape_percent"], "test_status": "sealed_not_evaluated", "outer_test": "sealed", "trajectory_baseline": "last_soh", "anchor_source": "current_visible_soh", "model_parameters": 0, "trainable_model_parameters": 0, "persistence_target_indexing": "target[context:eol], context is one-based"}
    (target / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (target / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (target / "runner_status.json").write_text(json.dumps({"status": "complete", "returncode": 0, "oom_detected": False}, indent=2), encoding="utf-8")


def m4_precheck() -> tuple[dict[str, tuple[str, str, str, str]], dict[str, Any]]:
    r4 = json.loads(R4_STATUS.read_text(encoding="utf-8"))
    if r4.get("status") != "COMPLETE" or not r4.get("gate", {}).get("A_pass"):
        raise RuntimeError("M4 requires completed R4 with Gate A passed")
    variants, decision = decide_variants()
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps({"protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M4", "folds": list(FOLDS), "seed": SEED, "variants": variants, "persistence": "validation_only", "outer_test": "sealed", "decision": decision, "source_hashes": source_hashes()}, indent=2), encoding="utf-8")
    LOCK.write_text(json.dumps({"protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M4", "status": "LOCKED", "source_hashes": source_hashes(), "variants": list(variants) + ["PERSIST-TRUE"], "folds": list(FOLDS), "seed": SEED, "decision": decision, "outer_test": "sealed"}, indent=2), encoding="utf-8")
    PRECHECK.parent.mkdir(parents=True, exist_ok=True)
    PRECHECK.write_text("# PCSA Minimality Attribution R4 M4 Precheck\n\n" + f"- folds: {', '.join(FOLDS)}\n- seed: {SEED}\n- trained variants: {', '.join(variants)}\n- PERSIST-TRUE: validation-only, no training\n- outer test: **sealed**\n- MINIMAL-REL-TRUE included: **{decision['minimal_included']}**; M3 mean gap `{decision['m3_mean_gap_pp']:.6f} pp`\n", encoding="utf-8")
    return variants, decision


def run_matrix(variants: dict[str, tuple[str, str, str, str]]) -> dict[str, Any]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_tasks = tasks(variants) + [(fold, "PERSIST-TRUE") for fold in FOLDS]
    pending: list[tuple[str, str]] = []
    reused = 0
    for fold, variant in all_tasks:
        target = OUT_ROOT / fold / variant / f"seed{SEED}"
        if variant == "PERSIST-TRUE":
            if complete_cell(target, fold, variant, variants):
                reused += 1
            else:
                write_persistence_cell(fold, target)
                reused += 1
            continue
        target.mkdir(parents=True, exist_ok=True)
        if complete_cell(target, fold, variant, variants):
            reused += 1
            continue
        command = command_for(fold, variant, target, variants)
        (target / "diagnostic_command.json").write_text(json.dumps({"protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M4", "fold": fold, "seed": SEED, "variant": variant, "source_hashes": source_hashes(), "command": command, "outer_test": "sealed"}, indent=2), encoding="utf-8")
        pending.append((fold, variant))
    status: dict[str, Any] = {"protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M4", "total": len(all_tasks), "completed": reused, "reused": reused, "failed": 0, "pending": len(pending), "active": [], "workers": 2, "outer_test": "sealed", "status": "RUNNING"}
    write_status(status)
    queue = list(pending)
    active: dict[int, tuple[subprocess.Popen, tuple[str, str], Path, Any]] = {}
    workers = 2
    oom_seen = False
    while queue or active:
        while queue and len(active) < workers:
            fold, variant = queue.pop(0)
            target = OUT_ROOT / fold / variant / f"seed{SEED}"
            log = (target / "runner_stdout.log").open("w", encoding="utf-8")
            command = json.loads((target / "diagnostic_command.json").read_text(encoding="utf-8"))["command"]
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = "0"; env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            active[proc.pid] = (proc, (fold, variant), target, log)
            status["active"] = [list(item[1]) for item in active.values()]; status["pending"] = len(queue); write_status(status)
        time.sleep(2)
        for pid, (proc, task, target, log) in list(active.items()):
            code = proc.poll()
            if code is None: continue
            log.close(); del active[pid]
            fold, variant = task
            text = (target / "runner_stdout.log").read_text(encoding="utf-8", errors="replace").lower()
            oom = code != 0 and any(token in text for token in ("out of memory", "cublas_status_alloc_failed", "cuda error"))
            if oom and not oom_seen:
                oom_seen = True; workers = 1; queue.insert(0, task); status["workers"] = 1; status["oom_first_seen"] = list(task)
                (target / "runner_status.json").write_text(json.dumps({"status": "oom_retry_queued", "returncode": code, "oom_detected": True}, indent=2), encoding="utf-8")
            elif code == 0:
                status["completed"] += 1; (target / "runner_status.json").write_text(json.dumps({"status": "complete", "returncode": 0, "oom_detected": False}, indent=2), encoding="utf-8")
            else:
                status["failed"] += 1; status["status"] = "FAILED"; status["failure"] = list(task); status["active"] = [list(item[1]) for item in active.values()]; status["pending"] = len(queue); (target / "runner_status.json").write_text(json.dumps({"status": "failed", "returncode": code, "oom_detected": oom}, indent=2), encoding="utf-8"); write_status(status); return status
            status["active"] = [list(item[1]) for item in active.values()]; status["pending"] = len(queue); write_status(status)
    status["status"] = "COMPLETE" if status["failed"] == 0 else "FAILED"; status["pending"] = 0; status["active"] = []; write_status(status); return status


def load_rows(variants: dict[str, tuple[str, str, str, str]]) -> list[dict[str, Any]]:
    rows = []
    for fold, variant in [(fold, v) for fold in FOLDS for v in list(variants) + ["PERSIST-TRUE"]]:
        target = OUT_ROOT / fold / variant / f"seed{SEED}"
        try:
            summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
            manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        rows.append({"fold": fold, "seed": SEED, "variant": variant, "val_k100_mape_percent": summary.get("val_k100_mape_percent"), "val_mape_percent": summary.get("val_mape_percent"), "best_epoch": summary.get("best_epoch"), "model_parameters": manifest.get("model_parameters"), "trainable_model_parameters": manifest.get("trainable_model_parameters")})
    return rows


def write_analysis(variants: dict[str, tuple[str, str, str, str]], decision: dict[str, Any]) -> dict[str, Any]:
    rows = load_rows(variants)
    with (OUT_ROOT / "m4_per_fold.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = list(rows[0]); writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    by = {(r["fold"], r["variant"]): r for r in rows}
    def effects(left: str, right: str) -> list[dict[str, Any]]:
        return [{"fold": fold, "left": left, "right": right, "effect_pp": by[(fold, left)]["val_k100_mape_percent"] - by[(fold, right)]["val_k100_mape_percent"]} for fold in FOLDS if (fold, left) in by and (fold, right) in by]
    anchor = effects("FM-ABS", "FM-REL-TRUE")
    dual = effects("FM-REL-TRUE", "FM-DUAL-TRUE")
    remaining = effects("FM-DUAL-TRUE", "NoExplicitODS-DUAL-TRUE")
    persistence = effects("PERSIST-TRUE", "FM-REL-TRUE")
    macro = lambda values: sum(x["effect_pp"] for x in values) / max(1, len(values))
    by = {(row["fold"], row["variant"]): row for row in rows}

    def absolute_summary(variant: str) -> dict[str, Any]:
        values = [by[(fold, variant)] for fold in FOLDS if (fold, variant) in by]
        parameter_pairs = sorted({
            (row.get("model_parameters"), row.get("trainable_model_parameters"))
            for row in values
        })
        return {
            "variant": variant,
            "n_folds": len(values),
            "macro_absolute_mape_pp": sum(row["val_k100_mape_percent"] for row in values) / max(1, len(values)),
            "parameter_pairs_total_trainable": [
                {"model_parameters": total, "trainable_model_parameters": trainable}
                for total, trainable in parameter_pairs
            ],
            "per_fold": [
                {
                    "fold": row["fold"],
                    "absolute_mape_pp": row["val_k100_mape_percent"],
                    "model_parameters": row.get("model_parameters"),
                    "trainable_model_parameters": row.get("trainable_model_parameters"),
                }
                for row in values
            ],
        }

    def minimal_comparison(reference: str) -> dict[str, Any]:
        per_fold = []
        for fold in FOLDS:
            minimal = by.get((fold, "MINIMAL-REL-TRUE"))
            reference_row = by.get((fold, reference))
            if minimal is None or reference_row is None:
                continue
            per_fold.append({
                "fold": fold,
                "minimal_absolute_mape_pp": minimal["val_k100_mape_percent"],
                "reference_absolute_mape_pp": reference_row["val_k100_mape_percent"],
                "gain_pp": reference_row["val_k100_mape_percent"] - minimal["val_k100_mape_percent"],
                "minimal_model_parameters": minimal.get("model_parameters"),
                "minimal_trainable_model_parameters": minimal.get("trainable_model_parameters"),
                "reference_model_parameters": reference_row.get("model_parameters"),
                "reference_trainable_model_parameters": reference_row.get("trainable_model_parameters"),
            })
        return {
            "minimal_variant": "MINIMAL-REL-TRUE",
            "reference_variant": reference,
            "gain_definition": "reference_absolute_mape_minus_minimal_absolute_mape; positive means MINIMAL wins",
            "n_folds": len(per_fold),
            "macro_minimal_absolute_mape_pp": sum(row["minimal_absolute_mape_pp"] for row in per_fold) / max(1, len(per_fold)),
            "macro_reference_absolute_mape_pp": sum(row["reference_absolute_mape_pp"] for row in per_fold) / max(1, len(per_fold)),
            "macro_gain_pp": sum(row["gain_pp"] for row in per_fold) / max(1, len(per_fold)),
            "minimal_wins": sum(row["gain_pp"] > 0 for row in per_fold),
            "per_fold": per_fold,
        }

    minimal_comparisons = {
        "MINIMAL-REL-TRUE_vs_FM-REL-TRUE": minimal_comparison("FM-REL-TRUE"),
        "MINIMAL-REL-TRUE_vs_FM-DUAL-TRUE": minimal_comparison("FM-DUAL-TRUE"),
        "MINIMAL-REL-TRUE_vs_NoExplicitODS-DUAL-TRUE": minimal_comparison("NoExplicitODS-DUAL-TRUE"),
    }
    absolute_mape = {
        variant: absolute_summary(variant)
        for variant in (*variants.keys(), "PERSIST-TRUE")
    }
    analysis = {
        "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M4",
        "status": "COMPLETE" if len(rows) == len(FOLDS) * (len(variants) + 1) else "INCOMPLETE",
        "outer_test": "sealed",
        "persistence_target_indexing": "target[context:eol], context is one-based",
        "decision": decision,
        "rows": rows,
        "effects": {"anchor_simple": anchor, "dual": dual, "remaining": remaining, "persistence_gap": persistence},
        "absolute_mape": absolute_mape,
        "minimal_comparisons": minimal_comparisons,
        "gates": {
            "anchor_main": {"positive_folds": sum(x["effect_pp"] > 0 for x in anchor), "n": len(anchor), "macro_pp": macro(anchor), "pass": sum(x["effect_pp"] > 0 for x in anchor) >= 7 and macro(anchor) > 0.10},
            "residual_package": {"positive_folds": sum(x["effect_pp"] > 0 for x in remaining), "n": len(remaining), "macro_pp": macro(remaining), "pass": sum(x["effect_pp"] > 0 for x in remaining) >= 7 and macro(remaining) > 0.10},
        },
        "source_hashes": source_hashes(),
    }
    (OUT_ROOT / "M4_ANALYSIS.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    report = ["# PCSA Minimality Attribution R4 M4", "", "- status: **COMPLETE**", "- outer test: **sealed**", "- persistence target: `target[context:eol]` with one-based visible context", f"- anchor-main: `{analysis['gates']['anchor_main']}`", f"- residual-package: `{analysis['gates']['residual_package']}`", "", "## Existing decomposition", "", "| Fold | Anchor simple | Dual | Remaining | Persistence gap |", "|---|---:|---:|---:|---:|"]
    maps = [{x["fold"]: x["effect_pp"] for x in values} for values in (anchor, dual, remaining, persistence)]
    for fold in FOLDS:
        report.append(f"| {fold} | {maps[0].get(fold, float('nan')):.6f} | {maps[1].get(fold, float('nan')):.6f} | {maps[2].get(fold, float('nan')):.6f} | {maps[3].get(fold, float('nan')):.6f} |")
    report += ["", "Positive effects are left MAPE minus right MAPE; outer-test labels remain sealed.", "", "## Minimal model versus full variants", "", "Gain is reference absolute MAPE minus MINIMAL-REL-TRUE absolute MAPE; positive values mean the minimal model wins.", "", "| Comparison | Minimal macro MAPE | Reference macro MAPE | Gain (pp) | Minimal wins | Minimal params (total/trainable) | Reference params (total/trainable) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for comparison in minimal_comparisons.values():
        minimal_params = comparison["per_fold"][0]["minimal_model_parameters"] if comparison["per_fold"] else None
        minimal_trainable = comparison["per_fold"][0]["minimal_trainable_model_parameters"] if comparison["per_fold"] else None
        reference_params = comparison["per_fold"][0]["reference_model_parameters"] if comparison["per_fold"] else None
        reference_trainable = comparison["per_fold"][0]["reference_trainable_model_parameters"] if comparison["per_fold"] else None
        report.append(f"| MINIMAL-REL-TRUE vs {comparison['reference_variant']} | {comparison['macro_minimal_absolute_mape_pp']:.6f} | {comparison['macro_reference_absolute_mape_pp']:.6f} | {comparison['macro_gain_pp']:.6f} | {comparison['minimal_wins']}/{comparison['n_folds']} | {minimal_params}/{minimal_trainable} | {reference_params}/{reference_trainable} |")
    report += ["", "### Per-fold absolute MAPE and parameter counts", "", "| Fold | MINIMAL MAPE (P/T) | FM-REL MAPE (P/T) | Gain | FM-DUAL MAPE (P/T) | Gain | NoExplicitODS-DUAL MAPE (P/T) | Gain |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fold in FOLDS:
        values = []
        for variant in ("MINIMAL-REL-TRUE", "FM-REL-TRUE", "FM-DUAL-TRUE", "NoExplicitODS-DUAL-TRUE"):
            row = by.get((fold, variant), {})
            values.append(f"{row.get('val_k100_mape_percent', float('nan')):.6f} ({row.get('model_parameters', 'NA')}/{row.get('trainable_model_parameters', 'NA')})")
        gains = [minimal_comparisons[key]["per_fold"] for key in minimal_comparisons]
        gain_by_reference = [{row["fold"]: row["gain_pp"] for row in rows_for_comparison}.get(fold, float('nan')) for rows_for_comparison in gains]
        report.append(f"| {fold} | {values[0]} | {values[1]} | {gain_by_reference[0]:.6f} | {values[2]} | {gain_by_reference[1]:.6f} | {values[3]} | {gain_by_reference[2]:.6f} |")
    report += ["", "P/T denotes total model parameters / trainable parameters. All absolute MAPE values are validation K=100 values; outer-test labels remain sealed."]
    (ROOT / "report/PCSA_MINIMALITY_M4_R4.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return analysis


def main() -> int:
    variants, decision = m4_precheck()
    status = run_matrix(variants)
    if status.get("status") == "COMPLETE":
        analysis = write_analysis(variants, decision)
        return 0 if analysis.get("status") == "COMPLETE" else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
