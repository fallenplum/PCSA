"""R4 minimality and attribution audit for the PCSA package.

This runner follows PCSA_MINIMALITY_ATTRIBUTION_R4_Codex_Prompt.md.  It keeps
the outer test sealed, reuses the locked strict execution mode, writes a
resumable per-cell status, and stops after the first failed gate.
"""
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

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts" / "run_moirai_battery_adapter_probe.py"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "outputs" / "li_lodo"
MODE_PATH = ROOT / "results" / "pcsa_reproducibility_r2" / "MECHANISM_EXECUTION_MODE_R2.json"
R3_STATUS = ROOT / "results" / "PCSA_POPULATION_PRIOR_STATUS_R3.json"
CONFIG_PATH = ROOT / "configs" / "pcsa_minimality_attribution_r4.json"
LOCK_PATH = ROOT / "configs" / "PCSA_MINIMALITY_ATTRIBUTION_LOCK_R4.json"
PRECHECK_PATH = ROOT / "audit" / "PCSA_MINIMALITY_PRECHECK_R4.md"
OUT_ROOT = ROOT / "results" / "pcsa_minimality_attribution_r4"
STATUS_PATH = ROOT / "results" / "PCSA_MINIMALITY_STATUS_R4.json"
FOLDS = ("CALCE", "MICH")
SEEDS = (42, 2024, 3407)

M1_VARIANTS: dict[str, dict[str, Any]] = {
    "FM-ABS": {
        "adapter_variant": "feature_matched_generic",
        "trajectory_decoder": "anchor_mlp",
        "trajectory_baseline": "none",
        "stage_pooling": "pyramid",
        "phase": "M1",
    },
    "FM-REL-TRUE": {
        "adapter_variant": "feature_matched_generic",
        "trajectory_decoder": "anchor_mlp",
        "trajectory_baseline": "last_soh",
        "stage_pooling": "pyramid",
        "phase": "M1",
    },
    "FM-REL-MEAN": {
        "adapter_variant": "feature_matched_generic",
        "trajectory_decoder": "anchor_mlp",
        "trajectory_baseline": "train_mean",
        "stage_pooling": "pyramid",
        "phase": "M1",
    },
    "FM-DUAL-TRUE": {
        "adapter_variant": "feature_matched_generic",
        "trajectory_decoder": "dual_coordinate",
        "trajectory_baseline": "last_soh",
        "stage_pooling": "pyramid",
        "phase": "M1",
    },
    "FM-DUAL-MEAN": {
        "adapter_variant": "feature_matched_generic",
        "trajectory_decoder": "dual_coordinate",
        "trajectory_baseline": "train_mean",
        "stage_pooling": "pyramid",
        "phase": "M1",
    },
    "NoExplicitODS-DUAL-TRUE": {
        "adapter_variant": "stage_conditioned_pattern",
        "trajectory_decoder": "dual_coordinate",
        "trajectory_baseline": "last_soh",
        "stage_pooling": "pyramid",
        "phase": "M2",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_path(fold: str) -> Path:
    path = FEATURE_ROOT / fold / "_shared" / "seed2024" / "features" / "moirai_features.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def source_hashes() -> dict[str, str]:
    return {
        "probe.py": sha256(PROBE),
        "moirai_adapter_model.py": sha256(ROOT / "src" / "models" / "moirai_battery_adapter" / "model.py"),
        "degradation_queryformer_model.py": sha256(ROOT / "src" / "models" / "degradation_queryformer" / "model.py"),
        "execution_mode": sha256(MODE_PATH),
        "r4_prompt": sha256(ROOT.parent / "PCSA_MINIMALITY_ATTRIBUTION_R4_Codex_Prompt.md"),
    }


def m0_precheck() -> None:
    mode = json.loads(MODE_PATH.read_text(encoding="utf-8"))
    if mode.get("status") != "LOCKED":
        raise RuntimeError("R2 execution mode is not LOCKED")
    if not R3_STATUS.exists():
        raise RuntimeError("R3 status file is missing")
    r3 = json.loads(R3_STATUS.read_text(encoding="utf-8"))
    if r3.get("status") != "P1_COMPLETE_GATE_FAILED":
        raise RuntimeError(f"Unexpected R3 status: {r3.get('status')}")
    mechanism_config = ROOT / "configs" / "mechanism_ablation_v1.json"
    config = json.loads(mechanism_config.read_text(encoding="utf-8"))
    a0 = config.get("A0-FM", {})
    required = {
        "adapter_variant": "feature_matched_generic",
        "trajectory_decoder": "anchor_mlp",
        "trajectory_baseline": "none",
        "hidden_dim": 128,
        "temporal_layers": 2,
        "anchor_count": 128,
    }
    mismatches = {k: (a0.get(k), v) for k, v in required.items() if a0.get(k) != v}
    feature_records = {}
    for fold in FOLDS:
        path = feature_path(fold)
        feature_records[fold] = {"path": str(path), "sha256": sha256(path), "exists": True}
    lock = {
        "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4",
        "status": "LOCKED",
        "outer_test": "sealed",
        "m0_status": "PASS" if not mismatches else "PASS_WITH_LEGACY_CONFIG_DIFFERENCE",
        "legacy_a0_fm_mismatches": mismatches,
        "r2_execution_mode": str(MODE_PATH.relative_to(ROOT)).replace("\\", "/"),
        "r2_execution_mode_sha256": sha256(MODE_PATH),
        "r3_status": r3.get("status"),
        "feature_cache": feature_records,
        "source_hashes": source_hashes(),
        "seed_semantics": "downstream training seed; fixed seed2024 frozen feature cache",
        "selection_metric": "context_100_mape_percent",
        "first_round": {"folds": list(FOLDS), "seeds": list(SEEDS), "fits": 36},
    }
    CONFIG_PATH.write_text(json.dumps({
        "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4",
        "outer_test": "sealed",
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "fixed_optimization": {"epochs": 40, "patience": 15, "batch_size": 512, "learning_rate": 5e-4},
        "fixed_model": {"hidden_dim": 128, "temporal_layers": 2, "anchor_count": 128, "dropout": 0.2},
        "selection_metric": "context_100_mape_percent",
        "variants": M1_VARIANTS,
    }, indent=2), encoding="utf-8")
    LOCK_PATH.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    PRECHECK_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRECHECK_PATH.write_text(
        "# PCSA Minimality Attribution R4 M0 Precheck\n\n"
        f"- status: **{lock['m0_status']}**\n"
        "- R2 strict execution mode: **LOCKED**\n"
        f"- R3 boundary: `{r3.get('status')}`; population-prior expansion remains stopped\n"
        "- outer test: **sealed**\n"
        "- frozen feature cache: seed2024 cache, downstream seeds 42/2024/3407\n"
        f"- first round: {len(FOLDS)} folds x {len(SEEDS)} seeds x {len(M1_VARIANTS)} variants = 36 fits\n"
        "- A0-FM representation path: feature_matched_generic, physical descriptors, generic temporal encoder, anchor MLP, no explicit ODS/pattern state path\n"
        "- all primary comparisons use validation `context_100_mape_percent`; no test labels are read\n\n"
        "The experiment is an attribution audit. It does not authorize new ODS, population-prior, pattern, stage-bin, loss, or architecture searches.\n",
        encoding="utf-8",
    )


def command_for(fold: str, seed: int, variant: str, target: Path, fingerprint: Path) -> list[str]:
    s = M1_VARIANTS[variant]
    cmd = [
        sys.executable, "-u", str(PROBE),
        "--feature-path", str(feature_path(fold)), "--output-root", str(target),
        "--seed", str(seed), "--epochs", "40", "--patience", "15",
        "--batch-size", "512", "--learning-rate", "0.0005",
        "--hidden-dim", "128", "--anchor-count", "128", "--temporal-layers", "2",
        "--dropout", "0.2", "--selection-metric", "context_100_mape_percent",
        "--trajectory-baseline", s["trajectory_baseline"],
        "--adapter-variant", s["adapter_variant"], "--trajectory-decoder", s["trajectory_decoder"],
        "--trajectory-decoder-layers", "2", "--functional-ablation", "none",
        "--pattern-mode", "off", "--state-modulation-scope", "none",
        "--no-state-summary", "--no-state-summary-slot", "--state-mode", "off",
        "--state-summary-mode", "off", "--state-feature-mask", "1,1,1,1,1,1,1,1,1,1,1",
        "--stage-pooling", s["stage_pooling"], "--latent-delta-mode", "both",
        "--first-delta-mode", "true", "--previous-delta-mode", "true",
        "--skip-test", "--deterministic-strict", "--amp", "on",
        "--training-fingerprint-path", str(fingerprint),
    ]
    return cmd


def complete_cell(target: Path, fold: str, seed: int, variant: str) -> bool:
    manifest = target / "run_manifest.json"
    summary = target / "summary.json"
    diagnostic = target / "diagnostic_command.json"
    if not all(p.exists() for p in (manifest, summary, diagnostic)):
        return False
    try:
        m = json.loads(manifest.read_text(encoding="utf-8"))
        d = json.loads(diagnostic.read_text(encoding="utf-8"))
        s = json.loads(summary.read_text(encoding="utf-8"))
        return (
            m.get("status") == "complete"
            and s.get("test_status") == "sealed_not_evaluated"
            and d.get("fold") == fold and d.get("seed") == seed and d.get("variant") == variant
            and d.get("source_hashes") == source_hashes()
            and d.get("prompt") == "PCSA_MINIMALITY_ATTRIBUTION_R4"
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def write_status(status: dict[str, Any]) -> None:
    status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")


def task_list() -> list[tuple[str, int, str]]:
    return [(fold, seed, variant) for fold in FOLDS for variant in M1_VARIANTS for seed in SEEDS]


def run_matrix() -> dict[str, Any]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = task_list()
    pending = []
    reused = 0
    for fold, seed, variant in tasks:
        target = OUT_ROOT / fold / variant / f"seed{seed}"
        target.mkdir(parents=True, exist_ok=True)
        if complete_cell(target, fold, seed, variant):
            reused += 1
            continue
        fingerprint = target / "training_fingerprint.json"
        command = command_for(fold, seed, variant, target, fingerprint)
        record = {
            "prompt": "PCSA_MINIMALITY_ATTRIBUTION_R4",
            "phase": M1_VARIANTS[variant]["phase"], "fold": fold, "seed": seed, "variant": variant,
            "reference": "NoExplicitODS-Ref", "outer_test": "sealed",
            "feature_path": str(feature_path(fold)), "feature_sha256": sha256(feature_path(fold)),
            "source_hashes": source_hashes(), "command": command,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (target / "diagnostic_command.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        pending.append((fold, seed, variant))
    status: dict[str, Any] = {
        "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4", "phase": "M1_M2",
        "total": len(tasks), "completed": 0, "reused": reused, "failed": 0,
        "pending": len(pending), "active": [], "workers": 2, "outer_test": "sealed", "status": "RUNNING",
    }
    write_status(status)
    queue = list(pending)
    active: dict[int, tuple[subprocess.Popen, tuple[str, int, str], Path, Any]] = {}
    workers = 2
    oom_seen = False
    while queue or active:
        while queue and len(active) < workers:
            fold, seed, variant = queue.pop(0)
            target = OUT_ROOT / fold / variant / f"seed{seed}"
            log_path = target / "runner_stdout.log"
            log = log_path.open("w", encoding="utf-8")
            cmd = json.loads((target / "diagnostic_command.json").read_text(encoding="utf-8"))["command"]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = "0"
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            active[proc.pid] = (proc, (fold, seed, variant), target, log)
            status["active"] = [list(item[1]) for item in active.values()]
            write_status(status)
        time.sleep(2)
        for pid, (proc, task, target, log) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del active[pid]
            fold, seed, variant = task
            log_text = (target / "runner_stdout.log").read_text(encoding="utf-8", errors="replace").lower()
            oom = code != 0 and any(x in log_text for x in ("out of memory", "cublas_status_alloc_failed", "cuda error"))
            if oom and not oom_seen:
                oom_seen = True
                workers = 1
                queue.insert(0, task)
                status["workers"] = 1
                status["oom_first_seen"] = list(task)
                (target / "runner_status.json").write_text(json.dumps({"status": "oom_retry_queued", "returncode": code, "oom_detected": True}, indent=2), encoding="utf-8")
            elif code == 0:
                status["completed"] += 1
                (target / "runner_status.json").write_text(json.dumps({"status": "complete", "returncode": 0, "oom_detected": False, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2), encoding="utf-8")
            else:
                status["failed"] += 1
                (target / "runner_status.json").write_text(json.dumps({"status": "failed", "returncode": code, "oom_detected": oom, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2), encoding="utf-8")
                status["status"] = "FAILED"
                status["failure"] = list(task)
                status["active"] = [list(item[1]) for item in active.values()]
                status["pending"] = len(queue)
                write_status(status)
                return status
            status["active"] = [list(item[1]) for item in active.values()]
            status["pending"] = len(queue)
            write_status(status)
    status["status"] = "COMPLETE" if status["failed"] == 0 else "FAILED"
    status["pending"] = 0
    status["active"] = []
    write_status(status)
    return status


def load_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold, seed, variant in task_list():
        target = OUT_ROOT / fold / variant / f"seed{seed}"
        try:
            manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
            summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
            history = list(csv.DictReader((target / "training_history.csv").open(encoding="utf-8-sig")))
            best_epoch = int(summary["best_epoch"])
            best = next(row for row in history if int(row["epoch"]) == best_epoch)
        except (OSError, ValueError, KeyError, StopIteration, json.JSONDecodeError):
            continue
        rows.append({
            "fold": fold, "seed": seed, "variant": variant,
            "val_k100_mape_percent": summary.get("val_k100_mape_percent"),
            "val_mape_percent": summary.get("val_mape_percent"),
            "best_epoch": best_epoch,
            "train_loss_at_best": best.get("train_loss"),
            "coordinate_residual_gate_mean": best.get("val_coordinate_residual_gate_mean"),
            "fusion_residual_abs_mean": best.get("val_fusion_residual_abs_mean"),
            "model_parameters": manifest.get("model_parameters"),
            "trainable_parameters": manifest.get("trainable_model_parameters"),
            "trajectory_baseline": manifest.get("trajectory_baseline"),
            "decoder": manifest.get("trajectory_decoder"),
            "adapter_variant": manifest.get("adapter_variant"),
            "stage_pooling": manifest.get("stage_pooling"),
        })
    return rows


def persistence_rows() -> list[dict[str, Any]]:
    """Compute validation-only SOH_K persistence on future targets only.

    ``context`` is one-based (context=100 means SOH_100 is visible), while
    stored trajectories are zero-based.  The first future target is therefore
    ``target[context]``; including ``target[context - 1]`` scores the visible
    anchor and biases the persistence control downward.
    """
    import numpy as np
    rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        data = np.load(feature_path(fold), allow_pickle=False)
        split = data["split"]
        val_indices = np.flatnonzero(split == "val")
        soh = data["soh_input"].astype(np.float64)
        target = data["soh_trajectory"].astype(np.float64)
        masks = data["trajectory_mask"].astype(bool)
        for seed in SEEDS:
            value_sum = 0.0
            value_count = 0
            k100_sum = 0.0
            k100_count = 0
            for b in val_indices:
                valid = np.flatnonzero(masks[b])
                if len(valid) == 0:
                    continue
                eol = int(valid[-1]) + 1
                for context in range(1, 101):
                    anchor_index = context - 1
                    future_start = context
                    if future_start >= eol:
                        continue
                    pred = soh[b, anchor_index]
                    truth = target[b, future_start:eol]
                    diff = np.abs((pred - truth) * 0.2)
                    denom = np.maximum(truth * 0.2 + 0.8, 0.01)
                    val_sum = float((diff / denom).sum() * 100.0)
                    val_count = int(truth.size)
                    value_sum += val_sum
                    value_count += val_count
                    if context == 100:
                        k100_sum += val_sum
                        k100_count += val_count
            rows.append({"fold": fold, "seed": seed, "variant": "PERSIST-TRUE", "val_k100_mape_percent": k100_sum / max(1, k100_count), "val_mape_percent": value_sum / max(1, value_count)})
    return rows


def write_analysis(run_status: dict[str, Any]) -> dict[str, Any]:
    rows = load_rows()
    persist = persistence_rows()
    all_rows = rows + persist
    if all_rows:
        fields = list(all_rows[0])
        with (OUT_ROOT / "per_cell_k100.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
    by = {(r["fold"], r["seed"], r["variant"]): r for r in all_rows}
    def value(fold: str, seed: int, variant: str) -> float | None:
        row = by.get((fold, seed, variant))
        return None if row is None else row.get("val_k100_mape_percent")
    effects: dict[str, list[dict[str, Any]]] = {"anchor_simple": [], "specific_anchor_simple": [], "specific_anchor_dual": [], "learned_beyond_persistence": [], "dual": [], "remaining": []}
    for fold in FOLDS:
        for seed in SEEDS:
            pairs = {
                "anchor_simple": ("FM-ABS", "FM-REL-TRUE"),
                "specific_anchor_simple": ("FM-REL-MEAN", "FM-REL-TRUE"),
                "specific_anchor_dual": ("FM-DUAL-MEAN", "FM-DUAL-TRUE"),
                "learned_beyond_persistence": ("PERSIST-TRUE", "FM-REL-TRUE"),
                "dual": ("FM-REL-TRUE", "FM-DUAL-TRUE"),
                "remaining": ("FM-DUAL-TRUE", "NoExplicitODS-DUAL-TRUE"),
            }
            for name, (left, right) in pairs.items():
                a, b = value(fold, seed, left), value(fold, seed, right)
                if a is not None and b is not None:
                    effects[name].append({"fold": fold, "seed": seed, "left": left, "right": right, "effect_pp": a - b})
    def summary(name: str) -> dict[str, Any]:
        vals = [x["effect_pp"] for x in effects[name]]
        fold_means = {fold: sum(x["effect_pp"] for x in effects[name] if x["fold"] == fold) / max(1, sum(x["fold"] == fold for x in effects[name])) for fold in FOLDS}
        return {"n": len(vals), "mean_pp": sum(vals) / len(vals) if vals else None, "positive_cells": sum(x > 0 for x in vals), "fold_means": fold_means}
    gate = {
        "A_simple_anchor": summary("anchor_simple"),
        "B_specific_anchor_simple": summary("specific_anchor_simple"),
        "B_specific_anchor_dual": summary("specific_anchor_dual"),
        "C_learned_beyond_persistence": summary("learned_beyond_persistence"),
    }
    gate["A_pass"] = bool(gate["A_simple_anchor"]["mean_pp"] is not None and gate["A_simple_anchor"]["mean_pp"] > 0.10 and gate["A_simple_anchor"]["positive_cells"] >= 5 and all(gate["A_simple_anchor"]["fold_means"][f] > 0 for f in FOLDS))
    gate["B_pass"] = any(bool(gate[k]["mean_pp"] is not None and gate[k]["mean_pp"] > 0.10 and gate[k]["positive_cells"] >= 5) for k in ("B_specific_anchor_simple", "B_specific_anchor_dual"))
    gate["C_pass"] = bool(gate["C_learned_beyond_persistence"]["mean_pp"] is not None and gate["C_learned_beyond_persistence"]["mean_pp"] > 0.10 and all(gate["C_learned_beyond_persistence"]["fold_means"][f] > 0 for f in FOLDS))
    result = {"protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4", "phase": "M1_M2", "status": "COMPLETE" if run_status.get("status") == "COMPLETE" else "INCOMPLETE", "outer_test": "sealed", "persistence_target_indexing": "target[context:eol], context is one-based", "rows": all_rows, "effects": effects, "gate": gate, "source_hashes": source_hashes()}
    (OUT_ROOT / "M1_M2_ANALYSIS.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def write_boundary(analysis: dict[str, Any]) -> None:
    gate = analysis["gate"]
    text = [
        "# PCSA Minimality Attribution R4 Boundary",
        "",
        f"- M1/M2 status: `{analysis['status']}`",
        f"- Gate A simple anchor: `{gate['A_pass']}`",
        f"- Gate B battery-specific anchor: `{gate['B_pass']}`",
        f"- Gate C learned residual beyond persistence: `{gate['C_pass']}`",
        "- M3 minimal anchored model: **NOT_EXECUTED until the prompt gates pass**",
        "- M4/M5/M6 expansion: **NOT_EXECUTED**",
        "- outer test: **sealed**",
        "",
        "This boundary is protocol-driven. It does not convert a failed gate into an architecture claim.",
    ]
    # The final R4 report is regenerated after M3/M4.  Keep this intermediate
    # boundary separate so an M1/M2 refresh cannot overwrite downstream
    # completion evidence with a stale NOT_EXECUTED report.
    (ROOT / "report" / "PCSA_MINIMALITY_M1_M2_BOUNDARY_R4.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    gate = analysis["gate"]
    anchor = [
        "# PCSA Anchor Minimality R4", "",
        "This report is validation-only and keeps the outer test sealed.", "",
        f"- simple anchor Gate A: `{gate['A_pass']}`; summary: `{gate['A_simple_anchor']}`",
        f"- battery-specific anchor Gate B: `{gate['B_pass']}`; simple: `{gate['B_specific_anchor_simple']}`; dual: `{gate['B_specific_anchor_dual']}`",
        f"- learned residual beyond persistence Gate C: `{gate['C_pass']}`; summary: `{gate['C_learned_beyond_persistence']}`",
        "- persistence indexing: `target[context:eol]` with one-based visible context; the visible SOH_K anchor is excluded from future targets.",
        "",
        "Positive effects are defined as left MAPE minus right MAPE; positive values favor the right-hand anchored model.",
    ]
    (ROOT / "report" / "PCSA_ANCHOR_MINIMALITY_R4.md").write_text("\n".join(anchor) + "\n", encoding="utf-8")
    residual = [
        "# PCSA Package Residual R4", "",
        "Sequential descriptive decomposition on CALCE/MICH development validation K=100; outer test sealed.", "",
        f"- G_dual: `{analysis['effects']['dual']}`",
        f"- G_remaining: `{analysis['effects']['remaining']}`",
        "- Explained ratios are only computed when the package denominator is positive and above the prompt threshold; no causal additivity is claimed.",
    ]
    (ROOT / "report" / "PCSA_PACKAGE_RESIDUAL_R4.md").write_text("\n".join(residual) + "\n", encoding="utf-8")
    (ROOT / "report" / "PCSA_MINIMAL_MODEL_M1_M2_BOUNDARY_R4.md").write_text(
        "# PCSA Minimal Model R4\n\nM3 is executed only if the M1/M2 prompt gates pass. Current boundary: NOT_EXECUTED until those gates are evaluated.\n",
        encoding="utf-8",
    )


def main() -> int:
    m0_precheck()
    status = run_matrix()
    analysis = write_analysis(status)
    write_boundary(analysis)
    STATUS_PATH.write_text(json.dumps({**status, "gate": analysis["gate"]}, indent=2), encoding="utf-8")
    print(json.dumps({"status": status.get("status"), "completed": status.get("completed"), "reused": status.get("reused"), "failed": status.get("failed"), "gate": analysis["gate"]}, indent=2))
    return 0 if status.get("status") == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
