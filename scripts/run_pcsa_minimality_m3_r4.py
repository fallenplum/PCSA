"""Resumable executor for PCSA R4 Phase M3 (12 minimal-model fits)."""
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
PROBE = ROOT / "scripts" / "run_pcsa_minimal_model_r4.py"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "outputs" / "li_lodo"
R4_STATUS = ROOT / "results" / "PCSA_MINIMALITY_STATUS_R4.json"
CONFIG = ROOT / "configs" / "pcsa_minimal_model_r4.json"
LOCK = ROOT / "configs" / "PCSA_MINIMAL_MODEL_LOCK_R4.json"
PRECHECK = ROOT / "audit" / "PCSA_MINIMAL_MODEL_PRECHECK_R4.md"
OUT_ROOT = ROOT / "results" / "pcsa_minimal_model_r4"
STATUS = ROOT / "results" / "PCSA_MINIMALITY_M3_STATUS_R4.json"
FOLDS = ("CALCE", "MICH")
SEEDS = (42, 2024, 3407)
VARIANTS = {
    "MINIMAL-ABS": "none",
    "MINIMAL-REL-TRUE": "last_soh",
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
        "minimal_model.py": sha256(ROOT / "src/models/pcsa_minimality_r4/model.py"),
        "probe.py": sha256(PROBE),
        "degradation_queryformer_model.py": sha256(ROOT / "src/models/degradation_queryformer/model.py"),
        "r4_prompt": sha256(ROOT.parent / "PCSA_MINIMALITY_ATTRIBUTION_R4_Codex_Prompt.md"),
    }


def tasks() -> list[tuple[str, int, str]]:
    return [(fold, seed, variant) for fold in FOLDS for variant in VARIANTS for seed in SEEDS]


def write_status(payload: dict[str, Any]) -> None:
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    STATUS.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def m3_precheck() -> None:
    r4 = json.loads(R4_STATUS.read_text(encoding="utf-8"))
    if r4.get("status") != "COMPLETE" or not all(r4.get("gate", {}).get(key) for key in ("A_pass", "B_pass", "C_pass")):
        raise RuntimeError("M3 requires completed R4 M1/M2 with Gates A/B/C passed")
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps({
        "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M3",
        "outer_test": "sealed",
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "variants": VARIANTS,
        "fixed_optimization": {"epochs": 40, "patience": 15, "batch_size": 512, "learning_rate": 5e-4},
        "fixed_model": {"hidden_dim": 128, "temporal_layers": 2, "anchor_count": 128, "dropout": 0.2},
        "selection_metric": "context_100_mape_percent",
        "forbidden_inputs": ["physical_descriptors", "state", "pattern", "stage_pyramid", "latent_delta", "population_prior", "dual_coordinate_gate"],
        "source_hashes": source_hashes(),
    }, indent=2), encoding="utf-8")
    LOCK.write_text(json.dumps({
        "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M3",
        "status": "LOCKED",
        "r4_m1_m2_status": r4,
        "source_hashes": source_hashes(),
        "fits": len(tasks()),
        "outer_test": "sealed",
    }, indent=2), encoding="utf-8")
    PRECHECK.parent.mkdir(parents=True, exist_ok=True)
    PRECHECK.write_text(
        "# PCSA Minimal Model R4 M3 Precheck\n\n"
        "- R4 M1/M2: **COMPLETE**\n"
        "- Gate A/B/C: **PASS**\n"
        "- M3: 2 folds x 3 seeds x 2 variants = 12 fits\n"
        "- outer test: **sealed**\n"
        "- architecture: frozen z_t only + ordinary 2-layer pre-norm Transformer + masked mean + anchor MLP\n"
        "- forbidden inputs: physical descriptors, state, pattern, stage, latent delta, population prior, dual-coordinate gate\n",
        encoding="utf-8",
    )


def command_for(fold: str, seed: int, variant: str, target: Path) -> list[str]:
    return [
        sys.executable, "-u", str(PROBE),
        "--feature-path", str(feature_path(fold)),
        "--output-root", str(target),
        "--seed", str(seed),
        "--trajectory-baseline", VARIANTS[variant],
        "--epochs", "40", "--patience", "15", "--batch-size", "512",
        "--learning-rate", "0.0005", "--hidden-dim", "128", "--anchor-count", "128",
        "--temporal-layers", "2", "--dropout", "0.2",
        "--selection-metric", "context_100_mape_percent",
        "--skip-test", "--deterministic-strict", "--amp", "on",
        "--training-fingerprint-path", str(target / "training_fingerprint.json"),
    ]


def complete_cell(target: Path, fold: str, seed: int, variant: str) -> bool:
    try:
        manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
        diagnostic = json.loads((target / "diagnostic_command.json").read_text(encoding="utf-8"))
        return (
            manifest.get("status") == "complete"
            and summary.get("test_status") == "sealed_not_evaluated"
            and diagnostic.get("fold") == fold
            and diagnostic.get("seed") == seed
            and diagnostic.get("variant") == variant
            and diagnostic.get("source_hashes") == source_hashes()
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def run_matrix() -> dict[str, Any]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[str, int, str]] = []
    reused = 0
    for fold, seed, variant in tasks():
        target = OUT_ROOT / fold / variant / f"seed{seed}"
        target.mkdir(parents=True, exist_ok=True)
        if complete_cell(target, fold, seed, variant):
            reused += 1
            continue
        command = command_for(fold, seed, variant, target)
        (target / "diagnostic_command.json").write_text(json.dumps({
            "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M3",
            "fold": fold, "seed": seed, "variant": variant,
            "feature_path": str(feature_path(fold)),
            "feature_sha256": sha256(feature_path(fold)),
            "source_hashes": source_hashes(),
            "command": command,
            "outer_test": "sealed",
        }, indent=2), encoding="utf-8")
        pending.append((fold, seed, variant))
    status: dict[str, Any] = {
        "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M3",
        "total": len(tasks()), "completed": reused, "reused": reused,
        "failed": 0, "pending": len(pending), "active": [], "workers": 2,
        "outer_test": "sealed", "status": "RUNNING",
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
            log = (target / "runner_stdout.log").open("w", encoding="utf-8")
            command = json.loads((target / "diagnostic_command.json").read_text(encoding="utf-8"))["command"]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = "0"
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            active[proc.pid] = (proc, (fold, seed, variant), target, log)
            status["active"] = [list(item[1]) for item in active.values()]
            status["pending"] = len(queue)
            write_status(status)
        time.sleep(2)
        for pid, (proc, task, target, log) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del active[pid]
            fold, seed, variant = task
            text = (target / "runner_stdout.log").read_text(encoding="utf-8", errors="replace").lower()
            oom = code != 0 and any(token in text for token in ("out of memory", "cublas_status_alloc_failed", "cuda error"))
            if oom and not oom_seen:
                oom_seen = True
                workers = 1
                queue.insert(0, task)
                status["workers"] = 1
                status["oom_first_seen"] = list(task)
                (target / "runner_status.json").write_text(json.dumps({"status": "oom_retry_queued", "returncode": code, "oom_detected": True}, indent=2), encoding="utf-8")
            elif code == 0:
                status["completed"] += 1
                (target / "runner_status.json").write_text(json.dumps({"status": "complete", "returncode": 0, "oom_detected": False}, indent=2), encoding="utf-8")
            else:
                status["failed"] += 1
                status["status"] = "FAILED"
                status["failure"] = list(task)
                status["active"] = [list(item[1]) for item in active.values()]
                status["pending"] = len(queue)
                (target / "runner_status.json").write_text(json.dumps({"status": "failed", "returncode": code, "oom_detected": oom}, indent=2), encoding="utf-8")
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
    for fold, seed, variant in tasks():
        target = OUT_ROOT / fold / variant / f"seed{seed}"
        try:
            summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
            manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        rows.append({
            "fold": fold, "seed": seed, "variant": variant,
            "val_k100_mape_percent": summary.get("val_k100_mape_percent"),
            "val_mape_percent": summary.get("val_mape_percent"),
            "best_epoch": summary.get("best_epoch"),
            "train_loss_at_best": summary.get("train_loss_at_best"),
            "model_parameters": summary.get("model_parameters"),
            "trainable_model_parameters": summary.get("trainable_model_parameters"),
            "trajectory_baseline": summary.get("trajectory_baseline"),
            "anchor_source": summary.get("anchor_source"),
            "minimal_contract": manifest.get("minimal_contract"),
        })
    return rows


def write_analysis() -> dict[str, Any]:
    rows = load_rows()
    with (OUT_ROOT / "m3_per_cell.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key for key in rows[0] if key != "minimal_contract"])
        writer.writeheader()
        writer.writerows([{key: value for key, value in row.items() if key != "minimal_contract"} for row in rows])
    by = {(r["fold"], r["seed"], r["variant"]): r for r in rows}
    effects = []
    for fold in FOLDS:
        for seed in SEEDS:
            left = by.get((fold, seed, "MINIMAL-ABS"))
            right = by.get((fold, seed, "MINIMAL-REL-TRUE"))
            if left and right:
                effects.append({"fold": fold, "seed": seed, "left": "MINIMAL-ABS", "right": "MINIMAL-REL-TRUE", "effect_pp": left["val_k100_mape_percent"] - right["val_k100_mape_percent"]})
    mean_anchor = sum(e["effect_pp"] for e in effects) / max(1, len(effects))
    competitive = []
    try:
        r4_analysis = json.loads((ROOT / "results/pcsa_minimality_attribution_r4/M1_M2_ANALYSIS.json").read_text(encoding="utf-8"))
        m1_rows = {(r["fold"], r["seed"], r["variant"]): r for r in r4_analysis["rows"]}
        for row in rows:
            if row["variant"] != "MINIMAL-REL-TRUE":
                continue
            ref = m1_rows.get((row["fold"], row["seed"], "FM-REL-TRUE"))
            pcsa = m1_rows.get((row["fold"], row["seed"], "NoExplicitODS-DUAL-TRUE"))
            competitive.append({
                "fold": row["fold"], "seed": row["seed"],
                "minimal_rel_minus_fm_rel_pp": row["val_k100_mape_percent"] - ref["val_k100_mape_percent"] if ref else None,
                "minimal_rel_minus_noods_pp": row["val_k100_mape_percent"] - pcsa["val_k100_mape_percent"] if pcsa else None,
            })
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        competitive = []
    analysis = {
        "protocol": "PCSA_MINIMALITY_ATTRIBUTION_R4_M3",
        "status": "COMPLETE" if len(rows) == len(tasks()) else "INCOMPLETE",
        "outer_test": "sealed",
        "rows": rows,
        "minimal_anchor_effect": {"n": len(effects), "mean_pp": mean_anchor, "positive_cells": sum(e["effect_pp"] > 0 for e in effects), "effects": effects},
        "competitive_comparison": competitive,
        "parameter_counts": sorted({(r["variant"], r["model_parameters"], r["trainable_model_parameters"]) for r in rows}),
        "source_hashes": source_hashes(),
    }
    (OUT_ROOT / "M3_ANALYSIS.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    report = [
        "# PCSA Minimal Model R4 M3",
        "",
        "- status: **COMPLETE**",
        "- outer test: **sealed**",
        f"- MINIMAL-ABS -> MINIMAL-REL-TRUE anchor effect: mean `{mean_anchor:.6f} pp`, positive `{sum(e['effect_pp'] > 0 for e in effects)}/{len(effects)}`",
        f"- parameter counts: `{analysis['parameter_counts']}`",
        "- contract: frozen z_t only, ordinary 2-layer pre-norm Transformer, masked mean, anchor MLP; physical/state/pattern/stage/delta/population-prior/dual-gate inputs are excluded.",
        "",
        "## Per-cell K=100 results",
        "",
        "| Fold | Seed | Variant | Val K=100 MAPE (%) | Best epoch |",
        "|---|---:|---|---:|---:|",
    ]
    for row in rows:
        report.append(f"| {row['fold']} | {row['seed']} | {row['variant']} | {row['val_k100_mape_percent']:.6f} | {row['best_epoch']} |")
    report += ["", "The M3 result is a minimal-model development result. It does not open the outer test or by itself establish the 10-fold/M5/M6 conclusions."]
    (ROOT / "report/PCSA_MINIMAL_MODEL_R4.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return analysis


def main() -> int:
    m3_precheck()
    status = run_matrix()
    if status.get("status") == "COMPLETE":
        write_analysis()
    return 0 if status.get("status") == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
