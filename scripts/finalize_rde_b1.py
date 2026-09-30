"""Finalize the locked B1 matched development screen (P1)."""

from __future__ import annotations

import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEV_ROOT = ROOT / "results/rde_b1_dev"
REPORT = ROOT / "report/RDE_B1_DEV_REPORT.md"
STATUS = DEV_ROOT / "DEV_STATUS.json"
LOCK = ROOT / "configs/RDE_B1_ARCHITECTURE_LOCK.json"
BUNDLED_PROMPT = ROOT / "reports/rde_b1/B1_RDE_Moirai_Anchor_Experiment_Prompt.md"
PROMPT = BUNDLED_PROMPT if BUNDLED_PROMPT.is_file() else ROOT.parent / "B1_RDE_Moirai_Anchor_Experiment_Prompt.md"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_summary(model: str, fold: str) -> dict[str, object]:
    path = DEV_ROOT / model / fold / f"seed{SEED}" / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("test_status") != "sealed_not_evaluated":
        raise RuntimeError(f"Development cell opened test: {path}")
    if payload.get("outer_test") != "sealed":
        raise RuntimeError(f"Development cell is not sealed: {path}")
    return payload


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def main() -> int:
    rows: list[dict[str, object]] = []
    for fold in FOLDS:
        b0 = read_summary("B0", fold)
        b1 = read_summary("B1", fold)
        b0_value = float(b0["val_k100_mape_percent"])
        b1_value = float(b1["val_k100_mape_percent"])
        rows.append(
            {
                "fold": fold,
                "b0_val_context_100_mape_percent": b0_value,
                "b1_val_context_100_mape_percent": b1_value,
                "delta_b0_minus_b1_pp": b0_value - b1_value,
                "b0_seconds": float(b0["seconds"]),
                "b1_seconds": float(b1["seconds"]),
                "b0_epochs": int(b0["total_epochs"]),
                "b1_epochs": int(b1["total_epochs"]),
                "b1_parameters": int(b1["trainable_model_parameters"]),
            }
        )
    deltas = [float(row["delta_b0_minus_b1_pp"]) for row in rows]
    macro_delta = statistics.mean(deltas)
    hard_delta = statistics.mean(
        float(row["delta_b0_minus_b1_pp"]) for row in rows if row["fold"] in {"HUST", "ISU_ILCC"}
    )
    easy_delta = statistics.mean(
        float(row["delta_b0_minus_b1_pp"]) for row in rows if row["fold"] in {"RWTH", "MATR"}
    )
    positive_folds = sum(delta > 0.0 for delta in deltas)
    easy_regressions = {
        str(row["fold"]): float(row["delta_b0_minus_b1_pp"])
        for row in rows
        if row["fold"] in {"RWTH", "MATR"} and float(row["delta_b0_minus_b1_pp"]) < -0.20
    }
    checks = {
        "macro_delta_at_least_0_10_pp": macro_delta >= 0.10,
        "positive_folds_at_least_3_of_4": positive_folds >= 3,
        "hard_delta_at_least_0_10_pp": hard_delta >= 0.10,
        "no_easy_fold_regresses_over_0_20_pp": not easy_regressions,
    }
    passed = all(checks.values())
    status = "PASS" if passed else "UNSUPPORTED"
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    result = {
        "protocol": "B1_RDE_MOIRAI_ANCHOR_V1_P1",
        "status": status,
        "folds": list(FOLDS),
        "seed": SEED,
        "rows": rows,
        "macro_delta_pp": macro_delta,
        "positive_folds": positive_folds,
        "hard_delta_pp": hard_delta,
        "easy_delta_pp": easy_delta,
        "easy_regressions_over_0_20_pp": easy_regressions,
        "checks": checks,
        "b0_total_wall_seconds": sum(float(row["b0_seconds"]) for row in rows),
        "b1_total_wall_seconds": sum(float(row["b1_seconds"]) for row in rows),
        "b0_total_epochs": sum(int(row["b0_epochs"]) for row in rows),
        "b1_total_epochs": sum(int(row["b1_epochs"]) for row in rows),
        "p1_total_wall_seconds": None,
        "p2_total_wall_seconds": None,
        "peak_vram_mb": None,
        "runtime_measurement_note": "Fit and epoch runtimes are measured from cell summaries; the P1 runner did not capture a CUDA peak-memory counter, and P2 was not opened after the failed gate.",
        "b1_trainable_parameters": sorted({int(row["b1_parameters"]) for row in rows}),
        "finalized_at": datetime.now(timezone.utc).isoformat(),
    }
    result["b0_seconds_per_epoch_mean"] = result["b0_total_wall_seconds"] / max(1, result["b0_total_epochs"])
    result["b1_seconds_per_epoch_mean"] = result["b1_total_wall_seconds"] / max(1, result["b1_total_epochs"])
    result["b0_minutes_per_fit_mean"] = result["b0_total_wall_seconds"] / len(FOLDS) / 60.0
    result["b1_minutes_per_fit_mean"] = result["b1_total_wall_seconds"] / len(FOLDS) / 60.0
    run_status_path = DEV_ROOT / "DEV_RUN_STATUS.json"
    if run_status_path.is_file():
        run_status = json.loads(run_status_path.read_text(encoding="utf-8"))
        if run_status.get("started_at") and run_status.get("finished_at"):
            result["p1_total_wall_seconds"] = (
                parse_time(str(run_status["finished_at"]))
                - parse_time(str(run_status["started_at"]))
            ).total_seconds()
    STATUS.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    diagnostics: dict[str, list[float]] = {}
    for fold in FOLDS:
        path = DEV_ROOT / "B1" / fold / f"seed{SEED}" / "diagnostics.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key, value in payload.items():
            diagnostics.setdefault(key, []).append(float(value))
    diagnostic_mean = {key: statistics.mean(values) for key, values in diagnostics.items()}
    result["diagnostic_mean"] = diagnostic_mean
    STATUS.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    if passed:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        lock = {
            "protocol": "B1_RDE_MOIRAI_ANCHOR_V1",
            "status": "ARCHITECTURE_LOCKED",
            "source_prompt_sha256": sha256(PROMPT),
            "p0_audit_sha256": sha256(ROOT / "audit/RDE_B1_STRUCTURAL_AUDIT.json"),
            "p1_status_sha256": sha256(STATUS),
            "folds": list(FOLDS),
            "development_seed": SEED,
            "scales": [1, 5, 20],
            "hidden_dim": 128,
            "scale_attention_dim": 32,
            "temporal_layers": 2,
            "temporal_heads": 4,
            "dropout": 0.2,
            "anchor_count": 128,
            "trainable_parameters": result["b1_trainable_parameters"],
            "selection_metric": "val context_100_mape_percent",
            "outer_test_status": "not_opened_in_P1",
            "locked_at": datetime.now(timezone.utc).isoformat(),
        }
        LOCK.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    elif LOCK.exists():
        LOCK.unlink()

    lines = [
        "# RDE B1 matched development report",
        "",
        f"- status: **{status}**",
        "- protocol: four exact LODO folds (`HUST`, `ISU_ILCC`, `RWTH`, `MATR`), seed `2024`",
        "- outer test: **sealed and not evaluated**",
        "",
        "## Matched validation result",
        "",
        "| Fold | B0 K=100 val MAPE (%) | B1 K=100 val MAPE (%) | B0−B1 (pp) |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['fold']} | {row['b0_val_context_100_mape_percent']:.6f} | "
            f"{row['b1_val_context_100_mape_percent']:.6f} | {row['delta_b0_minus_b1_pp']:+.6f} |"
        )
    lines.extend(
        [
            "",
            f"- macro delta: **{macro_delta:+.6f} pp**",
            f"- positive folds: **{positive_folds}/4**",
            f"- hard-transfer mean (`HUST`, `ISU_ILCC`): **{hard_delta:+.6f} pp**",
            f"- easy-fold mean (`RWTH`, `MATR`): **{easy_delta:+.6f} pp**",
            f"- B0 wall time: **{result['b0_total_wall_seconds'] / 60.0:.2f} min**",
            f"- B1 wall time: **{result['b1_total_wall_seconds'] / 60.0:.2f} min**",
            f"- mean seconds/epoch: **B0 {result['b0_seconds_per_epoch_mean']:.3f}; B1 {result['b1_seconds_per_epoch_mean']:.3f}**",
            f"- mean minutes/fit: **B0 {result['b0_minutes_per_fit_mean']:.2f}; B1 {result['b1_minutes_per_fit_mean']:.2f}**",
            f"- P1 wall time: **{(result['p1_total_wall_seconds'] / 60.0) if result['p1_total_wall_seconds'] is not None else float('nan'):.2f} min**",
            "- P2 wall time: **N/A (P1 gate failed)**",
            "- peak VRAM: **not captured by the P1 runner**",
            f"- B1 trainable parameters: **{result['b1_trainable_parameters']}**",
            "",
            "## Decision checks",
            "",
        ]
    )
    for key, value in checks.items():
        lines.append(f"- {'PASS' if value else 'FAIL'}: `{key}`")
    lines.extend(
        [
            "",
            "## RDE diagnostics (validation batches, fold mean)",
            "",
        ]
    )
    for key, value in sorted(diagnostic_mean.items()):
        lines.append(f"- `{key}`: `{value:.8f}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "B1 is evaluated as a single representation change. The SOH anchor and downstream decoder are inherited from B0.",
            "The P1 gate is deliberately fixed before any outer-test access; a failed gate stops the experiment and forbids scale tuning or module additions.",
            "",
            "### 优势",
            "",
            "- Prefix normalization and relative dynamics are defined from visible tokens only, so the mechanism has a direct leakage audit.",
            "- The added encoder remains below the 0.75M trainable-parameter budget.",
            "",
            "### 劣势（风险）",
            "",
            "- Relative dynamics can remove absolute latent information that is useful for some datasets.",
            "- A four-fold, one-seed screen is a gate, not formal evidence; formal evaluation is allowed only when every fixed threshold passes.",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

