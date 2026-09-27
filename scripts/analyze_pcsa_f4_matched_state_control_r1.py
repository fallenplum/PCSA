"""Audit the repaired F4 matched-state matrix without opening sealed tests."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "results" / "pcsa_f4_matched_state_control_r1"
STATUS_PATH = OUTPUT_ROOT / "RUN_STATUS.json"
CSV_PATH = OUTPUT_ROOT / "F4_MATRIX.csv"
JSON_PATH = OUTPUT_ROOT / "F4_ANALYSIS.json"
REPORT_PATH = ROOT / "report" / "PCSA_MATCHED_STATE_CONTROL_R1.md"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def source_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def collect_rows() -> list[dict]:
    rows: list[dict] = []
    for summary_path in sorted(OUTPUT_ROOT.glob("*/ */seed*/summary.json")):
        # The glob above is intentionally replaced below; Path.glob does not
        # treat spaces as separators, and this keeps the path logic explicit.
        pass
    for summary_path in sorted(OUTPUT_ROOT.glob("*/*/seed*/summary.json")):
        rel = summary_path.relative_to(OUTPUT_ROOT).parts
        if len(rel) != 4:
            continue
        fold, variant, seed_dir, _ = rel
        manifest_path = summary_path.parent / "run_manifest.json"
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        summary = read_json(summary_path)
        rows.append(
            {
                "fold": fold,
                "variant": variant,
                "seed": int(seed_dir.removeprefix("seed")),
                "status": manifest.get("status"),
                "selection_metric": summary.get("selection_metric"),
                "test_status": summary.get("test_status"),
                "val_k100_mape_percent": summary.get("val_k100_mape_percent"),
                "val_mape_percent": summary.get("val_mape_percent"),
                "best_epoch": summary.get("best_epoch"),
                "total_epochs": summary.get("total_epochs"),
                "model_parameters": manifest.get("model_parameters"),
                "trainable_model_parameters": manifest.get("trainable_model_parameters"),
                "source_hashes": manifest.get("source_hashes", {}),
                "path": str(summary_path.relative_to(ROOT)).replace("\\", "/"),
            }
        )
    return rows


def complete_rows(rows: list[dict]) -> list[dict]:
    return [
        r
        for r in rows
        if r["status"] == "complete"
        and r["selection_metric"] == "context_100_mape_percent"
        and r["test_status"] == "sealed_not_evaluated"
        and isinstance(r["val_k100_mape_percent"], (int, float))
    ]


def paired(rows: list[dict], left: str, right: str) -> list[dict]:
    index = {(r["fold"], r["seed"], r["variant"]): r for r in rows}
    out = []
    for (fold, seed, variant), lrow in index.items():
        if variant != left:
            continue
        rrow = index.get((fold, seed, right))
        if rrow is None:
            continue
        # Positive delta means the left variant has lower MAPE than right.
        out.append(
            {
                "fold": fold,
                "seed": seed,
                "left": left,
                "right": right,
                "left_k100": lrow["val_k100_mape_percent"],
                "right_k100": rrow["val_k100_mape_percent"],
                "delta_right_minus_left": rrow["val_k100_mape_percent"]
                - lrow["val_k100_mape_percent"],
            }
        )
    return out


def main() -> int:
    rows = collect_rows()
    done = complete_rows(rows)
    required = 16
    status = read_json(STATUS_PATH) if STATUS_PATH.is_file() else {}
    mod = paired(done, "T-Mod_NoSum", "M-Mod_NoSum")
    summary = paired(done, "NoMod_T-Sum", "NoMod_M-Sum")
    mod_values = [x["delta_right_minus_left"] for x in mod]
    sum_values = [x["delta_right_minus_left"] for x in summary]
    mod_positive_all = bool(mod_values) and all(x > 0 for x in mod_values)
    mod_mean = statistics.mean(mod_values) if mod_values else None
    analysis = {
        "protocol": "PCSA_MATCHED_STATE_CONTROLS_R1",
        "phase": "F4",
        "run_status": status,
        "rows_found": len(rows),
        "complete_rows": len(done),
        "required_rows": required,
        "matrix_complete": len(done) == required,
        "primary_modulation_comparison": mod,
        "primary_summary_comparison": summary,
        "modulation_delta_mean_mape_pp": mod_mean,
        "summary_delta_mean_mape_pp": statistics.mean(sum_values) if sum_values else None,
        "f5_gate": (
            "PASS_DEVELOPMENT_POSITIVE"
            if mod_positive_all
            else "FAIL_OR_INCONCLUSIVE"
        ),
        "interpretation_rule": "positive delta means the true-state variant has lower validation K100 MAPE than its matched mean-state control",
        "test_status_rule": "all rows must remain sealed_not_evaluated; no outer-test value is used",
        "current_model_sha256": source_hash(ROOT / "src/models/moirai_battery_adapter/model.py"),
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "fold", "variant", "seed", "status", "selection_metric", "test_status",
        "val_k100_mape_percent", "val_mape_percent", "best_epoch", "total_epochs",
        "model_parameters", "trainable_model_parameters", "path",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row.get(k) for k in fields} for row in rows)
    print(json.dumps(analysis, ensure_ascii=False, indent=2))
    return 0 if analysis["matrix_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
