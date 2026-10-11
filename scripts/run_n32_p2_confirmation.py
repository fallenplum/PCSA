"""Conditional N32 P2 confirmation for the P1-passed C4 hypothesis."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n32_local_cycle_attribution as n32


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("status\nEMPTY\n", encoding="utf-8-sig"); return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields: fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as h: return list(csv.DictReader(h))


def compare(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    a = {(r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == left}
    b = {(r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == right}
    pairs = [{"task": t, "seed": s, "gain_pp": a[(t, s)] - b[(t, s)]} for t, s in sorted(set(a) & set(b))]
    tasks = sorted({p["task"] for p in pairs}); seeds = sorted({p["seed"] for p in pairs})
    task_means = {t: float(np.mean([p["gain_pp"] for p in pairs if p["task"] == t])) for t in tasks}
    seed_means = {str(s): float(np.mean([p["gain_pp"] for p in pairs if p["seed"] == s])) for s in seeds}
    return {"left": left, "right": right, "pair_count": len(pairs), "mean_gain_pp": float(np.mean([p["gain_pp"] for p in pairs])) if pairs else None, "positive_pairs": int(sum(p["gain_pp"] > 0 for p in pairs)), "task_mean_gain_pp": task_means, "positive_task_means": int(sum(v > 0 for v in task_means.values())), "seed_mean_gain_pp": seed_means, "positive_seed_means": int(sum(v > 0 for v in seed_means.values())), "worst_task_gain_pp": float(min(task_means.values())) if task_means else None, "pairs": pairs}


def main() -> int:
    p1_decision_path = n32.OUT / "N32_P1_DECISION.json"
    decision = json.loads(p1_decision_path.read_text(encoding="utf-8"))
    if not bool(decision.get("p2_allowed")) or decision.get("status") != "DELTA_TEMPORAL_P1_PASS":
        write_json(n32.OUT / "P2_NOT_RUN_UPSTREAM_GATE_FAILED.json", {"status": "NOT_RUN_UPSTREAM_GATE_FAILED", "p1_decision": decision})
        return 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cells = ["B0_SADT", "C2_ABS_K5", "C3_DELTA_K1", "C4_DELTA_K5"]
    rows: list[dict[str, Any]] = []
    for cell in cells:
        for task in n32.TASKS:
            for seed in (42, 3407):
                rows.append(n32.train_fit(task, seed, cell, device, None, "P2"))
    p2 = n32.OUT / "P2"; write_csv(p2 / "per_task_seed.csv", rows)
    p1_rows = read_csv(n32.OUT / "P1/per_task_seed.csv")
    combined = [{**r, "seed": int(r["seed"]), "inner_holdout_mape_percent": float(r["inner_holdout_mape_percent"])} for r in p1_rows] + rows
    write_csv(n32.OUT / "per_task_seed.csv", combined)
    comparisons = [compare(combined, "B0_SADT", "C4_DELTA_K5"), compare(combined, "C2_ABS_K5", "C4_DELTA_K5"), compare(combined, "C3_DELTA_K1", "C4_DELTA_K5")]
    main_cmp = comparisons[0]
    c4_pass = (main_cmp["mean_gain_pp"] is not None and main_cmp["mean_gain_pp"] >= 0.08 and main_cmp["positive_pairs"] >= 9 and main_cmp["positive_task_means"] >= 3 and main_cmp["positive_seed_means"] == 3 and main_cmp["worst_task_gain_pp"] >= -0.15)
    controls_pass = all(c["mean_gain_pp"] is not None and c["mean_gain_pp"] >= 0.03 and c["positive_pairs"] >= 9 and c["positive_task_means"] >= 3 for c in comparisons[1:])
    status = "N32_CANDIDATE_READY_FOR_NEW_EXTERNAL_VALIDATION" if c4_pass and controls_pass else "N32_STOP_AFTER_P2"
    p2_decision = {"status": status, "p1_status": decision.get("status"), "new_fits": len(rows), "combined_fits": len(combined), "comparisons": [{k: v for k, v in c.items() if k != "pairs"} for c in comparisons], "main_gate_pass": bool(c4_pass), "necessary_control_gates_pass": bool(controls_pass), "outer_target_accessed": False, "outer_test_run": False}
    write_json(n32.OUT / "N32_P2_DECISION.json", p2_decision)
    write_csv(n32.OUT / "paired_effects.csv", [p for c in comparisons for p in c["pairs"]])
    return 0


if __name__ == "__main__": raise SystemExit(main())
