"""Fail-closed audit for the formal Li-ion anchor matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, SEEDS, read_json, sha256, write_json


MODELS = ("BatteryMFormer", "CPTransformer")


def datasets() -> list[str]:
    return [item["dataset"] for item in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "audit/LI_LODO_ANCHOR_AUDIT.json")
    args = parser.parse_args()
    rows = []
    failures = []
    for dataset in datasets():
        for model in MODELS:
            for seed in SEEDS:
                cell = ROOT / "outputs/li_lodo_anchor" / dataset / model / f"seed{seed}"
                done_path = cell / "DONE.json"
                lock_path = cell / "VALIDATION_LOCK.json"
                opened_path = cell / "TEST_OPENED.json"
                metrics_path = cell / "test_predictions/metrics.json"
                artifact = cell / "test_predictions/per_sample.csv"
                passed = (
                    done_path.is_file()
                    and lock_path.is_file()
                    and opened_path.is_file()
                    and metrics_path.is_file()
                    and artifact.is_file()
                )
                detail = {"dataset": dataset, "model": model, "seed": seed, "status": "PASS" if passed else "INCOMPLETE"}
                if done_path.is_file():
                    done = read_json(done_path)
                    detail.update({
                        "done_status": done.get("status"),
                        "formal_table_eligible": done.get("formal_table_eligible"),
                        "target_coordinate": done.get("target_coordinate"),
                        "data_sha256": done.get("data_sha256"),
                        "split_sha256": done.get("split_sha256"),
                        "config_sha256": done.get("config_sha256"),
                        "anchor_protocol_sha256": done.get("anchor_protocol_sha256"),
                    })
                    if done.get("status") != "complete" or done.get("formal_table_eligible") is not True or done.get("target_coordinate") != "anchor":
                        passed = False
                        detail["status"] = "FAIL"
                if lock_path.is_file():
                    lock = read_json(lock_path)
                    detail["validation_test_accessed"] = lock.get("test_accessed")
                    if lock.get("test_accessed") is not False:
                        passed = False
                        detail["status"] = "FAIL"
                if not passed:
                    failures.append(detail)
                rows.append(detail)
    payload = {
        "status": "PASS" if not failures else "INCOMPLETE",
        "protocol": "paper_lodo_anchor_v1",
        "total_cells": len(rows),
        "complete_cells": sum(row["status"] == "PASS" for row in rows),
        "failures": failures,
        "cells": rows,
        "runner": "scripts/run_anchor_baseline_cell.py",
        "matrix": "scripts/run_anchor_baseline_matrix.py",
    }
    write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if failures and not args.allow_incomplete:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
