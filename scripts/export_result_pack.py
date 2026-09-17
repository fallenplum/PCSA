from __future__ import annotations

import argparse
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import OUTPUTS, ROOT, SEEDS, git_value, read_json, sha256
from run_li_lodo_matrix import datasets, done, models_for_group


FORBIDDEN_SUFFIXES = {".pt", ".pth", ".safetensors", ".npy", ".npz", ".pkl", ".ckpt"}
COMMON_FILES = ("DONE.json", "run_manifest.json", "VALIDATION_LOCK.json", "TEST_OPENED.json", "runtime.json")


def allowed_cell_files(cell: Path, model: str) -> list[Path]:
    candidates = [cell / name for name in COMMON_FILES]
    if model in models_for_group("baselines"):
        candidates += [
            cell / "test_predictions/per_sample.csv",
            cell / "test_predictions/per_cell.csv",
            cell / "test_predictions/metrics.json",
            cell / "validation_predictions/metrics.json",
            cell / "checkpoints/resource_metrics.json",
        ]
    elif model in {"A0-PM", "Full"}:
        candidates += [
            cell / "head/summary.json",
            cell / "test_predictions/k_slices_per_cell.csv",
            cell / "test_predictions/test_per_cell.csv",
            cell / "test_predictions/summary.json",
        ]
    else:
        candidates += [
            cell / "residual/VALIDATION_LOCK.json",
            cell / "residual/TEST_EVALUATED.json",
            cell / "residual/k_slices_per_cell.csv",
            cell / "residual/test_per_cell.csv",
            cell / "residual/test_per_family.csv",
            cell / "residual/validation_per_cell.csv",
            cell / "residual/validation_per_family.csv",
        ]
    files = [path for path in candidates if path.is_file()]
    for path in files:
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.stat().st_size > 20 * 1024**2:
            raise RuntimeError(f"Forbidden result-pack payload: {path}")
    return files


def build_manifest(stage: str, group: str, allow_partial: bool) -> tuple[dict, list[Path]]:
    models = models_for_group(group)
    cells = [(dataset, model, seed) for dataset in datasets() for model in models for seed in SEEDS]
    complete = [(dataset, model, seed) for dataset, model, seed in cells if done(dataset, model, seed)]
    if len(complete) != len(cells) and not allow_partial:
        raise RuntimeError(f"Refusing incomplete {group} pack: {len(complete)}/{len(cells)} formal cells")
    entries = []
    payload_files = []
    source_commits = set()
    for dataset, model, seed in complete:
        cell = OUTPUTS / stage / dataset / model / f"seed{seed}"
        done_value = read_json(cell / "DONE.json")
        if done_value.get("formal_table_eligible") is not True:
            raise RuntimeError(f"Non-formal cell cannot be exported: {cell}")
        run_manifest = read_json(cell / "run_manifest.json")
        source_commit = run_manifest.get("git_commit")
        if not source_commit:
            raise RuntimeError(f"Missing source commit: {cell}")
        source_commits.add(source_commit)
        for path in allowed_cell_files(cell, model):
            relative = str(path.relative_to(ROOT)).replace("\\", "/")
            entries.append({
                "relative_path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
                "dataset": dataset,
                "model": model,
                "seed": seed,
                "stage": stage,
                "formal_table_eligible": True,
                "source_git_commit": source_commit,
            })
            payload_files.append(path)
    if len(source_commits) > 1:
        raise RuntimeError(f"Result cells use multiple code commits: {sorted(source_commits)}")
    manifest = {
        "schema_version": "result_pack_v1",
        "group": group,
        "stage": stage,
        "expected_cell_count": len(cells),
        "actual_complete_cell_count": len(complete),
        "complete_group": len(complete) == len(cells),
        "allow_partial_backup": allow_partial,
        "partial_pack_formal_finalize_allowed": False if len(complete) != len(cells) else True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_git_commit": next(iter(source_commits), git_value("rev-parse", "HEAD")),
        "entries": entries,
    }
    return manifest, payload_files


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("li_lodo",), default="li_lodo")
    parser.add_argument("--group", choices=("baselines", "paper"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {output}")
    manifest, files = build_manifest(args.stage, args.group, args.allow_partial)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        encoded = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        info = tarfile.TarInfo("RESULT_PACK_MANIFEST.json")
        info.size = len(encoded); info.mtime = 0
        archive.addfile(info, io.BytesIO(encoded))
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)).replace("\\", "/"), recursive=False)
    print(json.dumps({
        "status": "COMPLETE" if manifest["complete_group"] else "PARTIAL-BACKUP-ONLY",
        "archive": str(output), "sha256": sha256(output),
        "group": args.group, "cells": manifest["actual_complete_cell_count"],
        "expected": manifest["expected_cell_count"], "files": len(files),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
