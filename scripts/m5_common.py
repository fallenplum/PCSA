"""Immutable M0 data and metrics, M5 provenance and completion contracts."""
import csv
from pathlib import Path
import numpy as np
from m0_common import (FOLDS, SourceDataset, batch_device, code_hashes as m0_hashes,
    load_fold, metric_rows, module_hash, read_json, set_seed, sha, summarize, write_csv, write_json, ids_hash)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m5_local_gating"
LOCK = ROOT / "configs/M5_LOCAL_GATING_LOCK.json"
SOURCES = ("src/models/m5_local_gating/model.py", "src/models/m5_local_gating/__init__.py",
           "scripts/m5_common.py", "scripts/run_m5_local_gating.py", "scripts/audit_m5_local_gating.py",
           "tests/test_m5_local_gating.py", "scripts/audit_m5_initial_states.py",
           "src/models/m4_local_mixing/model.py", "src/models/m4_local_mixing/__init__.py")


def code_hashes():
    return {**m0_hashes(), **{p: sha(ROOT / p) for p in SOURCES}}


def run_path(variant, fold, seed):
    return OUT / "fits" / variant / fold / f"seed{seed}"


def verify(run, weights=True):
    marker, manifest = read_json(run / "COMPLETE.json"), read_json(run / "run_manifest.json")
    assert marker["status"] == manifest["status"] == "COMPLETE"
    assert manifest["source_sha256"] == code_hashes() and manifest["lock_sha256"] == sha(LOCK)
    assert not manifest["outer_test_accessed"] and manifest["scope"] == "development_source_validation"
    assert manifest["lineage"] == read_json(ROOT / "audit/M5_PREFLIGHT.json")["lineage"][manifest["fold"]]
    for p, h in marker["artifacts"].items():
        assert sha(run / p) == h, str(run / p)
    if weights:
        assert sha(run / "selected_model.pt") == marker["selected_checkpoint_sha256"]
    with (run / "validation_per_battery.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(set(r["battery_id"] for r in rows)) == len(rows)
    assert ids_hash(r["battery_id"] for r in rows) == manifest["lineage"]["split_id_hashes"]["val"]
    assert all(r["dataset"] != manifest["fold"] and r["scope"] == manifest["scope"] for r in rows)
    risk = [np.mean([float(r["mape_percent"]) for r in rows if r["dataset"] == d]) for d in sorted(set(r["dataset"] for r in rows))]
    metrics = read_json(run / "validation_metrics.json")
    assert abs(float(np.mean(risk)) - metrics["dataset_macro_mape_percent"]) < 1e-9
    return manifest, metrics, rows
