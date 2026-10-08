"""M1 locked evidence helpers. Data/evaluator are immutable M0 dependencies."""
import csv
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from m0_common import (FOLDS, SourceDataset, batch_device, code_hashes as m0_hashes, load_fold,
    metric_rows, module_hash, read_json, set_seed, sha, summarize, write_csv, write_json)
OUT=ROOT/"results/m1_selective_state_audit"
LOCK=ROOT/"configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json"
SOURCES=("src/models/m1_state_audit/model.py","src/models/m1_state_audit/__init__.py",
    "scripts/m1_common.py","scripts/run_m1_state_audit.py","scripts/audit_m1_state_audit.py","tests/test_m1_state_audit.py")


def code_hashes(): return {**m0_hashes(),**{p:sha(ROOT/p) for p in SOURCES}}
def run_path(stage,variant,fold,seed): return OUT/stage/variant/fold/f"seed{seed}"
def verify(run):
    marker=read_json(run/"COMPLETE.json"); manifest=read_json(run/"run_manifest.json")
    assert marker["status"]==manifest["status"]=="COMPLETE"
    assert not manifest["outer_test_accessed"] and manifest["scope"]=="development_source_validation"
    assert manifest["source_sha256"]==code_hashes() and manifest["lock_sha256"]==sha(LOCK)
    for p,h in marker["artifacts"].items(): assert sha(run/p)==h,f"artifact hash mismatch: {run/p}"
    assert sha(run/"selected_model.pt")==marker["selected_checkpoint_sha256"]
    p0=read_json(ROOT/"audit/M1_PREFLIGHT.json")
    assert manifest["lineage"]==p0["lineage"][manifest["fold"]]
    with (run/"validation_per_battery.csv").open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    assert len({r["battery_id"] for r in rows})==len(rows)
    from m0_common import ids_hash
    assert ids_hash(r["battery_id"] for r in rows)==manifest["lineage"]["split_id_hashes"]["val"]
    assert all(r["dataset"]!=manifest["fold"] and r["scope"]==manifest["scope"] for r in rows)
    risk=[np.mean([float(r["mape_percent"]) for r in rows if r["dataset"]==d]) for d in sorted({r["dataset"] for r in rows})]
    metrics=read_json(run/"validation_metrics.json")
    assert abs(np.mean(risk)-metrics["dataset_macro_mape_percent"])<1e-9
    return manifest,metrics
