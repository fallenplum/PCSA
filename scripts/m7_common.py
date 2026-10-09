from pathlib import Path
from m6_common import cv_splits, lineage_snapshot, batch_device, SourceDataset, metric_rows, summarize, read_json, write_json, write_csv, set_seed, sha, module_hash
from src.models.m7_local_mixing_oof import VARIANTS
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/m7_local_mixing_oof"; LOCK=ROOT/"configs/M7_LOCAL_MIXING_OOF_LOCK.json"
SOURCES=("src/models/m7_local_mixing_oof/model.py","src/models/m7_local_mixing_oof/__init__.py","scripts/m7_common.py","scripts/run_m7_local_mixing_oof.py","scripts/audit_m7_local_mixing_oof.py","tests/test_m7_local_mixing_oof.py")
def code_hashes():return {p:sha(ROOT/p) for p in SOURCES}
def run_path(v,o,s):return OUT/"fits"/v/f"cv{o}"/f"seed{s}"
