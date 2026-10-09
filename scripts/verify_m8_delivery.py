"""Final stdlib delivery verification for M8 evidence."""
import csv, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path[:0] = [str(ROOT), str(ROOT / "compat"), str(ROOT / "scripts")]
from m8_common import *
from src.models.m8_cross_architecture import VARIANTS


def main():
    cfg=read_json(LOCK); splits=cv_splits(); completion=read_json(OUT/"M8_COMPLETION.json"); replay=read_json(ROOT/"audit/M8_SELECTED_WEIGHT_REPLAY.json")
    assert completion["status"]=="DONE" and completion["formal_fits"]==cfg["formal_fit_budget"]
    assert completion["outer_test"]=="SEALED_NOT_RUN" and replay["status"]=="PASS" and replay["formal_fits"]==cfg["formal_fit_budget"]
    fit_hash=completion["fit_source_sha256"]
    cells=0
    for outer,seed,variant in itertools.product(cfg["cv_folds"],cfg["seeds"],VARIANTS):
        run=run_path(variant,outer,seed); mark=read_json(run/"COMPLETE.json"); man=read_json(run/"run_manifest.json")
        assert mark["status"]==man["status"]=="COMPLETE" and man["outer_test_accessed"] is False
        assert man["source_sha256"]==fit_hash and man["lock_sha256"]==sha(LOCK) and man["lineage"]==splits[outer]["lineage"]
        for name,digest in mark["artifact_sha256"].items(): assert sha(run/name)==digest
        assert sha(run/"selected_model.pt")==mark["selected_checkpoint_sha256"]
        rows=list(csv.DictReader((run/"assessment_per_battery.csv").open(encoding="utf-8")))
        assert len(rows)==splits[outer]["lineage"]["assessment_count"] and len({r["battery_id"] for r in rows})==len(rows)
        cells+=1
    result={"status":"PASS","formal_fits":cells,"source_fit_hash_sha256":fit_hash,"lock_sha256":sha(LOCK),"completion_sha256":sha(OUT/"M8_COMPLETION.json"),"replay_sha256":sha(ROOT/"audit/M8_SELECTED_WEIGHT_REPLAY.json"),"outer_test":"SEALED_NOT_RUN"}
    write_json(ROOT/"audit/M8_DELIVERY_VERIFICATION.json",result); print(result)

if __name__ == "__main__": main()
