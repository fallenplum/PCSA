"""Prove resume leaves completed cell evidence and selected weights unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/m5_local_gating"
BEFORE=ROOT/"audit/M5_RESUME_BASELINE.json"


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def snapshot():
    assert read(OUT/"M5_COMPLETION.json")["status"]=="DONE"
    markers=list((OUT/"fits").glob("*/*/seed*/COMPLETE.json"))
    assert len(markers)==48
    files={}
    for marker in markers:
        m=read(marker)
        for name in ["COMPLETE.json","selected_model.pt",*m["artifacts"]]:
            p=marker.parent/name
            files[str(p.relative_to(ROOT)).replace("\\","/")]=hashlib.sha256(p.read_bytes()).hexdigest()
    return files


def main(phase):
    now=snapshot()
    if phase=="before":
        BEFORE.write_text(json.dumps({"status":"SNAPSHOT","completed_cells":48,"files":now},indent=2)+"\n")
        print("M5_RESUME_BASELINE_RECORDED")
    else:
        assert now==read(BEFORE)["files"]
        result={"status":"PASS","completed_cells":48,"unchanged_files_including_weights":len(now),
            "training_repeated":False,"comparison":"exact before/after SHA of completed-cell evidence and selected checkpoints"}
        (ROOT/"audit/M5_RESUME_INVARIANCE.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("phase",choices=["before","after"])
    main(parser.parse_args().phase)
