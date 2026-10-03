from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    status=json.loads((ROOT/"audit/N5_TARGET_EXTRACTION_AUDIT.json").read_text())["status"]
    (ROOT/"results/n5_prototypes/STATUS.json").write_text(json.dumps({"status":"NOT_RUN_PROTOCOL_BOUNDARY","upstream_status":status,"reason":"no complete train trajectories for source-train-only prototype fitting","outer_test_accessed":False},indent=2)+"\n")
if __name__=="__main__": main()
