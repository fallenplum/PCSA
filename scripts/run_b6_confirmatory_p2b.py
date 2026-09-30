"""B6 P2B entrypoint with the prompt stop rule enforced."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main() -> int:
    p = ROOT / "results/B6_FINAL_SUMMARY.json"
    status = json.loads(p.read_text(encoding="utf8")).get("p2_status", "MISSING_P2") if p.is_file() else "MISSING_P2"
    payload = {"protocol":"B6_DSAD_V1_P2B","status":"NOT_RUN_P2_STOP","reason":f"P2 status={status}; prompt forbids P2B unless P2 PASS","outer_test":"sealed_not_evaluated"}
    out=ROOT/"results/b6_confirmatory_dev"; out.mkdir(parents=True,exist_ok=True); (out/"P2B_STATUS.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf8"); print(json.dumps(payload,indent=2,ensure_ascii=False)); return 0

if __name__=="__main__": raise SystemExit(main())
