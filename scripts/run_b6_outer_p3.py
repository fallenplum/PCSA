"""B6 P3 entrypoint with the prompt stop rule enforced."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main() -> int:
    p = ROOT / "results/B6_FINAL_SUMMARY.json"
    status = json.loads(p.read_text(encoding="utf8")).get("p2_status", "MISSING_P2") if p.is_file() else "MISSING_P2"
    payload = {"protocol":"B6_DSAD_V1_P3","status":"NOT_RUN_P2_STOP","reason":f"P2 status={status}; formal outer evaluation requires P2 and P2B PASS","formal_paper_metric_b0_percent":3.430013,"outer_test":"sealed_not_evaluated"}
    out=ROOT/"results/b6_formal"; out.mkdir(parents=True,exist_ok=True); (out/"P3_STATUS.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf8"); print(json.dumps(payload,indent=2,ensure_ascii=False)); return 0

if __name__=="__main__": raise SystemExit(main())
