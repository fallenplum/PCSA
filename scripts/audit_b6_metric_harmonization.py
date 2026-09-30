"""Recompute B0/B4/B5 development metrics with the locked paper aggregation."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.b6_complementarity.metric_harmonization import battery_equal_mape
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")

def main() -> int:
    p1 = json.loads((ROOT/"results/b6_complementarity/P1_SUMMARY.json").read_text(encoding="utf8"))
    rows=[]
    for fold in FOLDS:
        b5 = []
        with (ROOT/f"results/b6_complementarity/{fold}/per_battery_complementarity.csv").open(encoding="utf8") as h:
            b5 = list(csv.DictReader(h))
        b4file = ROOT/f"results/b4_lrfd_dev/B4/{fold}/seed2024/per_battery_validation_mape.csv"
        # B4 file contains the locked battery-equal B4 values; retain its raw rows.
        b4vals=[]
        with b4file.open(encoding="utf8") as h:
            for r in csv.DictReader(h):
                key = "b4_mape_percent" if "b4_mape_percent" in r else "mape_percent"
                b4vals.append(float(r[key]))
        rows.append({"fold":fold,"B0_battery_equal_mape_percent":float(np.mean([float(r['B0_MAPE']) for r in b5])),"B4_battery_equal_mape_percent":float(np.mean(b4vals)),"B5_battery_equal_mape_percent":float(np.mean([float(r['B5_MAPE']) for r in b5])),"historical_B0":p1['folds'][FOLDS.index(fold)]['B0_battery_equal_mape_percent'],"historical_B5":p1['folds'][FOLDS.index(fold)]['B5_battery_equal_mape_percent']})
    macro={k:float(np.mean([r[k] for r in rows])) for k in ("B0_battery_equal_mape_percent","B4_battery_equal_mape_percent","B5_battery_equal_mape_percent")}
    payload={"protocol":"B6_METRIC_HARMONIZATION_V1","metric":"per-battery future MAPE -> within-fold battery mean -> equal fold mean","folds":rows,"macro":macro,"formal_outer_b0_percent":3.430013,"historical_values_retained_as_diagnostic":True,"outer_test":"sealed_not_evaluated"}
    out=ROOT/"audit/B6_METRIC_HARMONIZATION.json"; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf8")
    lines=["# B6 Metric Harmonization Audit","",f"Primary metric: `{payload['metric']}`","","| Fold | B0 | B4 | B5 |","|---|---:|---:|---:|"]
    lines += [f"| {r['fold']} | {r['B0_battery_equal_mape_percent']:.6f}% | {r['B4_battery_equal_mape_percent']:.6f}% | {r['B5_battery_equal_mape_percent']:.6f}% |" for r in rows]
    lines += [f"| **Macro** | **{macro['B0_battery_equal_mape_percent']:.6f}%** | **{macro['B4_battery_equal_mape_percent']:.6f}%** | **{macro['B5_battery_equal_mape_percent']:.6f}%** |","", "Historical point-weighted values remain diagnostics only. Outer test is sealed."]
    (ROOT/"audit/B6_METRIC_HARMONIZATION.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(json.dumps(payload,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
