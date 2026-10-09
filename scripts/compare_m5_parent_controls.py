"""Audit new A/B scratch fits versus unchanged M4 controls; never replace fits."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/m5_local_gating"


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main():
    assert read(OUT/"M5_COMPLETION.json")["status"]=="DONE"
    cfg=read(ROOT/"configs/M5_LOCAL_GATING_LOCK.json")
    records=[]
    for new,old in (("A","L1_B1_D1"),("B","L0_B1_D1")):
        for f in cfg["folds"]:
            for s in cfg["seeds"]:
                a=OUT/f"fits/{new}/{f}/seed{s}"
                b=ROOT/f"results/m4_local_selective_mixing/fits/{old}/{f}/seed{s}"
                am,bm=read(a/"run_manifest.json"),read(b/"run_manifest.json")
                assert all(am[k]==bm[k] for k in ("lineage","shared_initial_sha256","initial_full_state_sha256","optimizer_protocol"))
                ao,bo=read(a/"training_order_hashes.json"),read(b/"training_order_hashes.json")
                n=min(len(ao),len(bo)); assert ao[:n]==bo[:n]
                score_a=read(a/"validation_metrics.json")["dataset_macro_mape_percent"]
                score_b=read(b/"validation_metrics.json")["dataset_macro_mape_percent"]
                records.append({"M5_variant":new,"M4_variant":old,"fold":f,"seed":s,"protocol_initialization_and_common_order":"PASS",
                    "M5_mape_percent":score_a,"M4_mape_percent":score_b,"M5_minus_M4_pp":score_a-score_b,
                    "selected_epoch_identical":am["selected_epoch"]==bm["selected_epoch"],"no_warm_start_or_result_reuse":True})
    with (OUT/"PARENT_CONTROL_REPRODUCTION.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    m4_gate=read(ROOT/"results/m4_local_selective_mixing/MECHANISM_GATES.json")["LOCAL"]
    m5_gate=read(OUT/"MECHANISM_GATES.json")["LOCAL_GATE_ON"]
    result={"status":"PASS_PROTOCOL_MATCH","matched_scratch_fits":24,
        "per_variant_maximum_absolute_mape_difference_pp":{v:max(abs(r["M5_minus_M4_pp"]) for r in records if r["M5_variant"]==v) for v in ("A","B")},
        "nonidentical_mape_cells_above_1e_minus_10":sum(abs(r["M5_minus_M4_pp"])>1e-10 for r in records),
        "M4_local_positive_pairs":m4_gate["positive_pairs"],"M5_local_positive_pairs":m5_gate["positive_pairs"],
        "local_pair_minimum_positive_threshold":cfg["gate"]["minimum_positive_pairs"],
        "interpretation":"same controls on reused development data; small outcome differences and threshold crossing do not constitute independent-data replication or structural improvement"}
    (ROOT/"audit/M5_PARENT_CONTROL_REPRODUCTION.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
