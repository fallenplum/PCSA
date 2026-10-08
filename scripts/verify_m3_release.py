"""Portable M3 evidence verification; no raw data, checkpoints or CUDA needed.

This verifies exported prediction identities, metrics derived from recorded
per-battery rows, the frozen decision and all publication hashes. Independent
error reconstruction against raw labels is separately recorded by M3 audit.
"""
import argparse
import json
import xml.etree.ElementTree as ET
import numpy as np
from audit_m3_zero_training import ROOT, OUT, FOLDS, MODELS, ROLES, read, sha, dump, csv_read, numerical, ids_hash
from m3_diagnostics import macro, unique_batteries, quadrant

RELEASE=OUT/"M3_RELEASE.json"
VERIFY=ROOT/"audit/M3_RELEASE_VERIFICATION.json"
EXPORT_KEYS={"prediction_encoded","base_prediction_encoded","correction_encoded","query_positions", "battery_id","dataset","role","source_index"}


def assert_equal(a,b,tolerance=1e-9):
    if a is None or b is None:assert a is None and b is None
    elif isinstance(a,(int,float)):assert abs(float(a)-float(b))<=tolerance,(a,b)
    else:assert a==b,(a,b)


def seal():
    assert read(ROOT/"audit/M3_ZERO_TRAINING_AUDIT.json")["status"]=="PASS"
    assert read(ROOT/"audit/M3_VISUAL_QA.json")["status"]=="PASS"
    assert read(OUT/"M3_DECISION.json")["M31_status"]=="NOT_RUN_DIAGNOSTIC_CRITERION_FAILED"
    tests=ET.parse(ROOT/"audit/M3_TEST_RESULTS.xml").getroot().find("testsuite")
    assert int(tests.get("tests"))==4 and all(int(tests.get(k,"0"))==0 for k in ("errors","failures","skipped"))
    files=[ROOT/".gitattributes",ROOT/".gitignore",ROOT/"README.md",ROOT/"configs/M3_ZERO_TRAINING_DIAGNOSTIC_LOCK.json",ROOT/"report/M3_ZERO_TRAINING_DIAGNOSTIC_REPORT.md"]
    files += [ROOT/p for p in ("scripts/m3_diagnostics.py","scripts/run_m3_zero_training.py","scripts/audit_m3_zero_training.py",
        "scripts/report_m3_zero_training.py","scripts/plot_m3_zero_training.py","scripts/verify_m3_release.py","tests/test_m3_diagnostics.py")]
    files += [p for p in (ROOT/"audit").glob("M3_*") if p!=VERIFY]
    files += list((ROOT/"report/figures").glob("M3_*"))
    files += [p for p in OUT.rglob("*") if p.is_file() and p!=RELEASE and (p.suffix in (".csv",".json") or p.parent.name=="prediction_exports")]
    paths=sorted(set(files))
    assert not any(p.suffix in (".pt",".pth",".npy") or (p.suffix==".npz" and p.parent.name!="prediction_exports") for p in paths)
    dump(RELEASE,{"status":"COMPLETE_ZERO_TRAINING_DIAGNOSTIC","M30":"COMPLETE","M31":"NOT_RUN_DIAGNOSTIC_CRITERION_FAILED",
        "date":"2026-10-09","branch":"codex/m3-zero-training-diagnostic","repository":"fallenplum/PCSA",
        "parent_m2_commit":"54393f97f9ac5148c1b16806101a5ecd9b4b13fb","training_steps":0,"selection_steps":0,
        "outer_test":"SEALED_NOT_RUN","source_train_oof":"UNAVAILABLE; held-in replay explicitly labelled",
        "artifact_scope":"model-output-only NPZ, numerical summaries, frozen inference manifests, reports, editable/raster figures, tests and audits",
        "local_only_artifacts":"Twelve prediction_queries.npz retain inputs/targets for label-based audit, plus original M1/M2 selected checkpoints. These are excluded from Git.",
        "portable_verification_scope":"exports, recorded metric reconstruction, decision and hashes; label-based audit needs canonical corpus",
        "artifacts":{str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in paths},
        "artifact_count":len(paths),"artifact_bytes":sum(p.stat().st_size for p in paths)})


def verify():
    release=read(RELEASE);config=read(ROOT/"configs/M3_ZERO_TRAINING_DIAGNOSTIC_LOCK.json")
    for p,h in release["artifacts"].items():
        path=(ROOT/p).resolve();assert path.is_relative_to(ROOT.resolve()) and sha(path)==h,p
    assert release["training_steps"]==release["selection_steps"]==0
    assert release["M30"]=="COMPLETE" and release["M31"]=="NOT_RUN_DIAGNOSTIC_CRITERION_FAILED"
    audit=read(ROOT/"audit/M3_ZERO_TRAINING_AUDIT.json")
    assert audit["status"]=="PASS" and audit["M2_source_unchanged"]
    for p,h in audit["source_sha256"].items():assert sha(ROOT/p)==h
    assert audit["lock_sha256"]==sha(ROOT/"configs/M3_ZERO_TRAINING_DIAGNOSTIC_LOCK.json")
    fold=[numerical(r) for r in csv_read(OUT/"fold_summary.csv")]
    overall=[numerical(r) for r in csv_read(OUT/"overall_summary.csv")]
    all_rows=[]; maximum_replay=0.; export_count=0
    for f in FOLDS:
        for model in MODELS:
            cell=OUT/f/model;m=read(cell/"run_manifest.json")
            assert m["training_steps"]==m["selection_steps"]==0 and not m["outer_test_accessed"] and not m["true_oof_available"]
            rows=[numerical(r) for r in csv_read(cell/"per_battery.csv")];all_rows.extend(rows)
            export=OUT/"prediction_exports"/f"{f}_{model}_queries.npz"
            with np.load(export,allow_pickle=False) as z:
                assert set(z.files)==EXPORT_KEYS
                assert z["prediction_encoded"].shape==(len(rows),128)
                assert all(np.isfinite(z[k]).all() for k in ("prediction_encoded","base_prediction_encoded","correction_encoded"))
                np.testing.assert_allclose(z["prediction_encoded"],z["base_prediction_encoded"]+z["correction_encoded"],rtol=0,atol=1e-7)
                if model=="B0":assert not z["correction_encoded"].any()
                assert z["query_positions"][0]==100 and z["query_positions"][-1]==4999 and np.all(np.diff(z["query_positions"])>0)
                assert not (z["dataset"].astype(str)==f).any()
                assert list(z["battery_id"].astype(str))==[r["battery_id"] for r in rows]
                assert len(set(z["battery_id"].astype(str)))==len(rows)
                for role,key in zip(ROLES,("train","val")):
                    mask=z["role"].astype(str)==role; actual=z["battery_id"][mask].astype(str)
                    assert ids_hash(actual)==m["lineage"]["split_id_hashes"][key]==m["role_id_hashes"][role]
                    assert len(actual)==m["role_counts"][role]
                    rs=[r for r in rows if r["role"]==role]
                    summary=next(r for r in fold if r["role"]==role and r["fold"]==f and r["model"]==model)
                    for metric in summary:
                        if metric in ("role","fold","model","battery_count"):continue
                        assert_equal(macro(rs,metric),summary[metric])
            prior=ROOT/"results/m2_trend_horizon_transfer"/("BASELINES" if model=="B0" else "M20")/model/f/"seed2024"
            saved={r["battery_id"]:numerical(r) for r in csv_read(prior/"validation_per_battery.csv")}
            assert m["selected_checkpoint_sha256"]==read(prior/"COMPLETE.json")["selected_checkpoint_sha256"]
            for r in rows:
                if r["role"]!=ROLES[1]:continue
                for a,b in (("mape_percent","mape_percent"),("short_mape_percent","h50_mape_percent"),("long_mape_percent","long_mape_percent")):
                    assert_equal(r[a],saved[r["battery_id"]][b],1e-5)
                    if r[a] is not None:maximum_replay=max(maximum_replay,abs(r[a]-saved[r["battery_id"]][b]))
            export_count+=1
    for row in overall:
        rs=[r for r in fold if r["role"]==row["role"] and r["model"]==row["model"]]
        assert len(rs)==4
        for key in row:
            if key in ("role","model","folds","battery_appearances"):continue
            assert_equal(float(np.mean([r[key] for r in rs if r[key] is not None])),row[key])
    # Recompute all paired and unique-battery gains from raw recorded rows.
    paired=[numerical(r) for r in csv_read(OUT/"paired_battery_appearances.csv")]
    lookup={(r["role"],r["fold"],r["model"],r["battery_id"]):r for r in all_rows}
    for row in paired:
        base_key="B1" if row["comparison"]=="B2_vs_B1" else "B0" if row["comparison"]=="B2_vs_B0" else "B2"
        candidate=lookup[row["role"],row["fold"],"B2",row["battery_id"]]
        baseline=lookup[row["role"],row["fold"],base_key,row["battery_id"]]
        for window in ("startup","short","middle","long"):
            a=baseline[f"{window}_{'head_zero_' if row['comparison']=='B2_head_vs_zero' else ''}mape_percent"]
            b=candidate[f"{window}_mape_percent"]
            assert_equal(None if a is None or b is None else a-b,row[window+"_gain_pp"])
    unique=[numerical(r) for r in csv_read(OUT/"unique_battery_gains.csv")]
    for role in ROLES:
        for comp in ("B2_vs_B1","B2_vs_B0","B2_head_vs_zero"):
            rs=[r for r in paired if r["role"]==role and r["comparison"]==comp]
            expected=unique_batteries(rs,["startup_gain_pp","short_gain_pp","middle_gain_pp","long_gain_pp","total_gain_pp","trend_recent"])
            saved={r["battery_id"]:r for r in unique if r["role"]==role and r["comparison"]==comp}
            assert len(expected)==len(saved)
            for row in expected:
                for key,value in row.items():assert_equal(value,saved[row["battery_id"]][key])
                assert quadrant(row["short_gain_pp"],row["long_gain_pp"])==saved[row["battery_id"]]["short_long_quadrant"]
    decision=read(OUT/"M3_DECISION.json");criterion=config["M31_criterion"]
    for check in decision["role_checks"]:
        role=check["role"];count=0
        for f in FOLDS:
            b2=next(r for r in fold if r["role"]==role and r["fold"]==f and r["model"]=="B2")
            b1=next(r for r in fold if r["role"]==role and r["fold"]==f and r["model"]=="B1")
            passed=b2["startup_mape_percent"]-b2["startup_head_zero_mape_percent"]>=criterion["minimum_startup_head_zero_mape_gain_pp"] and b2["startup_mape_percent"]-b1["startup_mape_percent"]>=criterion["minimum_B1_over_B2_startup_mape_gain_pp"] and b2["long_head_zero_mape_percent"]>b2["long_mape_percent"]
            count+=int(passed)
        us=[r for r in unique if r["role"]==role and r["comparison"]=="B2_head_vs_zero" and r["startup_gain_pp"] is not None and r["long_gain_pp"] is not None]
        n=sum(r["startup_gain_pp"]<0 and r["long_gain_pp"]>0 for r in us)
        assert count==check["matching_folds"] and n==check["unique_battery_startup_harm_long_gain"] and len(us)==check["unique_battery_support"]
        assert_equal(n/len(us),check["fraction"])
        assert check["pass"]==(count>=criterion["minimum_matching_folds_per_role"] and n/len(us)>=criterion["minimum_unique_battery_short_harm_long_benefit_fraction"])
    assert decision["status"]=="NO_GO" and not any(r["pass"] for r in decision["role_checks"])
    qa=read(ROOT/"audit/M3_VISUAL_QA.json");assert qa["status"]=="PASS"
    for p,h in qa["reviewed_png_sha256"].items():assert sha(ROOT/p)==h
    for p,h in read(ROOT/"audit/M3_FIGURE_EXPORTS.json")["artifacts"].items():assert sha(ROOT/p)==h
    for svg in (ROOT/"report/figures").glob("M3_*.svg"):
        root=ET.parse(svg).getroot();assert any(e.tag.endswith("text") for e in root.iter()) and not any(e.tag.endswith("image") for e in root.iter())
    result={"status":"PASS","release_sha256":sha(RELEASE),"artifact_hashes_verified":len(release["artifacts"]),
        "result_only_prediction_exports":export_count,"model_battery_records":len(all_rows),
        "raw_inputs_targets_checkpoints_required":False,"recorded_M2_mape_replay_maximum_difference_pp":maximum_replay,
        "M30":"COMPLETE_ZERO_TRAINING","M31":"NOT_RUN_DIAGNOSTIC_CRITERION_FAILED",
        "true_oof":"UNAVAILABLE","independent_label_metric_audit":"Separate audit/M3_ZERO_TRAINING_AUDIT.json; canonical corpus required to rerun",
        "passed_checks":["release hashes","output-only export keys","finite query decomposition","source IDs and train/val membership hashes",
            "domain macro then fold mean","M2 historical MAPE replay","paired and one-vote battery gains","frozen decision recomputation","PNG visual QA hashes","editable SVG text"]}
    dump(VERIFY,result);print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--seal",action="store_true");args=parser.parse_args()
    if args.seal:seal()
    verify()


if __name__=="__main__":main()
