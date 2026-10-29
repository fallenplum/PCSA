"""Synthetic-only integration of saved-output replay and final reporting."""
from pathlib import Path
import numpy as np
import pytest

from scripts.signal_only_4lodo_epo import common as c, metrics, replay, report
from scripts.causal_delta_bridge.common import public_guard


def _roots(tmp_path,monkeypatch):
    for key,path in {"ROOT":tmp_path,"PRIVATE":tmp_path/".cache"/c.STAGE,
                     "PUBLIC":tmp_path/"results"/c.STAGE,"REPORT":tmp_path/"report"/c.STAGE,
                     "LOCK":tmp_path/"report"/c.STAGE/"EXPERIMENT_LOCK.json"}.items():
        monkeypatch.setattr(c,key,path)
    c.write(c.LOCK,{"synthetic":True})


def _arrays(fold,source=True):
    labels=np.stack((np.linspace(1.,.1,5000),np.linspace(.9,.2,5000)))
    mask=np.zeros_like(labels,dtype=bool)
    mask[0,[100,101,199,400,550,799,900,1499,3000]]=True
    mask[1,[100,150,400,550,799,900]]=True
    legacy=mask.copy();legacy[:,700]=True
    return {"target_encoded":labels,"score_mask":mask,"legacy_score_mask":legacy,
            "ids":np.array([fold+"_synthetic_a",fold+"_synthetic_b"]),
            "domains":np.array(["source_alpha","source_beta"] if source else [fold,fold])}


def _fixture(tmp_path,monkeypatch,run_gate=False,confirmation_success=True):
    _roots(tmp_path,monkeypatch)
    lock=c.sha(c.LOCK)
    # Source-only deterministic errors make the gate pass or fail without using
    # any held-out performance. No neural model is constructed or optimized.
    seed42=[]
    extra=c.units(True) if run_gate else []
    ridge=[{"name":fold+"_"+arm,"fold":fold,"arm":arm,"seed":None}
           for fold in c.FOLDS for arm in ("RAW_SUMMARY","PATH_SUMMARY")]
    records,receipts,source_results=[],{},{}
    for unit in c.units(False)+extra+ridge:
        is_ridge=unit["arm"] in ("RAW_SUMMARY","PATH_SUMMARY")
        error=.02 if unit["arm"]=="B3" and run_gate else .1
        if run_gate and not confirmation_success and unit["arm"]=="B3" and unit["seed"] in (2024,3407):
            error=.2
        source=_arrays(unit["fold"],True)
        selected=source["target_encoded"][:,c.queries()-1]+error
        source_pred=metrics.dense_from_queries(selected)
        source_scores,_=metrics.score(source_pred,source["target_encoded"],source["score_mask"],source["domains"])
        folder=c.PRIVATE/("ridge" if is_ridge else "fits")/unit["name"]
        if is_ridge:
            grid=np.repeat(selected[None],9,axis=0)
            c.save_npz(folder/"source_validation.npz",all_alpha_queries=grid,selected_queries=selected,
                       **{key:source[key] for key in ("target_encoded","score_mask","ids","domains")})
            c.save_npz(folder/"coefficients.npz",synthetic=np.zeros(1))
            receipt={"status":"COMPLETE","fold":unit["fold"],"family":unit["arm"],"lock_sha256":lock,
                "alphas":list(c.ALPHAS),"grid":[{"alpha":alpha,"source_validation":source_scores} for alpha in c.ALPHAS],
                "selected_index":8,"selected_alpha":10000.,"source_validation":source_scores,
                "validation_archive_sha256":c.sha(folder/"source_validation.npz"),
                "coefficient_sha256":c.sha(folder/"coefficients.npz"),"EIGH_calls":1}
        else:
            c.save_npz(folder/"source_validation.npz",queries=selected,prediction=source_pred,
                       **{key:source[key] for key in ("target_encoded","score_mask","ids","domains")})
            (folder/"selected.pt").write_bytes(b"synthetic_no_model_weight")
            receipt={"status":"COMPLETE","unit":unit,"lock_sha256":lock,"source_validation":source_scores,
                "validation_archive_sha256":c.sha(folder/"source_validation.npz"),
                "selected_checkpoint_sha256":c.sha(folder/"selected.pt"),"epochs_completed":1,
                "optimizer_updates":0,"selected_epoch":1,"build":{"parameters":1}}
        public_path=c.PUBLIC/("ridge" if is_ridge else "fits")/(unit["name"]+".json")
        c.write(public_path,receipt);receipts[unit["name"]]=c.sha(public_path)
        source_results[unit["name"]]=source_scores
        target=_arrays(unit["fold"],False)
        query=target["target_encoded"][:,c.queries()-1]+error
        dense=metrics.dense_from_queries(query)
        scored,_=metrics.score(dense,target["target_encoded"],target["score_mask"],target["domains"])
        legacy,_=metrics.score(dense,target["target_encoded"],target["legacy_score_mask"],target["domains"])
        archive=c.PRIVATE/"target"/(unit["name"]+".npz")
        c.save_npz(archive,queries=query,prediction=dense,**target)
        records.append({"unit":unit,"family":"RIDGE" if is_ridge else "NEURAL","scores":scored,
                        "legacy_scores":legacy,"archive_sha256":c.sha(archive)})
    gate=metrics.resource_gate(source_results)
    assert gate["status"]==("RUN" if run_gate else "SKIP")
    c.write(c.PUBLIC/"SOURCE_RESOURCE_GATE.json",gate)
    c.write(c.PUBLIC/"SOURCE_SELECTION_SEAL.json",{"status":"ALL_SOURCE_SELECTIONS_SEALED",
        "phase1_complete":True,"ridge_selections_complete":True,"confirmation_decision":gate["status"],
        "expected_units":[row["unit"]["name"] for row in records],"unit_receipts":receipts,
        "experiment_lock_sha256":lock})
    c.write(c.PUBLIC/"TARGET_RESULTS.json",records)
    return records


def test_independent_native_cell_source_and_point_metrics():
    arrays=_arrays("HUST")
    queries=arrays["target_encoded"][:,c.queries()-1]+np.array([[.1],[.3]])
    dense=metrics.dense_from_queries(queries)
    expected,expected_cells=metrics.score(dense,arrays["target_encoded"],arrays["score_mask"],arrays["domains"],arrays["ids"])
    actual,cells=replay.independent_score(replay.interpolate(queries),arrays["target_encoded"],arrays["score_mask"],arrays["domains"],arrays["ids"])
    checker=replay.Checks();checker.compare(actual,expected)
    assert len(cells)==len(expected_cells)
    assert actual["full"]["MAPE"]!=actual["full"]["point_MAPE"]
    for row in cells:
        assert abs(row["RMSE"]**2-row["level_MSE"]-row["centered_MSE"])<1e-13
    assert actual["tail"]["cells"]==1


@pytest.mark.parametrize("run_gate",[False,True])
def test_full_saved_prediction_replay_and_report(tmp_path,monkeypatch,run_gate):
    _fixture(tmp_path,monkeypatch,run_gate)
    verification=replay.run()
    assert verification["status"]=="PASS"
    assert verification["neural_units"]==(44 if run_gate else 20)
    assert verification["ridge_units"]==8 and verification["cohort_role_groups_checked"]==8
    decision=report.generate()
    assert decision["completed_neural_fits"]==(44 if run_gate else 20)
    assert decision["additional_six_baseline_fits_started"]==0
    assert decision["additional_six_baseline_adaptation_fits_needed"]==24
    assert decision["conditional_confirmation_fits_not_started"]==(0 if run_gate else 24)
    assert not decision["target_results_used_to_change_structure_or_budget"]
    assert decision["primary_decision"]==("KEEP_EPO_AS_LIMITED_OPERATOR_CANDIDATE_PENDING_STRONG_BASELINES" if run_gate
        else "STOP_EPO_OPERATOR_EXPANSION")
    for path in c.PUBLIC.glob("*.json"):
        public_guard(c.read(path))
    text=(c.REPORT/"MAIN_REPORT.md").read_text(encoding="utf-8")
    assert "CCF B/A" in text and "provided records" in text
    assert "原mask" in text and "source门槛" in text
    assert (c.PUBLIC/"COMPARE.csv").exists() and (c.PUBLIC/"SAME_CELL_NEAR_FAR.csv").exists()
    complete=c.read(c.PUBLIC/"COMPLETE.json")
    assert all(c.sha(c.ROOT/item["path"])==item["sha256"] for item in complete["outputs"])


def test_replay_rejects_changed_public_score(tmp_path,monkeypatch):
    records=_fixture(tmp_path,monkeypatch)
    records[0]["scores"]["near"]["MAE"]+=.01
    c.write(c.PUBLIC/"TARGET_RESULTS.json",records)
    with pytest.raises(RuntimeError,match="REPLAY_NUMERIC_MISMATCH"):
        replay.run()


def test_replay_rejects_different_labels_between_same_role_units(tmp_path,monkeypatch):
    records=_fixture(tmp_path,monkeypatch)
    row=records[1]
    name=row["unit"]["name"]
    archive=c.PRIVATE/"target"/(name+".npz")
    saved=c.load_npz(archive)
    saved["target_encoded"][0,100]+=.02
    scores,_=metrics.score(saved["prediction"],saved["target_encoded"],saved["score_mask"],saved["domains"])
    legacy,_=metrics.score(saved["prediction"],saved["target_encoded"],saved["legacy_score_mask"],saved["domains"])
    c.save_npz(archive,**saved)
    row.update(scores=scores,legacy_scores=legacy,archive_sha256=c.sha(archive))
    c.write(c.PUBLIC/"TARGET_RESULTS.json",records)
    with pytest.raises(RuntimeError,match="REPLAY_ROLE_LABEL_MASK_OR_IDENTITY_CHANGED"):
        replay.run()


def test_replay_rejects_incomplete_confirmatory_seal(tmp_path,monkeypatch):
    _fixture(tmp_path,monkeypatch,True)
    seal=c.read(c.PUBLIC/"SOURCE_SELECTION_SEAL.json")
    seal["expected_units"].pop()
    c.write(c.PUBLIC/"SOURCE_SELECTION_SEAL.json",seal)
    with pytest.raises(RuntimeError,match="REPLAY_EXACT_SEALED_UNIT_SET"):
        replay.run()


def test_report_rejects_changed_archive_index_after_replay(tmp_path,monkeypatch):
    records=_fixture(tmp_path,monkeypatch)
    replay.run()
    records[0]["annotation"]="changed_after_replay"
    c.write(c.PUBLIC/"TARGET_RESULTS.json",records)
    with pytest.raises(RuntimeError,match="REPORT_REQUIRES_CURRENT_INDEPENDENT_REPLAY"):
        report.generate()


def test_replay_rejects_changed_model_bytes(tmp_path,monkeypatch):
    _fixture(tmp_path,monkeypatch)
    selected=c.PRIVATE/"fits"/"HUST_B0_seed42"/"selected.pt"
    selected.write_bytes(b"changed_synthetic_model_identity")
    with pytest.raises(RuntimeError,match="REPLAY_SELECTED_CHECKPOINT_CHANGED"):
        replay.run()


def test_confirmation_decision_uses_source_only_not_test_scores(tmp_path,monkeypatch):
    records=_fixture(tmp_path,monkeypatch,True,False)
    # Held-out results deliberately favor B3 for every seed. Source-confirmation
    # still fails; target scores must not revive the architecture decision.
    for row in records:
        if row["unit"]["arm"]!="B3":
            continue
        path=c.PRIVATE/"target"/(row["unit"]["name"]+".npz")
        archive=c.load_npz(path)
        archive["queries"]=archive["target_encoded"][:,c.queries()-1]
        archive["prediction"]=metrics.dense_from_queries(archive["queries"])
        c.save_npz(path,**archive)
        row["scores"],_=metrics.score(archive["prediction"],archive["target_encoded"],archive["score_mask"],archive["domains"])
        row["legacy_scores"],_=metrics.score(archive["prediction"],archive["target_encoded"],archive["legacy_score_mask"],archive["domains"])
        row["archive_sha256"]=c.sha(path)
    c.write(c.PUBLIC/"TARGET_RESULTS.json",records)
    replay.run();decision=report.generate()
    assert decision["primary_decision"]=="DO_NOT_PROMOTE_EPO_AFTER_CONFIRMATION"
    assert decision["architecture_decision_basis"].startswith("SOURCE_VAL_only")
    assert all(effect["four_fold_MAPE_gain"]>0 for effect in decision["primary_seed42_effects"])


def test_joint_near_far_uses_same_cells_only():
    base=[{"battery_id":"synthetic_a","domain":"HUST","window":"near","points":2,"MAE":.1},
          {"battery_id":"synthetic_a","domain":"HUST","window":"far1000","points":1,"MAE":.2},
          {"battery_id":"synthetic_b","domain":"HUST","window":"near","points":2,"MAE":.05}]
    candidate=[dict(row,MAE=row["MAE"]+(-.01 if row["window"]=="near" else .02)) for row in base]
    result=report._joint_one(candidate,base,role="target_test",fold="HUST",seed=42,arm="B1",far="far1000",phase="seed42")
    assert result["joint_cells"]==1 and result["near_improved_far_worse"]==1
    assert abs(result["near_MAE_gain_same_cells"]-.01)<1e-14
    assert abs(result["far_MAE_gain_same_cells"]+.02)<1e-14


def test_report_small_nonzero_effect_not_rounded_to_zero():
    assert report._format(1e-8)=="1.000e-08"
    assert "不可评估" in report._table([{"value":None}],[("value","值")])
