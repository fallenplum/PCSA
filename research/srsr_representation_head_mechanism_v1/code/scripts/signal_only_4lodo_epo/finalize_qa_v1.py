"""Resume only saved-output QA/reporting after the frozen container-compare bug.

No fit, prediction, scaler change, checkpoint choice or target-dependent budget
decision is performed. The original lock and every frozen source stay intact.
"""
from __future__ import annotations

import json
from . import common as c


def _verify_record_units(records, seal):
    c.require(isinstance(records,list),"POSTHOC_EXPECTED_EVALUATION_RECORD_LIST")
    neural=c.units(False)+(c.units(True) if seal["confirmation_decision"]=="RUN" else [])
    linear=[{"name":fold+"_"+arm,"fold":fold,"arm":arm,"seed":None}
            for fold in c.FOLDS for arm in ("RAW_SUMMARY","PATH_SUMMARY")]
    expected={unit["name"]:unit for unit in neural+linear}
    c.require(len(records)==len(expected) and set(seal["expected_units"])==set(expected),"POSTHOC_EXACT_RECORD_COUNT")
    names=[]
    for row in records:
        unit=row.get("unit",{})
        name=unit.get("name")
        c.require(name in expected and unit==expected[name],"POSTHOC_EVALUATION_UNIT_IDENTITY_CHANGED")
        family="RIDGE" if expected[name]["seed"] is None else "NEURAL"
        c.require(row.get("family")==family,"POSTHOC_MODEL_FAMILY_CHANGED")
        names.append(name)
    c.require(len(set(names))==len(names) and set(names)==set(expected),"POSTHOC_EXACT_UNIT_SET")
    return expected


def _verify_registration():
    path=c.REPORT/"POSTHOC_QA_REPAIR_V1.json"
    registration=c.read(path)
    c.require(registration["original_experiment_lock_sha256"]==c.sha(c.LOCK),"POSTHOC_ORIGINAL_LOCK_CHANGED")
    c.require(registration["registered_before_target_result_file"] is True
              and registration["target_result_file_exists_at_registration"] is False,"POSTHOC_REGISTRATION_BOUNDARY_CHANGED")
    for relative,digest in registration["original_module_sha256"].items():
        c.require(c.sha(c.ROOT/relative)==digest,"POSTHOC_FROZEN_MODULE_CHANGED")
    for relative,digest in registration["added_module_and_test_sha256"].items():
        c.require(c.sha(c.ROOT/relative)==digest,"POSTHOC_COMPATIBILITY_MODULE_CHANGED")
    c.require(all(value is False for value in registration["scientific_changes"].values()),"POSTHOC_SCIENTIFIC_SCOPE_CHANGED")
    return registration


def finalize():
    # Importing these modules does not run the driver or invoke a model.
    from . import data,driver,publication,report,replay_container_tolerance_v1 as compatible
    driver.verify_lock()
    _verify_registration()
    seal=data._verify_target_seal(c.PUBLIC/"SOURCE_SELECTION_SEAL.json")
    index=c.PUBLIC/"TARGET_RESULTS.json"
    c.require(index.is_file(),"POSTHOC_REQUIRES_ALL_SAVED_EVALUATION_RESULTS")
    records=c.read(index)
    units=_verify_record_units(records,seal)
    before={relative:c.sha(c.ROOT/relative) for relative in c.read(c.LOCK)["code_sha256"]}
    lock_before=c.sha(c.LOCK)
    selected={}
    for row in records:
        unit=units[row["unit"]["name"]]
        name=unit["name"]
        ridge=unit["seed"] is None
        folder=c.PRIVATE/("ridge" if ridge else "fits")/name
        receipt=c.read(c.PUBLIC/("ridge" if ridge else "fits")/(name+".json"))
        model=folder/("coefficients.npz" if ridge else "selected.pt")
        source=folder/"source_validation.npz"
        archive=c.PRIVATE/"target"/(name+".npz")
        c.require(model.is_file() and source.is_file() and archive.is_file(),"POSTHOC_REQUIRES_EXISTING_SELECTED_ARCHIVES")
        model_sha=receipt["coefficient_sha256" if ridge else "selected_checkpoint_sha256"]
        c.require(c.sha(model)==model_sha and c.sha(source)==receipt["validation_archive_sha256"],"POSTHOC_SELECTED_ARTIFACT_CHANGED")
        c.require(c.sha(archive)==row.get("archive_sha256",row.get("target_archive_sha256")),"POSTHOC_EVALUATION_ARCHIVE_CHANGED")
        selected[name]={"model_sha256":model_sha,"source_archive_sha256":c.sha(source),"evaluation_archive_sha256":c.sha(archive)}
    # Preserve any original log as-is; only its hash/marker is recorded.
    log=c.PRIVATE/"RUN.log"
    log_sha=c.sha(log) if log.is_file() else None
    original_container_failure_seen=("REPLAY_VALUE_MISMATCH" in log.read_text(encoding="utf-8",errors="replace")) if log.is_file() else None
    verification=compatible.run()
    decision=report.generate()
    driver.verify_lock()
    c.require(lock_before==c.sha(c.LOCK) and all(c.sha(c.ROOT/relative)==digest for relative,digest in before.items()),
              "POSTHOC_FROZEN_CODE_OR_LOCK_MUTATED")
    for row in records:
        unit=units[row["unit"]["name"]]
        name=unit["name"];folder=c.PRIVATE/("ridge" if unit["seed"] is None else "fits")/name
        c.require(c.sha(folder/("coefficients.npz" if unit["seed"] is None else "selected.pt"))==selected[name]["model_sha256"]
                  and c.sha(folder/"source_validation.npz")==selected[name]["source_archive_sha256"]
                  and c.sha(c.PRIVATE/"target"/(name+".npz"))==selected[name]["evaluation_archive_sha256"],"POSTHOC_SAVED_MODEL_OR_OUTPUT_MUTATED")
    c.write(c.PUBLIC/"POSTHOC_QA_REPAIR_RUN_V1.json",{
        "status":"POSTHOC_QA_COMPLETE_ORIGINAL_TRAINING_UNCHANGED","repair_scope":"container_recursion_only_existing_scalar_tolerance",
        "original_lock_sha256":lock_before,"registration_sha256":c.sha(c.REPORT/"POSTHOC_QA_REPAIR_V1.json"),
        "independent_replay_sha256":c.sha(c.PUBLIC/"INDEPENDENT_REPLAY.json"),
        "complete_report_sha256":c.sha(c.PUBLIC/"COMPLETE.json"),"source_selection_seal_sha256":c.sha(c.PUBLIC/"SOURCE_SELECTION_SEAL.json"),
        "original_log_sha256":log_sha,"original_log_container_failure_marker":original_container_failure_seen,
        "original_error_log_modified":False,"all_frozen_code_and_lock_unchanged":True,
        "all_selected_models_and_saved_outputs_unchanged":True,"new_training":0,"new_predictions":0,
        "reselection":False,"new_scaler_fit":False,"numerical_tolerance_widened":False,
        "source_gate_or_model_decision_criteria_changed":False,"verified_scalar_and_container_checks":verification["checks"],
        "postprocessing_repair_not_formal_training_failure":True})
    driver._status("COMPLETE_VERIFIED")
    publication.safe_publish("complete signal only EPO reporting after registered container tolerance QA repair")
    return decision


if __name__=="__main__":
    result=finalize()
    print(json.dumps({"status":result["status"],"primary_decision":result["primary_decision"],
                      "completed_neural_fits":result["completed_neural_fits"],"repair":"POSTHOC_QA_V1"},ensure_ascii=False))
