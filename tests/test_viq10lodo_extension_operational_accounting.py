"""JSON-only fake accounting. No real generate or dataset access is used."""
from copy import deepcopy
import hashlib
import io
import json
import tarfile

import pytest

from scripts.viq10lodo_extension import operational_accounting as account


def document(name, data):
    content=json.dumps(data,sort_keys=True).encode()
    return dict(name=name,data=data,sha256=hashlib.sha256(content).hexdigest(),bytes=len(content))


def records():
    units=[]
    for arm in account.ARMS:
        for fold in account.e.FOLDS:
            for seed in account.e.SEEDS:
                units.append(dict(name="synthetic_"+arm+"_"+fold+"_"+str(seed),arm=arm,fold=fold,seed=seed,action="new_train"))
    for unit in units[:16]:unit["action"]="reuse"
    cost=dict(wall_seconds=2.0,cuda_event_seconds=1.0,cuda_peak_allocated_bytes=1024,
              cuda_peak_reserved_bytes=2048,cells=5,microbatch=8,forward_microbatches=1)
    evaluations=[dict(unit=deepcopy(unit),origin="base" if unit["arm"] in account.e.base.ARMS else "extension",
        status="COMPLETE",new_optimizer_updates=0,target_used_for_selection=False,seconds=10.0,
        source_inference_cost=deepcopy(cost),target_inference_cost=deepcopy(cost),metadata_sha256="a"*64) for unit in units]
    fits=[dict(unit=deepcopy(unit),status="COMPLETE",successful_updates=10,training_seconds=100.0,
               validation_seconds=20.0,selected_update=8,recovery_events=[],metadata_sha256="b"*64)
          for unit in units if unit["action"]=="new_train"]
    base=[unit for unit in units if unit["arm"] in account.e.base.ARMS]
    failed=[unit for unit in base if unit["action"]=="new_train"][:42]
    repairs=failed+[unit for unit in units if unit["arm"] in account.e.ARMS]
    docs=[];old_events=[];events=[]
    for index,unit in enumerate(failed):
        origin="base";stamp=float(index*10)
        docs.append(document("attempts/base/"+unit["name"]+"/public_failure.json",dict(status="FAILED_RETAINED",unit=unit,exception_type="AssertionError")))
        docs.append(document("attempts/base/"+unit["name"]+"/private_runtime.json",dict(status="RUNNING",unit=unit,start_unix=stamp)))
        docs.append(document("attempts/base/"+unit["name"]+"/PRIOR_ATTEMPT.json",dict(unit=unit,files={"original_evaluate.log":dict(sha256="c"*64,bytes=100)})))
        old_events.extend([dict(name=unit["name"],phase="evaluate",event="START",unix=stamp),
                           dict(name=unit["name"],phase="evaluate",returncode=1,unix=stamp+3)])
    for index,unit in enumerate(repairs):
        origin="base" if unit["arm"] in account.e.base.ARMS else "extension"
        common=dict(origin=origin,unit=unit,started_unix=1000.0+index,
                    intended_source_microbatch=128,target_microbatch=8,repair_lock_sha256="d"*64)
        events.extend([dict(common,status="EVALUATION_ATTEMPT_STARTED",unix=1000.0+index),
                       dict(common,status="EVALUATION_ATTEMPT_FINISHED",unix=1005.0+index,
                            ended_unix=1005.0+index,wall_seconds=5.0,returncode=0,complete_receipt_verified=True)])
    docs.extend([document("original_control_state/WORKER_EVENTS_evaluate.json",old_events),document("EVENTS.json",events)])
    moved=next(unit for unit in units if unit["arm"]=="TimeMixerPP-VIQ" and unit["fold"]=="CALCE" and unit["seed"]==2024)
    boundary=dict(epoch=30,update=58,last_stamp=dict(mtime_ns=90*10**9))
    migrations=[document("final_CALCE2024_gpu_move_v1/EVENTS.json",[
        dict(status="PREFLIGHT_VERIFIED",unit=moved["name"],unix=10),
        dict(status="MIGRATION_FAILED_CLOSED",unit=moved["name"],unix=20,error_type="MigrationError")]),
      document("final_CALCE2024_gpu_move_v2/EVENTS.json",[
        dict(status="PREFLIGHT_VERIFIED",unit=moved["name"],unix=80),
        dict(status="VALIDATED_PAUSED_BOUNDARY",unit=moved["name"],unix=100,boundary=boundary),
        dict(status="MIGRATION_FAILED_CLOSED",unit=moved["name"],unix=110,error_type="MigrationError")]),
      document("final_CALCE2024_gpu_move_rescue_v3/EVENTS.json",[
        dict(status="REPLACEMENT_SOURCE_WORKER_STARTED",unit=moved["name"],pid=123,unix=160,gpu=dict(index=1)),
        dict(status="SOURCE_COMPLETE_AND_WORKER_EXITED",unit=moved["name"],unix=200,selected_update=8),
        dict(status="SOURCE_COMPLETE_AND_WORKER_EXITED",unit=moved["name"],unix=200.1,selected_update=8)])]
    seals=dict(base="e"*64,extension="f"*64)
    return evaluations,fits,docs,migrations,seals,deepcopy(seals),dict(bundle_hash_verified=True,bundle_sha256=account.ENGINEERING_SHA256)


def test_complete_accounting_uses_actual_events_and_keeps_failed_costs_separate():
    result=account.build_accounting(*records())
    assert result["successful_evaluations"]==180 and result["new_source_fit_receipts"]==164
    assert result["evaluator_observed_seconds"]["total"]==1800
    assert result["source_inference_cost"]["wall_seconds"]["total"]==360
    assert result["source_inference_cost"]["cuda_peak_allocated_bytes"]["maximum"]==1024
    old=result["original_evaluation_failures"];repair=result["pure_evaluation_repair"]
    assert old["failed_unit_count"]==42 and old["controller_observed_wall_seconds"]["total"]==126
    assert old["original_private_runtime_without_end_count"]==42 and old["retained_old_log_count"]==42
    assert repair["attempts_started"]==repair["successful_attempts"]==122
    assert repair["successful_attempts_by_origin"]==dict(base=42,extension=80)
    assert repair["controller_observed_wall_seconds"]["total"]==610
    assert repair["optimizer_updates"]==0 and result["unknown_additional_physical_accesses"]==account.UNKNOWN


def test_incomplete_coverage_changed_seal_or_unfinished_attempt_fails_closed():
    values=list(records());values[0]=values[0][:-1]
    with pytest.raises(RuntimeError,match="180_COMPLETE"):
        account.build_accounting(*values)
    values=list(records());values[5]=dict(base="x"*64,extension="f"*64)
    with pytest.raises(RuntimeError,match="SEAL_BYTES_CHANGED"):
        account.build_accounting(*values)
    values=list(records());events=values[2][-1]["data"];events.pop()
    with pytest.raises(RuntimeError,match="EVENTS_INCOMPLETE"):
        account.build_accounting(*values)
    values=list(records());orphan=deepcopy(values[2][-1]["data"][-1]);orphan["started_unix"]+=10000
    values[2][-1]["data"].append(orphan)
    with pytest.raises(RuntimeError,match="EVENTS_INCOMPLETE"):
        account.build_accounting(*values)
    values=list(records());values[2].pop(0)
    with pytest.raises(RuntimeError,match="FAILURE_EVIDENCE_COVERAGE"):
        account.build_accounting(*values)


def test_duplicate_snapshots_and_completion_events_do_not_double_count():
    values=list(records());values[2].extend(deepcopy(values[2][:4]));values[3].append(deepcopy(values[3][0]))
    result=account.build_accounting(*values)
    assert result["original_evaluation_failures"]["failed_unit_count"]==42
    migration=result["source_checkpoint_migration"]
    assert migration["engineering_failed_migration_attempts"]==2 and migration["source_checkpoint_resume_count"]==1
    assert len(migration["failed_migration_attempts"])==2
    interval=migration["pause_intervals"][0]
    assert interval["observed_interval_seconds"]==60 and interval["checkpoint_write_to_process_launch_seconds"]==70
    assert interval["exact_SIGSTOP_to_first_forward_seconds"]=="UNKNOWN"


def test_missing_old_failure_elapsed_is_unknown_and_not_filled_with_zero():
    values=list(records());events=values[2][-2]["data"];events.pop(0)
    result=account.build_accounting(*values)
    wall=result["original_evaluation_failures"]["controller_observed_wall_seconds"]
    assert wall["measured_count"]==41 and wall["unknown_count"]==1 and wall["total"]==123
    values=list(records());values[0][0]["source_inference_cost"]["cuda_event_seconds"]=None
    result=account.build_accounting(*values)
    assert result["source_inference_cost"]["cuda_event_seconds"]["unknown_count"]==1


def test_public_summary_and_appendix_keep_private_metadata_out():
    values=list(records())
    # Private source provenance stays in the private inputs and digest list.
    values[3][0]["data"][0]["private_note"]="synthetic_private_identifier"
    result=account.build_accounting(*values)
    text=json.dumps(result,ensure_ascii=False)
    appendix=account.render_appendix(result)
    assert "synthetic_private_identifier" not in text+appendix
    assert "synthetic_" not in text+appendix
    from scripts.viq10lodo import publication
    assert publication.scan_text("results/"+account.e.STAGE+"/OPERATIONAL_ACCOUNTING.json",text)==[]
    assert publication.scan_text("report/"+account.e.STAGE+"/EXECUTION_REPAIR_APPENDIX.md",appendix)==[]
    assert "轮询" in appendix and "UNKNOWN" in appendix and "migration_v1" in appendix and "migration_v2" in appendix


def test_generate_is_explicit_metadata_only_and_main_link_is_idempotent(tmp_path,monkeypatch):
    monkeypatch.setattr(account,"collect_metadata",records)
    monkeypatch.setattr(account.e,"PUBLIC",tmp_path/"results")
    monkeypatch.setattr(account.e,"REPORT",tmp_path/"report")
    account.e.REPORT.mkdir()
    main=account.e.REPORT/"FINAL_REPORT.md";main.write_text("synthetic main report",encoding="utf-8")
    summary=account.generate(link_main_report=True)
    assert summary["successful_evaluations"]==180
    assert (account.e.PUBLIC/"OPERATIONAL_ACCOUNTING.json").is_file()
    assert (account.e.REPORT/"EXECUTION_REPAIR_APPENDIX.md").is_file()
    account.append_link_to_main_report()
    assert main.read_text(encoding="utf-8").count(account.APPENDIX_LINK)==1

    # A verified bundle takes precedence over an incomplete Windows extraction.
    private=tmp_path/"private"
    monkeypatch.setattr(account.e,"PRIVATE",private)
    partial=private/"evaluation_replay_repair_v1";partial.mkdir(parents=True)
    (partial/"FROZEN_CONTEXT.json").write_text(json.dumps(dict(partial_tree=True)),encoding="utf-8")
    bundle=private/"transport"/"evaluation_replay_repair_final.tar.gz";bundle.parent.mkdir()
    def make_bundle(entries):
        with tarfile.open(bundle,"w:gz") as archive:
            for name,value,kind in entries:
                data=json.dumps(value).encode()
                info=tarfile.TarInfo(name);info.type=kind;info.size=len(data) if kind==tarfile.REGTYPE else 0
                archive.addfile(info,io.BytesIO(data) if kind==tarfile.REGTYPE else None)
        monkeypatch.setattr(account,"REPAIR_ARCHIVE_SHA256",hashlib.sha256(bundle.read_bytes()).hexdigest())
    prefix=account.REPAIR_ARCHIVE_PREFIX
    make_bundle([(prefix+"/FROZEN_CONTEXT.json",dict(complete_bundle=True),tarfile.REGTYPE),
                 (prefix+"/attempts/"+"long/"*70+"private_runtime.json",dict(status="RUNNING"),tarfile.REGTYPE)])
    documents,evidence=account._repair_metadata()
    assert len(documents)==2 and evidence["bundle_hash_verified"] is True
    assert documents[0]["data"]==dict(complete_bundle=True)
    assert json.loads((partial/"FROZEN_CONTEXT.json").read_text())==dict(partial_tree=True)
    monkeypatch.setattr(account,"REPAIR_ARCHIVE_SHA256","0"*64)
    with pytest.raises(RuntimeError,match="REPAIR_ARCHIVE_SHA256"):
        account._repair_metadata()
    make_bundle([("../escape.json",dict(test=True),tarfile.REGTYPE)])
    with pytest.raises(RuntimeError,match="MEMBER_PATH_INVALID"):
        account._repair_metadata()
    make_bundle([(prefix+"/link.json",{},tarfile.SYMTYPE)])
    with pytest.raises(RuntimeError,match="NONREGULAR"):
        account._repair_metadata()
    make_bundle([(prefix+"/same.json",{},tarfile.REGTYPE),(prefix+"/same.json",{},tarfile.REGTYPE)])
    with pytest.raises(RuntimeError,match="DUPLICATE"):
        account._repair_metadata()
    bundle.unlink()
    documents,evidence=account._repair_metadata()
    assert len(documents)==1 and documents[0]["data"]==dict(partial_tree=True)
    assert evidence["bundle_hash_verified"] is None
