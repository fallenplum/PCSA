"""Fail-closed P0/S0 artifact, checkpoint, update-path and selection audit."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import math
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import torch
from smht_common import *


def require(value, reason):
    if not value:
        raise ValueError(reason)


def verify_files(base, hashes):
    for path, expected in hashes.items():
        require(sha(base/path) == expected, f"Artifact identity changed: {path}")


def xml_counts(name, expected):
    root=ET.parse(REPORT/name).getroot()
    suites=[root] if root.tag=="testsuite" else list(root.iter("testsuite"))
    counts={k:sum(int(s.get(k,"0")) for s in suites) for k in ("tests","failures","errors","skipped")}
    require(counts==dict(tests=expected,failures=0,errors=0,skipped=0), f"Incomplete test evidence: {name}: {counts}")
    return counts


def tensor_state_sha(state):
    value=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        value.update(name.encode());value.update(tensor.cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def p0():
    audit=read_json(REPORT/"P0_SOURCE_AUDIT.json")
    require(audit["status"]=="PASS" and audit["source_numeric_checks_pass"], "P0 not accepted")
    require(audit["source_sha256"]==source_hashes(), "Source set changed since P0")
    verify_files(ROOT,audit["source_sha256"]);verify_files(REPORT,audit["evidence_sha256"])
    verify_files(REPORT,audit["test_artifact_sha256"])
    supplied=xml_counts("SUPPLIED_TESTS.xml",37);local=xml_counts("INTEGRATION_AND_PARITY_TESTS.xml",38)
    manifest=read_json(PACKAGE/"MANIFEST.json")
    for name,entry in manifest["files"].items():
        require(sha(PACKAGE/name)==entry["sha256"] and (PACKAGE/name).stat().st_size==entry["bytes"], "Supplied package changed")
    old=read_json(ROOT/"report/n46/DELIVERY_MANIFEST.json")
    verify_files(ROOT,old["artifact_sha256"])
    require(not audit["inner_labels_read"] and not audit["outer_evaluation_run"] and audit["formal_fits_completed"]==0, "P0 role boundary failed")
    require(not subprocess.run(["git","merge-base","--is-ancestor",PARENT_SHA,"HEAD"],cwd=ROOT).returncode, "Review parent changed")
    require(len(audit["tasks"])==4 and all(t["source_prior_bitwise_matches_supplied_reference"] for t in audit["tasks"]), "Source prior parity missing")
    payload={"status":"PASS","scope":"P0 only; no prediction benefit claim","P0_fully_accepted":True,
             "supplied_tests":supplied,"local_integration_and_parity_tests":local,
             "original_N46_artifacts_hash_matched":len(old["artifact_sha256"]),"source_sha256":audit["source_sha256"],
             "P0_SOURCE_AUDIT_sha256":sha(REPORT/"P0_SOURCE_AUDIT.json"),"P0_formal_fit_count":0,
             "P0_inner_labels_read":False,"outer_evaluation_run":False}
    write_json(REPORT/"P0_DELIVERY_VERIFICATION.json",payload)
    table=[]
    for t in audit["tasks"]:
        table.append(f"| {taskname(t['task'])} | {t['roles']['train']['count']} / {t['roles']['val']['count']} / {t['roles']['inner']['count']} | {t['weight_min']:.5f}–{t['weight_max']:.5f} | {t['gradient_median_ratios']['delta']:.7f} | {t['gradient_median_ratios']['support']:.7f} |")
    text=["# SMHT P0 本地验收报告","","**P0 通过：原包 37 项测试与本地 38 项集成/数值对齐测试全部通过。P0 本身未执行正式 fit 或 inner 评价。**",
          "","原始缺包时的部分审计保存在 p0_partial_6f8aef9c；补齐 ZIP 的三份 Markdown 与此前逐字节一致，10 项 MANIFEST 身份全部通过。",
          "","工程修订 I01_REFERENCE_PARITY 在正式训练前对齐参考实现的直接 FP64 帽基、能量舍入、局部差分掩码归约及乘法顺序。合成 loss/gradient 和四任务真实 source-prior 均对齐。未改变科学公式、alpha=.1、lambda=.001、网格、split 或门槛。",
          "","| task | train / val / inner | 细节权重范围 | 0.1×delta / point 梯度比 | 0.001×support / point 梯度比 |","|---|---:|---:|---:|---:|",*table,
          "","以上梯度只作 source-train 前后向检查，optimizer 更新为 0，未以 inner 调整尺度。源统计与 N46 原始统计逐位相同；train/val/inner ID 互斥，outer 整域剔除，全100圈可见。NPZ 会临时解压整列，不宣称操作系统从未读取 outer 字节；outer 样本不保留、不构造评价 loader。",
          "","flat/hierarchy 参数29,440，宽 MLP58,752；固定128维变换满秩，两者函数空间相同。源实际批次相同 dropout RNG 下初始化一致，转换不消耗 CPU/CUDA RNG。前向只接收可观测前缀；future mask/target/EOL 不作为输入。",
          "","源目标网格投影仅为表示上限诊断，使用各条源轨迹自身标签，不能写作可部署预测。P0 的1402个 task-battery 条目跨任务存在重叠，不是1402个独立电池。",
          "","本轮从头训练全部40个 S0 组合；不复用历史 fit。相同初始权重并不足以证明完整 AdamW/更新路径匹配。执行锁及远端登记必须早于第一轮正式更新。S1、seed3407、outer/Na/Zn 不自动运行。",
          "","优势是原参考数值对齐、强 SOH-only/dense/宽 MLP 控制及明确身份；风险是历史开发暴露、域移位与非随机删失尚在。工程验收置信度高，预测收益必须等待 S0 工件，不由 P0 推定。",
          "","复核：`python scripts/prepare_smht.py`（仅 P0）；`python scripts/verify_smht.py p0`。正式训练开始后不要重跑 P0 覆盖其训练前证据；交付使用 `python scripts/verify_smht.py delivery`。"]
    (REPORT/"SMHT_P0_REPORT.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print({"P0":"PASS","supplied_tests":37,"integration_and_parity_tests":38,"N46_artifacts":len(old["artifact_sha256"])},flush=True)
    return payload


def delivery():
    lock=verify_execution_registration();p0()
    require(lock["P0_SOURCE_AUDIT_sha256"]==sha(REPORT/"P0_SOURCE_AUDIT.json"), "Registered P0 changed")
    barrier=read_json(REPORT/"ALL_SOURCE_SELECTIONS_COMPLETE.json")
    require(barrier["source_selections"]==40 and barrier["execution_lock_sha256"]==sha(EXECUTION_LOCK), "All40 barrier incomplete")
    verify_files(ROOT,barrier["marker_sha256"])
    checks=[];orders={};first_start=math.inf
    for task,sd,variant in itertools.product(TASKS,SEEDS,VARIANTS):
        run=run_path(variant,task,sd);selected=read_json(run/"SELECTED.json");done=read_json(run/"DONE.json")
        require(done["status"]=="COMPLETE", "Incomplete formal fit")
        for marker in (selected,done):
            require(marker["execution_lock_sha256"]==sha(EXECUTION_LOCK), "Different run lock")
            verify_files(run,marker["artifact_sha256"])
        verify_files(ROOT,selected["checkpoint_file_sha256"])
        man=read_json(run/"run_manifest.json");history=read_csv(run/"training_history.csv")
        require(man["status"]=="SOURCE_SELECTION_COMPLETE" and 40<=len(history)<=300, "Budget incomplete")
        require([int(r["epoch"]) for r in history]==list(range(1,len(history)+1)), "Missing training epochs")
        require(man["epochs_executed"]==len(history) and man["source_contract"]==lock["source_contracts"][taskname(task)], "Source identity changed")
        best=min(history,key=lambda r:float(r["source_val_mape_percent"]))
        require(int(best["epoch"])==man["selected_epoch"], "Checkpoint not source-selected argmin")
        if len(history)<300:
            require(len(history)-man["selected_epoch"]>=30 or len(history)==40, "Stopped before registered patience")
        total=sum(int(r["optimizer_steps"]) for r in history)
        require(total==man["optimizer_updates"], "Update count mismatch")
        expected_batches=math.ceil(man["source_contract"]["roles"]["train"]["count"]/32)
        for r in history:
            require(int(r["optimizer_steps"])+int(r["skipped_no_labels_batches"])==expected_batches, "Single-update batch contract failed")
            orderkey=(taskname(task),sd,int(r["epoch"]))
            if orderkey in orders:
                require(orders[orderkey]==r["training_order_sha256"], "Training data order differs across models")
            orders[orderkey]=r["training_order_sha256"]
        states={key:torch.load(ROOT/man[key],map_location="cpu",weights_only=False) for key in ("selected_checkpoint_path","budget40_checkpoint_path","resume_checkpoint_path")}
        chosen=states["selected_checkpoint_path"];budget=states["budget40_checkpoint_path"];resume=states["resume_checkpoint_path"]
        for state in states.values():
            require(state["execution_lock_sha256"]==sha(EXECUTION_LOCK) and state["initial_state_sha256"]==man["initial_state_sha256"], "State lineage mismatch")
        require(tensor_state_sha(chosen["model"])==chosen["state_sha256"]==man["selected_state_sha256"], "Selected tensor identity failed")
        require(chosen["epoch"]==man["selected_epoch"], "Selected epoch mismatch")
        require(budget["epoch"]==int(min(history[:40],key=lambda r:float(r["source_val_mape_percent"]))["epoch"]), "Budget40 selection mismatch")
        require(tensor_state_sha(budget["model"])==budget["state_sha256"], "Budget40 tensor identity failed")
        require(resume["epoch"]==len(history) and resume["updates"]==total, "Resume path incomplete")
        require(len(resume["optimizer"]["state"])==len(resume["optimizer"]["param_groups"][0]["params"]), "Missing optimizer parameter states")
        require(all(int(v["step"].item())==total for v in resume["optimizer"]["state"].values()), "AdamW steps not single batch update")
        parameter=read_json(run/"PARAMETER_AUDIT.json")
        require(parameter["total_parameters"]==parameter["received_gradient_parameters"]==man["parameter_count"], "Unused parameter compensation")
        rows=read_csv(run/"inner_per_battery.csv");identity=read_json(run/"ASSESSMENT_IDENTITY.json")
        expected_ids=set(man["source_contract"]["roles"]["inner"]["ids"])
        for segment in ("full","101_200","201_500","501_1000","1001_plus"):
            require({r["battery_id"] for r in rows if r["segment"]==segment}==expected_ids, "Inner support or segment missing")
        require(len(rows)==5*len(expected_ids), "Duplicate inner rows")
        score=float(np.mean([float(r["mape_percent"]) for r in rows if r["segment"]=="full"]))
        require(abs(score-read_json(run/"inner_metrics.json")["dataset_macro_mape_percent"])<=1e-10, "CSV metrics mismatch")
        require(identity["selected_state_sha256"]==man["selected_state_sha256"] and identity["selected_checkpoint_file_sha256"]==sha(ROOT/man["selected_checkpoint_path"]), "Evaluated checkpoint changed")
        require(identity["barrier_sha256"]==sha(REPORT/"ALL_SOURCE_SELECTIONS_COMPLETE.json") and identity["formal_inner_prediction_passes"]==1, "Assessment identity failed")
        require(man["source_selection_completed_unix"]<=barrier["sealed_before_inner_unix"]<identity["assessment_completed_unix"], "Inner evaluated before all selections sealed")
        require(not identity["outer_evaluation_run"] and not man["inner_used_for_selection"] and not man["inner_used_for_training"], "Role boundary failed")
        first_start=min(first_start,man["source_selection_started_unix"])
        checks.append({"variant":variant,"task":taskname(task),"seed":sd,"epochs":len(history),"updates":total,"selected_epoch":man["selected_epoch"],
                       "selected_tensor_sha256":man["selected_state_sha256"],"budget40_tensor_sha256":budget["state_sha256"],
                       "all_parameters_received_gradients":True,"single_update_count_verified":True,"inner_batteries":len(expected_ids)})
    receipt=read_json(REPORT/"EXECUTION_REMOTE_RECEIPT.json")
    require(receipt["verified_before_first_fit_unix"]<first_start and receipt["formal_fit_count_at_registration"]==0, "Remote registration not prior to training")
    decision=read_json(REPORT/"S0_DECISION.json");verify_files(REPORT,decision["artifact_sha256"])
    replay=read_json(REPORT/"SELECTED_STATE_REPLAY.json")
    require(replay["status"]=="PASS" and replay["models_replayed"]==40 and replay["execution_lock_sha256"]==sha(EXECUTION_LOCK), "Independent selected replay incomplete")
    payload={"status":"PASS","stage":"S0","new_fits_verified":40,"historical_reuse":0,"selected_state_replays":40,
             "execution_lock_sha256":sha(EXECUTION_LOCK),"decision":decision["decision"],"training_order_and_single_updates_verified":True,
             "all40_source_selected_before_inner":True,"outer_evaluation_run":False,"S1_started":False,"third_seed_started":False,
             "selected_state_and_budget40_checks":checks,"formal_inner_passes_per_selected_model":1,"additional_replay_is_diagnostic":True,
             "artifact_sha256":{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(REPORT.glob("S0_*.csv"))},
             "decision_sha256":sha(REPORT/"S0_DECISION.json"),"replay_sha256":sha(REPORT/"SELECTED_STATE_REPLAY.json")}
    write_json(REPORT/"S0_DELIVERY_VERIFICATION.json",payload)
    print({"S0_DELIVERY":"PASS","new_fits":40,"replayed":40,"decision":decision["decision"]},flush=True)
    return payload


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("p0","delivery"),default="p0",nargs="?")
    args=parser.parse_args();p0() if args.action=="p0" else delivery()
