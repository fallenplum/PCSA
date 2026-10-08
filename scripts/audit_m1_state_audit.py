"""Recompute M1 paired gates, preserving all negative cells; no target evaluation."""
import argparse
import csv
from collections import defaultdict
import numpy as np
from m1_common import *


def csv_rows(path):
    with path.open(encoding="utf-8") as f: return list(csv.DictReader(f))


def cell(stage,variant,fold,seed):
    root=run_path(stage,variant,fold,seed)
    result={"stage":stage,"variant":variant,"fold":fold,"seed":seed,"status":"NOT_RUN","mape_percent":None}
    if (root/"COMPLETE.json").exists():
        m,score=verify(root)
        result.update({"status":"COMPLETE","mape_percent":score["dataset_macro_mape_percent"],"selected_epoch":m["selected_epoch"],
            "epochs":m["epochs_ran"],"active_parameters":m["active_trainable_parameters"],"train_wall_s":m["train_wall_s"],
            "peak_allocated_bytes":m["peak_allocated_bytes"],"peak_reserved_bytes":m["peak_reserved_bytes"]})
    elif (root/"run_manifest.json").exists(): result["status"]=read_json(root/"run_manifest.json")["status"]
    return result


def pair_integrity(rows):
    groups=defaultdict(list)
    for r in rows:
        root=run_path(r["stage"],r["variant"],r["fold"],r["seed"])
        groups[(r["fold"],r["seed"])].append((read_json(root/"run_manifest.json"),read_json(root/"training_order_hashes.json")))
    for group in groups.values():
        first,order=group[0]; common=min(len(o) for m,o in group)
        for m,o in group:
            assert m["shared_initial_sha256"]==first["shared_initial_sha256"]
            assert m["optimizer_protocol"]==first["optimizer_protocol"] and m["lineage"]==first["lineage"]
            assert o[:common]==order[:common],"training order changed"
    return {"status":"PASS","paired_groups":len(groups),"source_only":True,"shared_initialization":True,"common_epoch_batch_order":True}


def battery_first(rows):
    result=[]
    for stage,variant,fold in sorted({(r["stage"],r["variant"],r["fold"]) for r in rows}):
        cells=[r for r in rows if (r["stage"],r["variant"],r["fold"])==(stage,variant,fold)]
        by_battery=defaultdict(list)
        for r in cells:
            for b in csv_rows(run_path(stage,variant,fold,r["seed"])/"validation_per_battery.csv"): by_battery[b["battery_id"]].append(b)
        ds=defaultdict(list)
        for bs in by_battery.values():
            assert len(bs)==3 and len({b["dataset"] for b in bs})==1
            ds[bs[0]["dataset"]].append(np.mean([float(b["mape_percent"]) for b in bs]))
        result.append({"stage":stage,"variant":variant,"fold":fold,"battery_first_mape_percent":float(np.mean([np.mean(v) for v in ds.values()])),
            "risk_std_percent":float(np.std([np.mean(v) for v in ds.values()])),"risk_max_percent":float(max(np.mean(v) for v in ds.values())),
            "validation_batteries":len(by_battery)})
    return result


def comparison(rows,means,candidate,baseline,rules):
    pairs=[]
    for seed in (2024,42,3407):
        for fold in FOLDS:
            a=next(r for r in rows if r["variant"]==candidate and r["fold"]==fold and r["seed"]==seed)
            b=next(r for r in rows if r["variant"]==baseline and r["fold"]==fold and r["seed"]==seed)
            pairs.append({"candidate":candidate,"baseline":baseline,"fold":fold,"seed":seed,"gain_pp":b["mape_percent"]-a["mape_percent"]})
    seed_gains={s:float(np.mean([p["gain_pp"] for p in pairs if p["seed"]==s])) for s in (2024,42,3407)}
    fold_gains={f:next(m["battery_first_mape_percent"] for m in means if m["variant"]==baseline and m["fold"]==f)-
        next(m["battery_first_mape_percent"] for m in means if m["variant"]==candidate and m["fold"]==f) for f in FOLDS}
    macro=float(np.mean(list(fold_gains.values())))
    checks={"mean_margin":macro>=rules["minimum_mean_gain_pp"],"positive_pairs":sum(p["gain_pp"]>0 for p in pairs)>=rules["minimum_positive_pairs"],
        "positive_seeds":sum(g>0 for g in seed_gains.values())>=rules["minimum_positive_seed_means"],
        "positive_folds":sum(g>0 for g in fold_gains.values())>=rules["minimum_positive_fold_means"],
        "worst_fold":-min(fold_gains.values())<=rules["maximum_fold_mean_regression_pp"]}
    return {"candidate":candidate,"baseline":baseline,"mean_gain_pp":macro,"positive_pairs":sum(p["gain_pp"]>0 for p in pairs),
        "seed_gains_pp":seed_gains,"fold_gains_pp":fold_gains,"worst_fold_regression_pp":max(0,-min(fold_gains.values())),
        "checks":checks,"pass":all(checks.values()),"pairs":pairs}


def aggregate():
    config=read_json(LOCK); all_rows=[]; result={"P0_all_complete":False,"P1_all_complete":False,"P2_authorized":False,"status":"PARTIAL"}
    for stage in ("P0","P1"):
        rs=[cell(stage,v,f,s) for v in config[stage+"_variants"] for s in config["seeds"] for f in FOLDS]
        write_csv(OUT/f"{stage}_SUMMARY.csv",rs); all_rows.extend(rs)
        complete=all(r["status"]=="COMPLETE" for r in rs); result[stage+"_all_complete"]=complete
        if complete:
            integrity=pair_integrity(rs); means=battery_first(rs); write_csv(OUT/f"{stage}_BATTERY_FIRST_MEANS.csv",means)
            comparisons=[comparison(rs,means,"R2_SPLIT",v,config["P0_gate"]) for v in config["P0_gate"]["comparators"]] if stage=="P0" else [
                comparison(rs,means,a,b,config["P1_gate"]) for a,b in config["P1_gate"]["comparisons"]]
            passed=all(c["pass"] for c in comparisons)
            gate={"status":"PASS" if passed else "NO_GO","integrity":integrity,"comparisons":comparisons,
                "meaning":"development research allocation only; no independent-domain significance or universal necessity claim"}
            write_json(OUT/f"{stage}_GATE.json",gate); result[stage+"_gate"]=gate
    if result["P0_all_complete"] and result["P1_all_complete"]:
        authorized=result["P0_gate"]["status"]==result["P1_gate"]["status"]=="PASS"
        result["P2_authorized"]=authorized
        result["status"]="P2_AUTHORIZED_PENDING_EXECUTION" if authorized else "M1_AUDIT_COMPLETE_P2_NOT_RUN_UPSTREAM_GATE_FAILED"
        write_json(OUT/"P2_GATE.json",{"status":"AUTHORIZED" if authorized else "NOT_RUN_UPSTREAM_GATE_FAILED",
            "P0":result["P0_gate"]["status"],"P1":result["P1_gate"]["status"],"transition_modified":False})
        if not authorized:
            write_json(OUT/"M1_COMPLETION.json",{"status":"COMPLETE","formal_fits":96,"P0":"COMPLETE","P1":"COMPLETE",
                "P2":"NOT_RUN_UPSTREAM_GATE_FAILED","lock_sha256":sha(LOCK),"source_sha256":code_hashes(),
                "complete_marker_sha256":{str(run_path(r['stage'],r['variant'],r['fold'],r['seed']).relative_to(ROOT)).replace('\\','/'):sha(run_path(r['stage'],r['variant'],r['fold'],r['seed'])/"COMPLETE.json") for r in all_rows},
                "outer_test":"SEALED_NOT_RUN"})
    write_json(OUT/"M1_DECISION.json",result)
    report(all_rows,result)
    print({"status":result["status"],"complete_fits":sum(r["status"]=="COMPLETE" for r in all_rows),
        "P0":result.get("P0_gate",{}).get("status"),"P1":result.get("P1_gate",{}).get("status")},flush=True)
    return result


def report(rows,result):
    lines=["# M1.0 — Selective State Necessity and Degradation Information Audit","",f"状态：{result['status']}","",
        "## PLAN","", "核心问题：完整Mamba2路径的收益是否需要跨周期SSM递推；前100周期SOH的确定性趋势摘要是否有显式表示价值。",
        "统计视角检查配对、开发选择和重复电池；模型视角分离局部卷积/SSM carry/读出条件化；工程视角核验官方kernel、混合精度和恢复。",
        "P0四模型×四配置×三种子=48fit；P1四matched readout×四配置×三种子=48fit。每fit最多40epoch，patience10，单GPU。",
        "P0与P1阈值在M1训练前冻结：平均gain至少0.03pp、至少9/12正pair、2/3正seed、3/4正配置、最坏平均回退≤0.15pp。阈值是资源标准，不是显著性/逻辑必要性定理。",
        "P1在P0完成后执行，即使P0 NO_GO仍可做表示归因；P2只有两阶段所有比较均PASS才执行。", "",
        "## EXECUTED","",f"当前已核验{sum(r['status']=='COMPLETE' for r in rows)}/96正式fit。",
        "同M0数据、train-only统计、RAW+SOH、SOH100 anchor、learned position、masked mean、原head、未来query/evaluator；不读取outer/NaZn标签。",
        "R2_SPLIT与R2_NO_SSM都使用官方非融合conv+SSD路径并重新训练。NO_SSM仅将官方scan的seq_idx每cycle分开，conv不重置；16个A_log因不再起作用而冻结，不把它们计为active。",
        "MLP逐token；局部depthwise causal卷积4层k4，总history receptive field13。容量仅按参数搜索，不用标签选择hidden。",
        "P1只在pooled representation后增加相同3->16->256、4416参数的zero-start adapter，不改SSM。ADD=h+(a+tanh(b))/sqrt2；FILM=h+(a*h+tanh(b))/sqrt2。",
        "ZERO和FULL同架构；FULL为N13原20/50/change三描述符。它们已有输入中的确定性变换，不代表新增信息。FILM比较的是读出交互，不能当selective-state机制。", "",
        "|stage|variant|四配置三seed MAPE %|completed|active参数|", "|---|---|---:|---:|---:|"]
    for stage in ("P0","P1"):
        for variant in read_json(LOCK)[stage+"_variants"]:
            rs=[r for r in rows if r["stage"]==stage and r["variant"]==variant and r["status"]=="COMPLETE"]
            value=f"{np.mean([r['mape_percent'] for r in rs]):.6f}" if len(rs)==12 else "UNKNOWN"
            lines.append(f"|{stage}|{variant}|{value}|{len(rs)}/12|{rs[0]['active_parameters'] if rs else 'UNKNOWN'}|")
        if result.get(stage+"_gate"):
            lines += ["",f"## {stage} 配对结论","", "|candidate|baseline|gain pp|positive pairs|gate|", "|---|---|---:|---:|---|"]
            for c in result[stage+"_gate"]["comparisons"]:
                lines.append(f"|{c['candidate']}|{c['baseline']}|{c['mean_gain_pp']:+.6f}|{c['positive_pairs']}/12|{'PASS' if c['pass'] else 'NO_GO'}|")
            lines += ["", "逐seed/fold gain与全部负pair保存在对应GATE.json；所有原始fit与per-battery CSV均保留。"]
    lines += ["", "## DONE / 下一阶段 Go-No-Go", "",f"{result['status']}；P2 authorized={result['P2_authorized']}。",
        "递推必要性只能作当前受控模型和开发协议中的有限判断；若NO_GO，不能声称所有状态模型无价值，但不能据本轮启动复杂状态转移修改。",
        "若信息gate NO_GO，N13历史收益不能自动迁移为Mamba条件化证据。逐描述符zeroing只测训练后敏感性，未做逐特征重训，不得宣称某单信号严格必要。", "",
        "## 优势","", "同输入、共享初始化、容量计数、官方SSD reset及local conv隔离、zero-start feature对照、三seed且门槛冻结。", "",
        "## 劣势（风险）","", "四source-validation配置重复使用56物理电池；开发选择偏差；等参数不等函数类；reset改变状态可用性；趋势adapter只能支持表示/读出交互，不能说明电化学状态或在线update。", "",
        "## 泄漏边界与不能主张的结论","", "future-only targets仅用于合法训练/源验证；query固定物理grid，无EOL；stats source-train。完整NPZ列临时解压后立即只复制source索引，outer不进入Dataset/指标/绘图。",
        "没有新outer LODO、机制物理真值、显著性或通用必要性证明。P1描述符在K100 origin之后仅用读出，未向早期状态灌入其未来SOH。", "",
        "## 拓展思考 / 你可能想知道","", "若局部/无递推控制达到同等性能，应先研究已有可观测信息的表示与读出；性能收益不自动构成状态递推机制证据。",
        "置信度：完成状态与核验结果高；未完成优劣UNKNOWN；跨域泛化低。", ""]
    (ROOT/"report/M1_SELECTIVE_STATE_AUDIT_REPORT.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__": aggregate()
