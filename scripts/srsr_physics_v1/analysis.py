"""Locked comparisons, independent array replay and complete negative-result reporting."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from . import data
from .independent_replay import replay_archive, native_values


METRICS=("MAPE","MAE","RMSE")


def csv_write(path,rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summarize(cells,phase,split,arm):
    grouped=defaultdict(list)
    for row in cells:
        grouped[(row["window"],str(row["seed"]),row["domain"])].append(row)
    risk=[]
    for (window,seed,domain),values in grouped.items():
        for metric in METRICS:
            risk.append(dict(phase=phase,split=split,arm=arm,domain=domain,seed=seed,window=window,
                metric=metric,value=float(np.mean([v[metric] for v in values])),n_cells=len(values),
                n_points=sum(v["points"] for v in values),aggregation="battery_equal_within_domain"))
    # Seed risk is averaged within the same observed battery before aggregation.
    averaged=defaultdict(list)
    for row in cells:
        averaged[(row["domain"],row["battery_id"],row["window"])].append(row)
    means=[]
    for (domain,battery,window),values in averaged.items():
        means.append(dict(domain=domain,battery_id=battery,window=window,seed="seed_mean",
            points=values[0]["points"],**{metric:float(np.mean([v[metric] for v in values])) for metric in METRICS}))
    by_domain=defaultdict(list)
    for row in means:
        by_domain[(row["window"],row["domain"])].append(row)
    for (window,domain),values in by_domain.items():
        for metric in METRICS:
            risk.append(dict(phase=phase,split=split,arm=arm,domain=domain,seed="seed_mean",window=window,
                metric=metric,value=float(np.mean([v[metric] for v in values])),n_cells=len(values),
                n_points=sum(v["points"] for v in values),aggregation="seed_within_battery_then_battery_equal"))
    windows=sorted({row["window"] for row in means})
    for seed in sorted({row["seed"] for row in risk}):
        for window in windows:
            for metric in METRICS:
                values=[r for r in risk if r["seed"]==seed and r["window"]==window and r["metric"]==metric]
                if not values:
                    continue
                risk.append(dict(phase=phase,split=split,arm=arm,domain="DOMAIN_MACRO",seed=seed,window=window,
                    metric=metric,value=float(np.mean([v["value"] for v in values])),n_cells=sum(v["n_cells"] for v in values),
                    n_points=sum(v["n_points"] for v in values),aggregation="equal_available_domains"))
    return risk,means


def paired(control,candidate,phase,split,control_name,candidate_name,bootstrap=10000):
    by_base={(r["domain"],r["battery_id"],r["window"]):r for r in control}
    by_new={(r["domain"],r["battery_id"],r["window"]):r for r in candidate}
    if set(by_base)!=set(by_new):
        raise AssertionError("PAIRED_BATTERY_WINDOW_SUPPORT_DIFFERS")
    rng=np.random.default_rng(20261114)
    rows=[]
    private=[]
    windows=sorted({key[2] for key in by_base})
    for window in windows:
        domains=sorted({key[0] for key in by_base if key[2]==window})
        for metric in METRICS:
            domain_gains=[]
            domain_draws=[]
            total=0
            for domain in domains:
                keys=sorted(k for k in by_base if k[0]==domain and k[2]==window)
                values=np.asarray([by_base[k][metric]-by_new[k][metric] for k in keys])
                assert all(by_base[k]["points"]==by_new[k]["points"] for k in keys)
                indices=rng.integers(0,len(values),size=(bootstrap,len(values)))
                draws=values[indices].mean(1)
                domain_draws.append(draws)
                domain_gains.append(float(values.mean()))
                total+=len(values)
                lo,hi=np.quantile(draws,[.025,.975])
                rows.append(dict(phase=phase,split=split,control=control_name,candidate=candidate_name,
                    domain=domain,seed="seed_mean",window=window,metric=metric,gain=float(values.mean()),
                    ci_low=float(lo),ci_high=float(hi),n_pairs=len(values),
                    improvement_fraction=float(np.mean(values>0)),worsening_fraction=float(np.mean(values<0)),
                    aggregation="paired_battery_after_within_battery_seed_mean"))
                for key,gain in zip(keys,values):
                    private.append(dict(domain=domain,battery_id=key[1],window=window,metric=metric,
                        control=control_name,candidate=candidate_name,gain=float(gain)))
            draws=np.stack(domain_draws).mean(0)
            lo,hi=np.quantile(draws,[.025,.975])
            row=dict(phase=phase,split=split,control=control_name,candidate=candidate_name,
                domain="DOMAIN_MACRO",seed="seed_mean",window=window,metric=metric,
                gain=float(np.mean(domain_gains)),ci_low=float(lo),ci_high=float(hi),n_pairs=total,
                positive_domains=int(np.sum(np.asarray(domain_gains)>0)),domains=len(domains),
                aggregation="domain_equal_stratified_paired_battery_bootstrap_after_seed_mean")
            if split=="test" and window=="full" and metric=="MAPE":
                simultaneous=np.quantile(draws,[.0125,.9875])
                row.update(family_two_97p5_ci_low=float(simultaneous[0]),family_two_97p5_ci_high=float(simultaneous[1]))
            rows.append(row)
    return rows,private


def compare_seeds(base,candidate,phase,split,control,candidate_name):
    a={(r["domain"],r["battery_id"],r["window"],r["seed"]):r for r in base}
    b={(r["domain"],r["battery_id"],r["window"],r["seed"]):r for r in candidate}
    assert set(a)==set(b)
    values=defaultdict(list)
    for key in a:
        for metric in METRICS:
            values[(key[0],key[2],key[3],metric)].append(a[key][metric]-b[key][metric])
    rows=[]
    for (domain,window,seed,metric),gains in values.items():
        rows.append(dict(phase=phase,split=split,control=control,candidate=candidate_name,
            domain=domain,seed=seed,window=window,metric=metric,gain=float(np.mean(gains)),
            n_pairs=len(gains),aggregation="paired_battery_within_fitted_seed"))
    return rows


def _curve_diagnostics(binding,spec):
    """Fixed first context and ID-hash source subset, with no target intervention."""
    from . import runtime
    from .model import build
    context=spec["source_inner_contexts"][0]
    pack=data.load(binding,context["name"],context["outer"],"val")
    order=sorted(range(len(pack["ids"])),key=lambda i:hashlib.sha256(str(pack["ids"][i]).encode()).hexdigest())[:8]
    small={key:(value if key=="query_records" else np.asarray(value)[order]) for key,value in pack.items()}
    tensors=runtime.tensor_pack(small,"cuda")
    private=Path(binding["private_root"])
    curves=[]
    for arm in ("R2","F1","F2","F3","F4","F5"):
        unit=next(u for u in spec["development_units"] if u["context"]==context["name"] and u["arm"]==arm)
        model,_=build(arm,2024,runtime.initializer(binding,2024))
        selected=torch.load(private/"fits"/unit["name"]/"selected.pt",map_location="cpu",weights_only=False)
        model.load_state_dict(selected["model"],strict=True)
        model=model.cuda().eval()
        query=np.concatenate(([100],data.QUERY))
        with torch.no_grad():
            out=model(**runtime.inputs(tensors,slice(None)),query_records=query,return_context=True)
        tau=(query-100)/1000.
        curves.append(dict(arm="F0" if arm=="R2" else arm,domain="SOURCE_CONTEXT_HUST",seed=2024,split="source_validation",
            quantity="predicted_SOH",aggregation="source_validation_mean",tau=tau.tolist(),
            values=native_values(out["queries"].cpu().numpy()).mean(0).tolist(),unit="SOH_fraction",cells=len(order)))
        context_out=out["context"]
        if "effective_damage" in context_out:
            state=context_out["effective_damage"].detach().cpu().numpy().mean((0,2))
            quantity="effective_cumulative_increment"
        else:
            state=context_out["future"].detach().cpu().numpy().mean((0,2))
            quantity="latent_state_coordinate_mean"
        curves.append(dict(arm="F0" if arm=="R2" else arm,domain="SOURCE_CONTEXT_HUST",seed=2024,split="source_validation",
            quantity=quantity,aggregation="source_validation_mean",tau=tau.tolist(),values=state.tolist(),
            unit="learned_dimensionless",cells=len(order)))
        del model
        torch.cuda.empty_cache()
    return curves


def run(binding,spec):
    private,public=Path(binding["private_root"]),Path(binding["public_root"])
    seal=data.read(public/"ALL_SOURCE_SELECTIONS_SEALED.json")
    assert seal["status"]=="DONE_WITH_EVIDENCE" and len(seal["new_source_selections"])==108
    output=private/"analysis"
    output.mkdir(parents=True,exist_ok=True)
    candidate=data.read(public/"P3_CANDIDATE_LOCK.json")["selected_arm"]
    evaluations=[data.read(path) for path in (public/"evaluations").glob("*.json")]
    targets=[r for r in evaluations if r["role"]=="test"]
    inners=[r for r in evaluations if r["role"]=="inner"]
    assert len(targets)==90 and len(inners)==48,(len(targets),len(inners))
    fits=[data.read(p) for p in (public/"fits").glob("*.json")]
    assert len(fits)==108 and all(2500<=row["successful_updates"]<=4000 for row in fits)
    bindings=data.read(Path(binding["runtime_root"])/"SOURCE_BINDINGS_FLOW.json")
    original={(row["fold"],row["seed"]):row for row in bindings}
    records=defaultdict(list)
    risks=[]
    independent=[]
    dynamics_support=[]
    private_trajectories=[]
    for receipt in evaluations:
        unit,role=receipt["unit"],receipt["role"]
        if role not in ("inner","test"):
            continue
        if unit["arm"]=="R0" and role=="test":
            old=original[(unit["fold"],unit["seed"])]
            directory=private/"reused_R0"/old["name"]
        else:
            directory=private/"evaluations"/unit["name"]
        archive=directory/(role+".npz")
        receipt_path=public/"evaluations"/(unit["name"]+"__"+role+".json")
        replay=replay_archive(archive,receipt_path,directory/(role+"_cells.json"),return_details=True)
        assert replay["status"]=="PASS",(unit["name"],replay["discrepancies"])
        cells=replay.pop("private_cell_metrics")
        for row in cells:
            row.update(seed=str(unit["seed"]),context=unit["context"])
        phase="P3" if unit["arm"].startswith("F") else "P1"
        records[(phase,role,unit["arm"])].extend(cells)
        independent.append(dict(unit=unit,role=role,**replay))
        with np.load(archive,allow_pickle=False) as arrays:
            queries=arrays["queries"]
            increase=np.diff(queries,axis=1)>1e-6
            dynamics_support.append(dict(phase=phase,split=role,arm=unit["arm"],domain=unit["fold"],seed=unit["seed"],
                cells=len(queries),known_query_edges=increase.size,
                nonmonotonic_edges=int(increase.sum()),nonmonotonic_fraction=float(increase.mean())))
            if role=="test" and unit["seed"]==2024:
                ids=arrays["ids"].astype(str)
                ix=min(range(len(ids)),key=lambda i:hashlib.sha256(ids[i].encode()).hexdigest())
                valid=arrays["score_mask"][ix]
                coordinate=np.arange(101,5001)
                native_truth=native_values(arrays["target_encoded"][ix,100:])
                native_pred=native_values(arrays["prediction"][ix,100:])
                private_trajectories.append(dict(phase=phase,split="target",arm=unit["arm"],domain=unit["fold"],seed=2024,
                    tau=((coordinate-100)/1000.).tolist(),prediction=native_pred.tolist(),
                    truth=np.where(valid[100:],native_truth,0.).tolist(),truth_mask=valid[100:].tolist()))
    for fit in fits:
        archive=private/"fits"/fit["unit"]["name"]/"source_validation.npz"
        receipt_path=public/"fits"/(fit["unit"]["name"]+".json")
        replay=replay_archive(archive,receipt_path)
        assert replay["status"]=="PASS",(fit["unit"]["name"],replay["discrepancies"])
        independent.append(dict(unit=fit["unit"],role="source_selected_validation",**replay))
    means={}
    for (phase,role,arm),cells in list(records.items()):
        rows,average=summarize(cells,phase,role,arm)
        risks.extend(rows)
        means[(phase,role,arm)]=average
    # F0 is an exact alias of the R2 Flow control, without a new fit or prediction.
    for role in ("inner","test"):
        records[("P3",role,"F0")]=records[("P1",role,"R2")]
        means[("P3",role,"F0")]=means[("P1",role,"R2")]
        risks.extend(dict(r,phase="P3",arm="F0") for r in list(risks) if r["phase"]=="P1" and r["split"]==role and r["arm"]=="R2")
    comparisons=[]
    pairs=[]
    planned=[("P1","inner","R1","R2"),("P1","inner","R2","R4"),
        ("P1","inner","R0","R2"),("P1","inner","R1","R3"),
        ("P1","inner","N1","R2"),("P1","inner","N2","R2"),
        ("P1","test","R0","R2"),("P3","test","F0",candidate)]
    planned.extend(("P3","inner","F0",arm) for arm in ("F1","F2","F3","F4","F5"))
    planned.extend((("P3","inner","F1","F2"),("P3","inner","F2","F3"),
                    ("P3","inner","F2","F4"),("P3","inner","F5","F2")))
    for phase,role,control,new in planned:
        result,individual=paired(means[(phase,role,control)],means[(phase,role,new)],phase,role,control,new)
        comparisons.extend(result)
        pairs.extend(dict(r,phase=phase,split=role) for r in individual)
        comparisons.extend(compare_seeds(records[(phase,role,control)],records[(phase,role,new)],phase,role,control,new))
    csv_write(output/"PER_CELL_PAIRED_GAINS.csv",pairs)
    same_cells=[]
    for phase,role,control,new in planned:
        if role!="test":
            continue
        rows=[r for r in pairs if r["phase"]==phase and r["split"]==role and r["control"]==control and r["candidate"]==new and r["metric"]=="MAE"]
        near={(r["domain"],r["battery_id"]):r["gain"] for r in rows if r["window"]=="near"}
        far={(r["domain"],r["battery_id"]):r["gain"] for r in rows if r["window"]=="tail"}
        for domain in spec["folds"]:
            keys=sorted(k for k in set(near)&set(far) if k[0]==domain)
            if not keys:
                same_cells.append(dict(phase=phase,control=control,candidate=new,domain=domain,cells=0,status="NO_COMMON_NEAR_TAIL_SUPPORT"))
                continue
            a,b=np.asarray([near[k] for k in keys]),np.asarray([far[k] for k in keys])
            same_cells.append(dict(phase=phase,control=control,candidate=new,domain=domain,cells=len(keys),
                near_MAE_gain=float(a.mean()),tail_MAE_gain=float(b.mean()),
                both_improved=int(((a>0)&(b>0)).sum()),near_cost_tail_gain=int(((a<0)&(b>0)).sum()),
                near_gain_tail_cost=int(((a>0)&(b<0)).sum()),both_worse=int(((a<0)&(b<0)).sum())))
    leave_one=[]
    for phase,control,new in (("P1","R0","R2"),("P3","F0",candidate)):
        values=[r for r in comparisons if r["phase"]==phase and r["split"]=="test" and r["control"]==control and r["candidate"]==new
                and r["seed"]=="seed_mean" and r["window"]=="full" and r["metric"]=="MAPE" and r["domain"]!="DOMAIN_MACRO"]
        for deleted in spec["folds"]:
            retained=[r for r in values if r["domain"]!=deleted]
            leave_one.append(dict(phase=phase,control=control,candidate=new,descriptively_omitted_domain=deleted,
                remaining_domains=len(retained),MAPE_gain=float(np.mean([r["gain"] for r in retained]))))
    attempts=[]
    attempt_path=public/"PROCESS_ATTEMPTS.jsonl"
    if attempt_path.exists():
        attempts=[json.loads(line) for line in attempt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fit_attempts=[row for row in attempts if row["mode"]=="fit"]
    costs=[]
    for arm in sorted({r["unit"]["arm"] for r in fits}):
        selected=[r for r in fits if r["unit"]["arm"]==arm]
        actual_attempts=[r for r in fit_attempts if r["unit"]["arm"]==arm]
        elapsed=sum(r["wall_seconds"] for r in actual_attempts)
        costs.append(dict(phase="P3" if arm.startswith("F") else "P1",arm=arm,completed_fits=len(selected),
            successful_updates=sum(r["successful_updates"] for r in selected),sample_visits=sum(r["sample_presentations"] for r in selected),
            wall_hours=elapsed/3600.,gpu_hours=elapsed/3600.,
            process_attempts=len(actual_attempts),failed_process_attempts=sum(r["returncode"]!=0 for r in actual_attempts),
            peak_memory_mib=max(r["peak_gpu_allocated_bytes"] or 0 for r in selected)/2**20,
            gpu_hour_scope="assigned_process_wall_time_including_IO_and_shared_GPU_contention"))
    p2=data.read(public/"P2_COMPLETE.json")
    source_gates=[]
    gate_rows=[]
    for name in ("P1_SOURCE_GATES.json","P3_SOURCE_GATES.json"):
        path=public/name
        if path.exists():
            gate=data.read(path)
            source_gates.append(gate)
            for row in gate["comparisons"]:
                gate_rows.append(dict(phase=name[:2],name=row["candidate"]+"_versus_"+row["control"],
                    status="DIRECTIONAL_GO" if row["descriptive_directional_conditions_met"] else "DIRECTIONAL_NO_GO",
                    value=row["macro_MAPE_gain"],threshold="positive_macro_gain_and_at_least3_nonworsening_source_contexts",
                    evidence="source_inner_only;execution_continues_in_both_cases"))
            data.write(public/(name[:2]+"_GO_NOGO.json"),dict(status="RECORDED_WITHOUT_EXECUTION_CONTROL",comparisons=[r for r in gate_rows if r["phase"]==name[:2]],
                scientific_significance_claim=False,business_catastrophe_threshold_available=False))
    full_main=[r for r in comparisons if r["split"]=="test" and r["domain"]=="DOMAIN_MACRO" and r["window"]=="full" and r["metric"]=="MAPE" and r["seed"]=="seed_mean"]
    decisions={}
    for phase,control,new in (("P1","R0","R2"),("P3","F0",candidate)):
        row=next(r for r in full_main if r["phase"]==phase and r["control"]==control and r["candidate"]==new)
        direction="SUPPORTED_CONDITIONAL_MEAN_IMPROVEMENT" if row["gain"]>0 else "NOT_SUPPORTED_IN_THIS_CONFIRMATION"
        domain_results=[r for r in comparisons if r["phase"]==phase and r["split"]=="test" and r["control"]==control and r["candidate"]==new
                        and r["seed"]=="seed_mean" and r["window"]=="full" and r["metric"]=="MAPE" and r["domain"]!="DOMAIN_MACRO"]
        worst=sorted(domain_results,key=lambda r:r["gain"])[:3]
        decisions["P1_R2" if phase=="P1" else "P3_candidate"]=dict(status=direction,
            candidate=new,control=control,MAPE_gain_pp=row["gain"],conditional_CI95=[row["ci_low"],row["ci_high"]],
            positive_domains=row["positive_domains"],domains=row["domains"],
            mechanism_entry="requires_source_operator_repeatability_and_independent_external_cells;full_condition_not_established_here",
            decision=f"{new}相对{control}的十域等权MAPE收益为{row['gain']:.6f}个百分点，正向来源{row['positive_domains']}/{row['domains']}。",
            positive=[f"配对条件95%区间为[{row['ci_low']:.6f}, {row['ci_high']:.6f}]个百分点，方向按原始结果保留。"],
            negative=[f"{r['domain']}的MAPE收益为{r['gain']:.6f}个百分点。" for r in worst],
            unknown=["增加的确定性特征与参数化存在交互，来源工况和健康状态混杂仍需独立数据。",
                     "算子行为及bootstrap支持范围受已暴露域、固定已拟合种子和状态坐标可辨识性限制。"],
            entry_conditions=[dict(name="十域平均预测收益",status="SATISFIED" if row["gain"]>0 else "UNSATISFIED",evidence=f"gain={row['gain']:.6f}pp"),
                              dict(name="独立物理状态真值和严格物理时轴",status="PENDING",evidence="P0认证缺口保留"),
                              dict(name="未知外部来源独立确认",status="PENDING",evidence="现十域存在历史研发曝光")])
    summary=dict(study=spec["study"],status="DONE_WITH_EVIDENCE",target_evaluation_authorized=True,
        counts=dict(planned_new_fits=108,started_new_fits=108,completed_new_fits=108,
            failed_attempts=sum(row["returncode"]!=0 for row in fit_attempts),
            failed_units_at_closure=0,retained_failed_unit_files=len(list((public/"failures").glob("*.json"))),unfinished_new_fits=0,
            debug_updates=8,successful_updates=sum(r["successful_updates"] for r in fits),
            reused_models=30,target_evaluation_units=90,target_evaluation_completed_units=90,
            development_inner_units=48,unstarted_new_fits=0),
        phases={"P0":dict(status="DONE_WITH_EVIDENCE",evidence="23 raw reconstructions and576 prefix traces"),
                "P1":dict(status="DONE_WITH_EVIDENCE",evidence="28 development fits and30 fixedR2 confirmation fits"),
                "P2":dict(status=p2["status"],evidence=f"{p2['completed_models']}/20 source mechanism diagnostics"),
                "P3":dict(status="DONE_WITH_EVIDENCE",evidence=f"20 development fits and30 {candidate} confirmation fits")},
        risks=risks,comparisons=comparisons,cost=costs,gates=gate_rows,decisions=decisions,
        limitations=["48维属于相同VIQ的确定性重表达，名义参数匹配与标量有效梯度容量需要区分。",
            "结构选择与算子诊断来自四个已暴露source-internal上下文，R4等其余配置的十域三种子效果尚无本轮确认。",
            "P3候选按source-only开发结果从五组选择，无效果门槛控制执行。",
            "十域及三个种子存在历史研发曝光，条件区间不覆盖训练随机性、历史搜索和未知新来源。",
            "加工时间与记录编号未认证真实老化时间或物理循环，当前动力学采用有效记录坐标。",
            "真实SOC、SEI、LLI、LAM和温度全队列校准缺独立观测，物理参数辨识Claim保持待证。",
            "EOL/RUL的物理时间与删失合同仍待认证，本轮完整轨迹误差作为直接预测证据。",
            "上游静态容量阈值phase mask及前100保留记录协议的历史限制继续保留。"],
        source_gate_records=source_gates,
        advantages=["同一冻结队列与合法支持，有限矩阵覆盖普通特征融合、职责路由和动力学对照。",
                    "原始幅值、相对变化与质量mask职责均有明确计算路径和梯度记录。"],
        risks_and_costs=["新增参数化、工况混杂、观测坐标和模型状态可辨识性继续影响归因。",
                        "源门槛未达到的阶段仍执行，结论保持真实方向并保留不利来源。"],
        confidence=dict(engineering="high_when_independent_replay_passes",prediction="conditional_on_exposed_fixed_cohort",
                        electrochemical_state_identification="not_established"))
    csv_write(public/"NATIVE_RISKS.csv",risks)
    csv_write(public/"PAIRED_COMPARISONS.csv",comparisons)
    csv_write(public/"SAME_CELL_NEAR_TAIL.csv",same_cells)
    csv_write(public/"DESCRIPTIVE_LEAVE_ONE_DOMAIN.csv",leave_one)
    csv_write(public/"NONMONOTONICITY.csv",dynamics_support)
    csv_write(public/"COMPUTE_COST.csv",costs)
    data.write(public/"INDEPENDENT_ARRAY_REPLAY.json",dict(status="PASS",archives=len(independent),records=independent))
    data.write(public/"FINAL_SUMMARY.json",summary)
    plotdata=dict(eligibility=[],operators=[],dynamics=_curve_diagnostics(binding,spec),trajectories=private_trajectories)
    eligibility_path=Path(binding["runtime_root"])/"P0_DOMAIN_ELIGIBILITY.csv"
    if eligibility_path.exists():
        with eligibility_path.open(encoding="utf-8-sig",newline="") as stream:
            plotdata["eligibility"]=list(csv.DictReader(stream))
    # Only de-identified aggregate rows are admitted to public operator figures.
    for path in (public/"P2").glob("*.json"):
        value=data.read(path)
        for intervention in value.get("intervention_receipts",[]):
            if intervention["diagnosable_cells"]==0:
                continue
            for quantity in ("kernel_absolute_change","retention_absolute_change","write_absolute_change","readout_absolute_change"):
                change=intervention["paired_mean"][quantity]
                if change is None:
                    continue
                plotdata["operators"].append(dict(arm=value["unit"]["arm"],domain=value["unit"]["context"],
                    split="source_validation",quantity=quantity,unit="learned_operator_units",
                    intervention=intervention["intervention"],delta=change,
                    n_cells=intervention["diagnosable_cells"],out_of_distribution_possible=True))
    data.write(output/"PLOTDATA_PRIVATE.json",plotdata)
    data.write(public/"PLOTDATA_AGGREGATE.json",{k:v for k,v in plotdata.items() if k!="trajectories"})
    from .reporting import generate_reports
    report=generate_reports(summary,plotdata,public/"report",public,output/"private_trajectories")
    result=dict(status="DONE_WITH_EVIDENCE" if report["status"]=="DONE" else "PENDING_REPORT_VERIFICATION",
                new_fits=108,target_units=90,independent_arrays=len(independent),report=report)
    data.write(public/"ANALYSIS_COMPLETE.json",result)
    return result
