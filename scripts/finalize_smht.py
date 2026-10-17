"""Recompute frozen SMHT S0 comparisons from complete per-battery artifacts."""
import itertools
import math
import statistics
import numpy as np
from smht_common import *


def paired_bootstrap(per, control, candidate):
    rng=np.random.default_rng(47017);samples=[]
    tasks=list(TASKS)
    differences=[]
    for task in tasks:
        key=taskname(task);ids=sorted(per[(key,SEEDS[0],candidate)])
        differences.append(np.asarray([[per[(key,sd,control)][bid]-per[(key,sd,candidate)][bid] for bid in ids] for sd in SEEDS],dtype=np.float64))
    for _ in range(2000):
        selected_tasks=rng.integers(0,len(tasks),len(tasks));selected_seeds=rng.integers(0,len(SEEDS),len(SEEDS));values=[]
        for task_ix in selected_tasks:
            diff=differences[task_ix];sampled_ids=rng.integers(0,diff.shape[1],diff.shape[1])
            values.append(float(diff[selected_seeds][:,sampled_ids].mean()))
        samples.append(float(np.mean(values)))
    return [float(np.quantile(samples,.025)),float(np.quantile(samples,.975))]


def finalize():
    lock=verify_execution_registration();cell=[];per={};raw={};behavior=[];resources=[];curves=[]
    barrier=read_json(REPORT/"ALL_SOURCE_SELECTIONS_COMPLETE.json")
    if barrier["source_selections"]!=40:
        raise ValueError("Incomplete source selection barrier")
    for task,sd,variant in itertools.product(TASKS,SEEDS,VARIANTS):
        run=run_path(variant,task,sd);done=read_json(run/"DONE.json");selection=read_json(run/"SELECTED.json")
        for marker in (done,selection):
            for path,h in marker["artifact_sha256"].items():
                if sha(run/path)!=h:
                    raise ValueError(f"Changed completed artifact: {run}/{path}")
        man=read_json(run/"run_manifest.json");rows=read_csv(run/"inner_per_battery.csv");full=[r for r in rows if r["segment"]=="full"]
        values={r["battery_id"]:float(r["mape_percent"]) for r in full}
        per[(taskname(task),sd,variant)]=values;raw[(taskname(task),sd,variant)]=rows
        score=float(np.mean(list(values.values())))
        cell.append({"variant":variant,"task":taskname(task),"dataset":task["inner_holdout"],"seed":sd,
                     "mape_percent":score,"battery_count":len(values),"selected_epoch":man["selected_epoch"],
                     "epochs_executed":man["epochs_executed"],"optimizer_updates":man["optimizer_updates"],
                     "parameter_count":man["parameter_count"],"training_seconds":man["source_training_seconds"]})
        for r in read_csv(run/"inner_behavior_diagnostics.csv"):
            behavior.append({"variant":variant,"task":taskname(task),"seed":sd,**r})
        for r in read_csv(run/"inference_cost.csv"):
            resources.append({"variant":variant,"task":taskname(task),"seed":sd,"parameter_count":man["parameter_count"],
                              "training_seconds":man["source_training_seconds"],"training_peak_GPU_allocated_bytes":man["training_peak_GPU_allocated_bytes"],**r})
        for r in read_csv(run/"training_history.csv"):
            curves.append({"variant":variant,"task":taskname(task),"seed":sd,**r})
    summary=[];horizons=[]
    for variant in VARIANTS:
        seed_means=[float(np.mean([r["mape_percent"] for r in cell if r["variant"]==variant and r["seed"]==sd])) for sd in SEEDS]
        summary.append({"variant":variant,"domain_equal_two_seed_mape_percent":float(np.mean(seed_means)),
                        "seed42_macro_mape_percent":seed_means[0],"seed2024_macro_mape_percent":seed_means[1],
                        "sample_sd_across_seed_macro":float(np.std(seed_means,ddof=1)),"completed_fits":8,
                        "parameters":next(r["parameter_count"] for r in cell if r["variant"]==variant)})
        for segment in ("full","101_200","201_500","501_1000","1001_plus"):
            for task,sd in itertools.product(TASKS,SEEDS):
                rr=[r for r in raw[(taskname(task),sd,variant)] if r["segment"]==segment and int(r["valid_points"])>0]
                horizons.append({"variant":variant,"dataset":task["inner_holdout"],"seed":sd,"segment":segment,
                                 "mape_percent":float(np.mean([float(r["mape_percent"]) for r in rr])) if rr else None,
                                 "battery_count":len(rr),"valid_points":sum(int(r["valid_points"]) for r in rr)})
    contrasts=[("H_FULL_vs_"+v,v,"H_FULL") for v in ("F_QUERY","F_DENSE","H0","F_WIDE_DENSE")]
    contrasts += [("F_DENSE_vs_F_QUERY","F_QUERY","F_DENSE"),("H0_vs_F_DENSE","F_DENSE","H0")]
    pair_rows=[];battery_rows=[];effects=[];domain_effects=[]
    for name,control,candidate in contrasts:
        gains=[];domain={};seed_values={sd:[] for sd in SEEDS};unique={}
        for task,sd in itertools.product(TASKS,SEEDS):
            key=taskname(task);a=per[(key,sd,control)];b=per[(key,sd,candidate)]
            if set(a)!=set(b):
                raise ValueError("Unmatched battery support between models")
            gain=float(np.mean([a[x]-b[x] for x in a]));gains.append(gain);domain.setdefault(task["inner_holdout"],[]).append(gain);seed_values[sd].append(gain)
            pair_rows.append({"contrast":name,"control":control,"candidate":candidate,"dataset":task["inner_holdout"],"seed":sd,"gain_pp":gain})
            for bid in a:
                unique.setdefault(bid,[]).append(a[bid]-b[bid]);battery_rows.append({"contrast":name,"dataset":task["inner_holdout"],"seed":sd,"battery_id":bid,"gain_pp":a[bid]-b[bid]})
        domain_means={k:float(np.mean(v)) for k,v in domain.items()};seed_means={str(k):float(np.mean(v)) for k,v in seed_values.items()}
        unique_means={bid:float(np.mean(v)) for bid,v in unique.items()};ci=paired_bootstrap(per,control,candidate)
        effect={"contrast":name,"control":control,"candidate":candidate,"mean_gain_pp":float(np.mean(gains)),
                "positive_task_seed_pairs":sum(g>0 for g in gains),"positive_domain_means":sum(g>0 for g in domain_means.values()),
                "positive_seed_macro_means":sum(g>0 for g in seed_means.values()),"worst_domain_harm_pp":max(0.,-min(domain_means.values())),
                "unique_inner_batteries":len(unique_means),"battery_improved_fraction_after_seed_mean":float(np.mean([g>0 for g in unique_means.values()])),
                "ci95_low_pp":ci[0],"ci95_high_pp":ci[1],"domain_gain_pp":domain_means,"seed_gain_pp":seed_means}
        effects.append(effect)
        for domain,gain in domain_means.items():
            domain_effects.append({"contrast":name,"dataset":domain,"mean_gain_pp":gain})
    lookup={r["contrast"]:r for r in effects};dense=lookup["H_FULL_vs_F_DENSE"]
    checks={"positive_vs_all_three_strong_controls":all(lookup["H_FULL_vs_"+v]["mean_gain_pp"]>0 for v in ("F_QUERY","F_DENSE","F_WIDE_DENSE")),
            "mean_vs_dense_at_least_0_03pp":dense["mean_gain_pp"]>=.03,
            "positive_domains_vs_dense_at_least_three":dense["positive_domain_means"]>=3,
            "both_seed_macro_gains_vs_dense_positive":dense["positive_seed_macro_means"]==2,
            "worst_domain_harm_vs_dense_at_most_0_20pp":dense["worst_domain_harm_pp"]<=.20}
    decision="GO_TO_ABLATION" if all(checks.values()) else "PROMISING_UNCERTAIN" if dense["mean_gain_pp"]>.01 and dense["worst_domain_harm_pp"]<=.20 else "STOP_PRIMARY"
    write_csv(REPORT/"S0_PER_TASK_SEED.csv",cell);write_csv(REPORT/"S0_MODEL_SUMMARY.csv",summary)
    write_csv(REPORT/"S0_HORIZON_SEGMENTS.csv",horizons);write_csv(REPORT/"S0_PAIRED_TASK_SEED_GAINS.csv",pair_rows)
    write_csv(REPORT/"S0_PAIRED_BATTERY_GAINS.csv",battery_rows);write_csv(REPORT/"S0_DOMAIN_GAINS.csv",domain_effects)
    write_csv(REPORT/"S0_EFFECT_SUMMARY.csv",[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in effects])
    behavior_summary=[]
    keys=("detail_energy","well_supported_detail_energy","low_supported_detail_energy","delta16_mse","delta64_mse","delta256_mse","delta512_mse","recovery16_change_mse","curvature64_mse")
    for variant in VARIANTS:
        row={"variant":variant}
        for key in keys:
            task_means=[];supported=0
            for task,sd in itertools.product(TASKS,SEEDS):
                values=[float(r[key]) for r in behavior if r["variant"]==variant and r["task"]==taskname(task) and r["seed"]==sd and r.get(key) not in ("",None)]
                if values:
                    task_means.append(float(np.mean(values)));supported+=len(values)
            row[key]=float(np.mean(task_means)) if task_means else None
            row[key+"_supported_task_seed_cells"]=supported
        behavior_summary.append(row)
    write_csv(REPORT/"S0_BEHAVIOR_DIAGNOSTICS.csv",behavior);write_csv(REPORT/"S0_BEHAVIOR_SUMMARY.csv",behavior_summary)
    write_csv(REPORT/"S0_RESOURCES.csv",resources);write_csv(REPORT/"S0_TRAINING_CURVES.csv",curves)
    result={"status":"S0_COMPLETE","decision":decision,"checks":checks,"fits_completed":40,"new_fits":40,"historical_reuse":0,
            "execution_lock_sha256":sha(EXECUTION_LOCK),"design_sha256":sha(DESIGN_LOCK),"effects":effects,
            "S1_started":False,"third_seed_started":False,"outer_evaluation_run":False,
            "bootstrap":{"repeats":2000,"seed":47017,"paired_domains_cells_seeds":True,
                         "limitation":"Conditional on existing four historically exposed internal tasks and two optimization seeds; not a population independence claim or significance substitute"},
            "artifact_sha256":{p.name:sha(p) for p in REPORT.glob("S0_*.csv")}}
    write_json(REPORT/"S0_DECISION.json",result)
    lines=["# SMHT S0 研究报告","",f"**完成 40/40 个新 fit，决定：{decision}。** 研究仅覆盖四个既有 source-internal task 和 seed42/2024；N46 保持归档，outer/Na/Zn 未评估。","",
           "## 总体结果","","单位为百分数；domain 等权，seed 独立列示。SD 是两个 seed 宏均值的样本标准差，不是 CI。","",
           "| 模型 | seed42 MAPE | seed2024 MAPE | 两 seed 平均 | seed SD | 参数 |","|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['variant']} | {r['seed42_macro_mape_percent']:.6f} | {r['seed2024_macro_mape_percent']:.6f} | {r['domain_equal_two_seed_mape_percent']:.6f} | {r['sample_sd_across_seed_macro']:.6f} | {r['parameters']} |")
    lines += ["","## 主候选的配对证据","","正增益为对照 MAPE − 候选 MAPE，单位 pp。门槛是预注册预算/晋级规则，不能等同于统计显著。","",
              "| 对照 | H_FULL 平均增益 pp | 正 task-seed | 正 domain | 正 seed | 最坏 domain 损害 pp | 改善电池比例 | 配对 CI95 |","|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in effects[:4]:
        lines.append(f"| {r['control']} | {r['mean_gain_pp']:.6f} | {r['positive_task_seed_pairs']}/8 | {r['positive_domain_means']}/4 | {r['positive_seed_macro_means']}/2 | {r['worst_domain_harm_pp']:.6f} | {r['battery_improved_fraction_after_seed_mean']:.1%} | [{r['ci95_low_pp']:.6f}, {r['ci95_high_pp']:.6f}] |")
    lines += ["","## 细节幅度与局部变化诊断","",
              "系数幅度使用 source-prior 高/低权重四分位的对角细节能量代理，包含基能量而不含先验惩罚权重；不是实际曲线幅度或生理机理。恢复使用真实16圈相邻块均值上升的完整支持窗口，曲率使用64圈三块二阶差分，均非标注拐点。表内先电池均值再 task/seed 等权；只聚合有支持条目。","",
              "| 模型 | 低支持细节能量 | 高支持细节能量 | 恢复变化 MSE | 曲率 MSE |","|---|---:|---:|---:|---:|"]
    for r in behavior_summary:
        vals=["NA" if r[k] is None else f"{r[k]:.8g}" for k in ("low_supported_detail_energy","well_supported_detail_energy","recovery16_change_mse","curvature64_mse")]
        lines.append("| "+r["variant"]+" | "+" | ".join(vals)+" |")
    lines += ["","## 训练与资源核验","","| 模型 | 选中 epoch 范围 | 实际 epoch 范围 | 平均训练秒 | batch1 前向毫秒 | batch32 前向毫秒 |","|---|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        vv=[r for r in cell if r["variant"]==variant];tt={b:[float(r["mean_latency_ms"]) for r in resources if r["variant"]==variant and int(r["batch_size"])==b] for b in (1,32)}
        lines.append(f"| {variant} | {min(r['selected_epoch'] for r in vv)}–{max(r['selected_epoch'] for r in vv)} | {min(r['epochs_executed'] for r in vv)}–{max(r['epochs_executed'] for r in vv)} | {np.mean([r['training_seconds'] for r in vv]):.3f} | {np.mean(tt[1]):.5f} | {np.mean(tt[32]):.5f} |")
    lines += ["","AdamW weight decay1e-4 作用于全部可训练参数，两种坐标的惩罚不等价；固定 basis buffer 不训练。history 记录每轮主/辅助项、梯度、更新数与 source-val，budget40 仅按前40轮 source-val 选中并保留权重，未另以 inner 挑选预算。是否欠训练仅由这些轨迹描述，不追加调参。"]
    lines += ["","## 解释和边界","",
              f"Dense 监督相对旧 query 训练的平均增益为 {lookup['F_DENSE_vs_F_QUERY']['mean_gain_pp']:.6f}pp；H0 相对 F_DENSE 的平均增益为 {lookup['H0_vs_F_DENSE']['mean_gain_pp']:.6f}pp。H_FULL 相对 F_DENSE 的总差异必须结合两项控制解读。完整128层次与flat128函数空间相同，不能把优化坐标/正则效应写成新增表达能力。",
              "",
              "S0 尚未运行 H_DELTA/H_SUPPORT/uniform/permuted/F_EQ 等 S1 必要控制。因此即使有总体信号，也不能单独宣称多尺度与支持先验均有效、正确支持位置必要或协同已获证明。所有负域、seed 与分段结果完整保留。",
              "",
              "分段指标仅使用各模型完全相同的合法标签支持，零支持写 NA；见 S0_HORIZON_SEGMENTS.csv。S0_BEHAVIOR_DIAGNOSTICS.csv 记录源先验权重上下四分位的系数能量、完整相邻块变化、恢复代理和局部曲率误差；这些是事后描述，不能命名电化学机理或因果拐点。",
              "",
              "训练更新数、选中/实际 epoch、主/辅助 loss、梯度、一次前向并含固定插值的实测时延和峰值显存分别见 S0_TRAINING_CURVES.csv、S0_PER_TASK_SEED.csv、S0_RESOURCES.csv；时延来自本机GPU实测，不能由参数数目推导加速比。",
              "",
              "本轮全部从相同 seed 的随机 parent 初始化训练；历史 N46 SOH_MLP 只作已有证据背景，没有复制其分数或将旧 fit 计为新训练。40 个模型全部 source-validation 选模结束并登记 barrier 后才开始新的 inner 评价。selected/budget40 权重保留本机 .cache/smht/，Git 只同步哈希与轻量证据，不宣称远端二进制备份。",
              "",
              "优势：强 SOH-only、dense 和宽 MLP 控制、相同信息预算及初始化对齐使总差异可追踪。风险：四域均有历史开发暴露，两个 seed 不足以保证未知域普适性，mask 非随机删失与源/目标变化仍未解决；bootstrap 不能消除这些依赖。工程执行证据的置信度高，方法机制结论限于已完成的对照。",
              "",
              f"下一阶段只给出建议 {decision}，本次不自动运行 S1、第三 seed、outer 或跨化学确认。若简化模型更好，保留其结果；不能将原 H_FULL 机制判为成功。",
              "","## 复核","","执行身份见 SMHT_EXECUTION_LOCK.json 与 EXECUTION_REMOTE_RECEIPT.json；测试、参考等价性与 source-only 诊断见 P0_SOURCE_AUDIT.json。完整逐电池结果在 results/smht/S0，每个 fit 的 SELECTED 与 DONE 均绑定原始哈希。"]
    (REPORT/"SMHT_S0_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print({"status":"S0_COMPLETE","decision":decision,"new_fits":40,"gain_vs_dense_pp":dense["mean_gain_pp"]},flush=True)
    return result


if __name__=="__main__":
    finalize()
