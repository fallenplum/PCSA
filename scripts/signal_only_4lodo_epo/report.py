"""Finite-budget Chinese research report from sealed outputs and replay checks."""
from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
import numpy as np
from . import common as c
from . import replay

RIDGES = ("RAW_SUMMARY", "PATH_SUMMARY")
KEYS = ("MAPE", "MAE", "RMSE", "point_MAPE", "signed_bias", "level_MSE", "centered_MSE")


def _csv(path, rows):
    names = []
    for row in rows:
        for name in row:
            if name not in names:
                names.append(name)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key) for key in names})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")


def _mean(values):
    return float(sum(values)/len(values)) if values else None


def fold_macro(records, role, phase="seed42"):
    """Mean seeds within each fold, then equal evaluable folds; never pool cells."""
    groups = defaultdict(list)
    for row in records:
        unit = row["unit"]
        if phase == "seed42":
            keep = unit["seed"] in (42, None)
        else:
            keep = unit["arm"] in ("B1", "B3", "B4") and unit["seed"] in (42, 2024, 3407)
        if keep:
            groups[unit["arm"]].append(row)
    result = []
    for arm, entries in sorted(groups.items()):
        for window in replay.WINDOWS:
            folds = defaultdict(list)
            for entry in entries:
                folds[entry["unit"]["fold"]].append(entry[role][window])
            c.require(set(folds) == set(c.FOLDS), "REPORT_INCOMPLETE_FOUR_FOLD_TABLE")
            per_fold = {}
            for fold, values in folds.items():
                # Scoring support is label-defined and fixed across seeds.
                c.require(len({(v["cells"], v["points"]) for v in values}) == 1, "REPORT_SEED_SUPPORT_CHANGED")
                available = [v for v in values if v["MAPE"] is not None]
                per_fold[fold] = {key: _mean([v[key] for v in available]) for key in KEYS}
            evaluated = [v for v in per_fold.values() if v["MAPE"] is not None]
            result.append({"arm": arm, "window": window, "phase": phase,
                "folds_in_scope": 4, "evaluable_folds": len(evaluated),
                "seeds_per_fold": len(next(iter(folds.values()))),
                "sum_cells_per_fold_once": sum(v[0]["cells"] for v in folds.values()),
                "sum_points_per_fold_once": sum(v[0]["points"] for v in folds.values()),
                **{key: _mean([v[key] for v in evaluated]) for key in KEYS}})
    return result


def _macro(rows, key):
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append(row[key])
    return _mean([_mean(values) for values in by_domain.values()])


def _paired_one(candidate, control, *, role, fold, seed, arm, window, phase):
    left = {row["battery_id"]: row for row in candidate if row["window"] == window}
    right = {row["battery_id"]: row for row in control if row["window"] == window}
    c.require(set(left) == set(right), "REPORT_PAIRED_WINDOW_SUPPORT_CHANGED")
    names = sorted(left)
    improved = sum(right[name]["MAPE"]-left[name]["MAPE"] > 1e-12 for name in names)
    worsened = sum(right[name]["MAPE"]-left[name]["MAPE"] < -1e-12 for name in names)
    base, model = [right[name] for name in names], [left[name] for name in names]
    base_mape, model_mape = _macro(base, "MAPE"), _macro(model, "MAPE")
    return {"role": role, "phase": phase, "fold": fold, "seed": seed, "control": arm, "window": window,
        "paired_cells": len(names), "points": sum(row["points"] for row in model),
        "improved_cells_MAPE": improved, "worsened_cells_MAPE": worsened, "tied_cells_MAPE": len(names)-improved-worsened,
        "cell_improvement_fraction_MAPE": improved/len(names) if names else None,
        "control_MAPE": base_mape, "candidate_MAPE": model_mape,
        "MAPE_gain": None if not names else base_mape-model_mape,
        "relative_MAPE_gain": None if not names or base_mape == 0 else (base_mape-model_mape)/base_mape,
        **{key+"_gain": None if not names else _macro(base,key)-_macro(model,key)
           for key in ("MAE","RMSE","level_MSE","centered_MSE")},
        "control_signed_bias": _macro(base,"signed_bias"), "candidate_signed_bias": _macro(model,"signed_bias"),
        "tie_tolerance": 1e-12}


def _joint_one(candidate, control, *, role, fold, seed, arm, far, phase):
    lookup = lambda rows, window: {r["battery_id"]: r for r in rows if r["window"] == window}
    cn, cf, bn, bf = lookup(candidate,"near"), lookup(candidate,far), lookup(control,"near"), lookup(control,far)
    c.require(set(cn) == set(bn) and set(cf) == set(bf), "REPORT_JOINT_SUPPORT_CHANGED")
    names = sorted(set(cn)&set(cf))
    near_gain = np.array([bn[n]["MAE"]-cn[n]["MAE"] for n in names])
    far_gain = np.array([bf[n]["MAE"]-cf[n]["MAE"] for n in names])
    return {"role": role, "phase": phase, "fold": fold, "seed": seed, "control": arm,
        "near_window": "near", "far_window": far, "joint_cells": len(names),
        "near_points": sum(cn[n]["points"] for n in names), "far_points": sum(cf[n]["points"] for n in names),
        "both_MAE_improved": int(((near_gain>1e-12)&(far_gain>1e-12)).sum()),
        "near_improved_far_worse": int(((near_gain>1e-12)&(far_gain< -1e-12)).sum()),
        "near_worse_far_improved": int(((near_gain< -1e-12)&(far_gain>1e-12)).sum()),
        "both_MAE_worse": int(((near_gain< -1e-12)&(far_gain< -1e-12)).sum()),
        "near_MAE_gain_same_cells": None if not names else _macro([bn[n] for n in names],"MAE")-_macro([cn[n] for n in names],"MAE"),
        "far_MAE_gain_same_cells": None if not names else _macro([bf[n] for n in names],"MAE")-_macro([cf[n] for n in names],"MAE"),
        "ties_or_mixed_zero": int(((np.abs(near_gain)<=1e-12)|(np.abs(far_gain)<=1e-12)).sum()),
        "tie_tolerance": 1e-12}


def paired_tables(per_cell, confirmation):
    paired, joint = [], []
    scopes = [("seed42", (42,), ("B0","B1","B2","B4",*RIDGES))]
    if confirmation:
        scopes.append(("three_seed_confirmation", (42,2024,3407), ("B1","B4")))
    for phase,seeds,controls in scopes:
        for role in ("source_validation", "target_test"):
            for fold in c.FOLDS:
                for seed in seeds:
                    candidate = per_cell[role][f"{fold}_B3_seed{seed}"]
                    for control in controls:
                        name = f"{fold}_{control}" if control in RIDGES else f"{fold}_{control}_seed{seed}"
                        baseline = per_cell[role][name]
                        kwargs = dict(role=role,fold=fold,seed=seed,arm=control,phase=phase)
                        paired.extend(_paired_one(candidate,baseline,window=window,**kwargs) for window in replay.WINDOWS)
                        joint.extend(_joint_one(candidate,baseline,far=far,**kwargs) for far in ("far800","far1000"))
    return paired,joint


def confirmation_evidence(source_records):
    """Post-confirmation interpretation from SOURCE_VAL only, not a new budget gate."""
    lookup = {row["unit"]["name"]:row["scores"]["full"] for row in source_records}
    comparisons = {}
    for control in ("B1","B4"):
        contexts = []
        for fold in c.FOLDS:
            candidate = [lookup[f"{fold}_B3_seed{seed}"] for seed in (42,2024,3407)]
            baseline = [lookup[f"{fold}_{control}_seed{seed}"] for seed in (42,2024,3407)]
            contexts.append({"fold":fold,"candidate_MAPE":_mean([v["MAPE"] for v in candidate]),
                "control_MAPE":_mean([v["MAPE"] for v in baseline]),
                "MAPE_gain":_mean([b["MAPE"]-a["MAPE"] for a,b in zip(candidate,baseline)]),
                "native_MAE_gain":_mean([b["MAE"]-a["MAE"] for a,b in zip(candidate,baseline)])})
        gain=_mean([row["MAPE_gain"] for row in contexts])
        positive=sum(row["MAPE_gain"]>0 for row in contexts)
        seed_directions=[]
        for seed in (42,2024,3407):
            seed_gain=_mean([lookup[f"{fold}_{control}_seed{seed}"]["MAPE"]-
                            lookup[f"{fold}_B3_seed{seed}"]["MAPE"] for fold in c.FOLDS])
            seed_directions.append({"seed":seed,"four_fold_MAPE_gain":seed_gain})
        comparisons[control]={"contexts":contexts,"four_fold_MAPE_gain":gain,
            "four_fold_native_MAE_gain":_mean([row["native_MAE_gain"] for row in contexts]),
            "positive_contexts_MAPE":positive,"seed_directions":seed_directions,
            "limited_retention_supported":gain>0 and positive>=3}
    return {"basis":"SOURCE_VAL_only_three_seed_mean_within_fold_then_four_fold_equal_macro",
        "purpose":"Interpretation_after_fixed_confirmation; not_a_new_training_or_target_gate",
        "comparisons":comparisons,
        "limited_operator_candidate_supported":all(row["limited_retention_supported"] for row in comparisons.values())}


def _format(value, digits=6):
    if value is None:
        return "不可评估"
    return f"{value:.3e}" if value != 0 and abs(value) < 1e-5 else f"{value:.{digits}f}"


def _table(rows, columns):
    lines = ["| "+" | ".join(label for _,label in columns)+" |", "| "+" | ".join("---" for _ in columns)+" |"]
    for row in rows:
        lines.append("| "+" | ".join(_format(row.get(key)) if row.get(key) is None or isinstance(row.get(key),float)
                     else str(row.get(key,"")) for key,_ in columns)+" |")
    return "\n".join(lines)


def generate():
    """Require all sealed fits and independent replay, then emit final outputs."""
    gate_path, target_path, seal_path = (c.PUBLIC/name for name in
        ("SOURCE_RESOURCE_GATE.json","TARGET_RESULTS.json","SOURCE_SELECTION_SEAL.json"))
    gate, records, seal = c.read(gate_path), c.read(target_path), c.read(seal_path)
    verified = c.read(c.PUBLIC/"INDEPENDENT_REPLAY.json")
    c.require(verified["status"] == "PASS" and verified["target_results_sha256"] == c.sha(target_path)
              and verified["source_selection_seal_sha256"] == c.sha(seal_path)
              and verified["source_gate_sha256"] == c.sha(gate_path)
              and verified["experiment_lock_sha256"] == c.sha(c.LOCK), "REPORT_REQUIRES_CURRENT_INDEPENDENT_REPLAY")
    private_path = c.PRIVATE/"replay"/"PER_CELL_METRICS.json"
    c.require(c.sha(private_path) == verified["private_cell_metric_archive_sha256"], "REPORT_PRIVATE_CELL_REPLAY_CHANGED")
    per_cell = c.read(private_path)
    neural,ridge_units = replay.expected_names(gate)
    c.require({r["unit"]["name"] for r in records} == {u["name"] for u in neural+ridge_units}, "REPORT_EXPECTED_UNIT_SET")
    sources, costs, compare = [],[],[]
    for row in records:
        unit = row["unit"]
        _, receipt = replay.source_receipt(unit)
        sources.append({"unit": unit, "scores": receipt["source_validation"]})
        costs.append({"unit": unit["name"], "fold": unit["fold"], "arm": unit["arm"], "seed": unit["seed"],
            "family": row["family"], "status": receipt["status"],
            "epochs_completed": receipt.get("epochs_completed",0), "selected_epoch": receipt.get("selected_epoch"),
            "optimizer_updates": receipt.get("optimizer_updates",0), "alpha_candidates": len(receipt.get("alphas",[])),
            "selected_alpha": receipt.get("selected_alpha"), "EIGH_calls": receipt.get("EIGH_calls",0),
            "registered_parameters": receipt.get("build",{}).get("parameters")})
        for role,score in (("SOURCE_VAL",receipt["source_validation"]),("TARGET_TEST",row["scores"]),("TARGET_LEGACY_MASK_REPLAY",row["legacy_scores"])):
            for window,metric in score.items():
                compare.append({"role": role,"scope":"fold_seed","fold":unit["fold"],"arm":unit["arm"],
                    "seed":unit["seed"],"window":window,"cells":metric["cells"],"points":metric["points"],
                    "evaluable_sources":metric["source_count"],**{key:metric[key] for key in KEYS}})
    target_macro = fold_macro(records,"scores")
    legacy_macro = fold_macro(records,"legacy_scores")
    source_macro = fold_macro(sources,"scores")
    confirmation = gate["status"] == "RUN"
    confirmation_macro = fold_macro(records,"scores","three_seed_confirmation") if confirmation else []
    source_confirmation = fold_macro(sources,"scores","three_seed_confirmation") if confirmation else []
    confirmation_summary = confirmation_evidence(sources) if confirmation else None
    for role,table in (("SOURCE_VAL",source_macro),("TARGET_TEST",target_macro),("TARGET_LEGACY_MASK_REPLAY",legacy_macro),
                       ("TARGET_TEST",confirmation_macro),("SOURCE_VAL",source_confirmation)):
        for row in table:
            compare.append({"role":role,"scope":"equal_fold_macro",**row})
    paired,joint = paired_tables(per_cell,confirmation)
    _csv(c.PUBLIC/"COMPARE.csv",compare)
    _csv(c.PUBLIC/"PAIRED_CELL_GAINS.csv",paired)
    _csv(c.PUBLIC/"SAME_CELL_NEAR_FAR.csv",joint)
    _csv(c.PUBLIC/"TRAINING_LEDGER.csv",costs)
    c.write(c.PUBLIC/"FOUR_FOLD_SUMMARIES.json",{"primary_seed42":target_macro,"source_seed42":source_macro,
        "legacy_mask_seed42":legacy_macro,"confirmation_three_seed":confirmation_macro,
        "source_confirmation_three_seed":source_confirmation,
        "aggregation":"Seeds within fold, then equal evaluable folds. Point MAPEs are separate; repeated seeds are not new batteries."})
    full = [r for r in target_macro if r["window"] == "full"]
    source_full = [r for r in source_macro if r["window"] == "full"]
    summary_lookup = {r["arm"]:r for r in full}
    candidate = summary_lookup["B3"]
    effects = []
    for control in ("B0","B1","B2","B4",*RIDGES):
        baseline = summary_lookup[control]
        selected = [r for r in paired if r["role"]=="target_test" and r["phase"]=="seed42"
                    and r["control"]==control and r["window"]=="full"]
        effects.append({"control":control,"candidate_MAPE":candidate["MAPE"],"control_MAPE":baseline["MAPE"],
            "four_fold_MAPE_gain":baseline["MAPE"]-candidate["MAPE"],
            "four_fold_native_MAE_gain":baseline["MAE"]-candidate["MAE"],
            "positive_contexts_MAPE":sum(r["MAPE_gain"]>0 for r in selected),
            "improved_cell_instances_MAPE":sum(r["improved_cells_MAPE"] for r in selected),
            "paired_cell_instances":sum(r["paired_cells"] for r in selected)})
    primary_decision = ("STOP_EPO_OPERATOR_EXPANSION" if not confirmation else
        "KEEP_EPO_AS_LIMITED_OPERATOR_CANDIDATE_PENDING_STRONG_BASELINES" if confirmation_summary["limited_operator_candidate_supported"]
        else "DO_NOT_PROMOTE_EPO_AFTER_CONFIRMATION")
    decision = {"status":"COMPLETE","study":c.STAGE,
        "primary_decision":primary_decision,
        "architecture_decision_basis":"SOURCE_VAL_only; no_held_out_transfer_scores",
        "confirmation_evidence":confirmation_summary,
        "evidence_conclusion":"Source_gate_not_met; stop_operator_expansion_regardless_of_local_test_gains" if not confirmation
            else "Three_seed_source_validation_supports_only_a_limited_operator_candidate_pending_fair_strong_baselines"
            if confirmation_summary["limited_operator_candidate_supported"] else "Initial_source_gate_did_not_survive_three_seed_source_confirmation",
        "source_only_confirmation_gate":gate["status"],"target_results_used_to_change_structure_or_budget":False,
        "completed_neural_fits":len(neural),"failed_neural_fits":0,"unstarted_authorized_neural_fits":0,
        "conditional_confirmation_fits_not_started":0 if confirmation else 24,
        "completed_ridge_grids":len(ridge_units),"ridge_alpha_candidates":9*len(ridge_units),
        "formal_optimizer_updates":sum(r["optimizer_updates"] for r in costs),
        "formal_epochs":sum(r["epochs_completed"] for r in costs),
        "additional_six_baseline_adaptation_fits_needed":24,"additional_six_baseline_fits_started":0,
        "primary_seed42_effects":effects,"source_gate":gate,
        "information_budget":"VIQ_and_observation_support_only; no_observed_SOH_or_metadata_input; learned_intercept",
        "label_contract":"Original_encoded_label_values; common_capacity_observation_support_mask; FP32_native_conversion",
        "historical_target_exposure":True,"physical_cycle_semantics_certified":False,
        "new_domain_blind_generalization_proven":False,"physical_causality_proven":False,
        "novelty_or_CCF_acceptance_proven":False,"stop_after_this_study":True,
        "confidence":{"execution_and_metric_replay":"high","mechanism_attribution_beyond_matched_operators":"limited","unknown_conditions_and_physical_state":"not_established"},
        "experiment_lock_sha256":c.sha(c.LOCK),"independent_replay_sha256":c.sha(c.PUBLIC/"INDEPENDENT_REPLAY.json")}
    c.write(c.PUBLIC/"DECISION.json",decision)
    finite = lambda value: "不可评估" if value is None else _format(value)
    display_columns = [("arm","模型"),("MAPE","电池宏MAPE(%)"),("MAE","native MAE"),("RMSE","native RMSE"),
                       ("point_MAPE","各折点加权MAPE再等权"),("sum_cells_per_fold_once","每折支持电池数之和")]
    paragraphs = ["# 严格信号四域 LODO 与 EPO-Mamba：最终研究报告", "",
        "本轮已完成所有获准单元和独立复算。主要决定：**"+decision["primary_decision"]+"**。该决定遵循预登记 source-validation 门槛；目标结果用于封存后的描述，不用于改结构、重抽划分或追加预算。", "",
        "## 实际执行与信息边界", "",
        f"完成神经训练{len(neural)}次，失败0，已获准但未启动0；完成Ridge固定网格8组、alpha候选72个。神经优化器更新共{decision['formal_optimizer_updates']}次、训练epoch合计{decision['formal_epochs']}。"
        +("source门槛通过，另24次确认已包含于上述数量。" if confirmation else "source门槛未通过，条件式24次确认未启动，不记为训练失败。"), "",
        "输入为前100条provided records的V/I/Q与观测支持，未认证为仪器真实物理循环。推理不读取SOH、真实SOH100、化学/温度/额定容量/协议/来源ID；学习截距的第100条容量标签仅在source的capacity_state==1时用于监督。上游相位构建仍继承静态额定容量阈值，不能声称从完全无元数据的原始波形独立构造。", "",
        "四目标域为HUST、RWTH、ISU_ILCC、MATR。每折source池为其余九来源，source-validation按原manifest有七来源；CALCE/UL_PUR小来源全部进入train。旧标签数值、cohort、split保留，容量观测支持修订会使部分有效评分终点提前。旧mask重放是敏感性结果，不是旧六baseline同信息重训。", "",
        "## 四折主结果：seed42", "",
        "先在电池内计算native指标，再在来源内宏平均；目标每折只有一个来源，最后四折等权。RMSE是逐电池RMSE的宏均值。点加权MAPE单独列出；checkpoint/alpha选模使用source-validation全未来点加权MAPE，与主表电池宏MAPE不同。", "",
        _table(full,display_columns), "",
        "## Source-validation 与进入条件", "", _table(source_full,display_columns), "",
        "B3必须同时对B1和B4达到平均相对MAPE改善≥2%、native MAE改善≥0.0005、至少3/4 context方向正、最差context不劣于−5%。实际 source-only 决定为 **"+gate["status"]+"**。", ""]
    for control, entry in gate["comparisons"].items():
        paragraphs.extend([f"对{control}：平均相对MAPE改善{_format(100*entry['mean_relative_MAPE_improvement'])}%，MAE改善{_format(entry['mean_native_MAE_improvement'])}，正向{entry['positive_contexts']}/4，最差相对改善{_format(100*entry['worst_relative_MAPE_improvement'])}%，通过={entry['PASS']}。", ""])
    paragraphs.extend(["source与目标端的定量反例分别列在下面，仅包含B1/B4及两Ridge的全轨迹MAPE恶化项。其余方向、全部fold和窗口仍保留于完整CSV；没有用反例决定追加实验。", ""])
    for role,label in (("source_validation","SOURCE_VAL"),("target_test","TARGET_TEST")):
        negative=[r for r in paired if r["role"]==role and r["phase"]=="seed42" and r["window"]=="full"
                  and r["control"] in ("B1","B4",*RIDGES) and r["MAPE_gain"]<0]
        paragraphs.extend(["### "+label+" 反例", ""])
        if negative:
            paragraphs.extend([_table(negative,[("fold","context/目标域"),("control","对照"),
                ("control_MAPE","对照MAPE%"),("candidate_MAPE","B3 MAPE%"),("MAPE_gain","改善百分点，负值为恶化"),
                ("MAE_gain","native MAE改善"),("improved_cells_MAPE","改善电池"),("paired_cells","配对电池")]), ""])
        else:
            inspected=[r for r in paired if r["role"]==role and r["phase"]=="seed42" and r["window"]=="full"
                       and r["control"] in ("B1","B4",*RIDGES)]
            worst=min(inspected,key=lambda r:r["MAPE_gain"])
            paragraphs.extend([f"这些注册比较没有全轨迹宏MAPE负向context；最小改善是{worst['fold']}对{worst['control']}的{_format(worst['MAPE_gain'])}个百分点。仍需检查MAE、固定窗口及逐电池恶化，不能把宏均值正向称为每块电池改善。", ""])
    paragraphs.extend(["## B3 的匹配比较、反例与逐电池比例", "",
        "下表为四fold等权主指标的改善；正值有利于B3。电池计数只用于报告覆盖和改善比例，不替代四域宏指标。", "",
        _table(effects,[("control","对照"),("four_fold_MAPE_gain","MAPE改善百分点"),("four_fold_native_MAE_gain","MAE改善"),
                       ("positive_contexts_MAPE","正向context数/4"),("improved_cell_instances_MAPE","改善电池数"),("paired_cell_instances","配对电池数")]), "",
        "每fold/seed/window的支持、恶化与持平数量见PAIRED_CELL_GAINS.csv。重复种子属于同一电池的重复拟合，不能当作独立电池扩充样本。B3对B1分离普通路径特征与算子，B3对B4保留面积输入而改变面积进入转移的方式；B2共同参数初值一致但少72个活跃生成元参数，不能称完全相同函数类。", "",
        f"路径表征对照B1相对B0：目标四fold等权MAPE改善{_format(summary_lookup['B0']['MAPE']-summary_lookup['B1']['MAPE'])}个百分点，native MAE改善{_format(summary_lookup['B0']['MAE']-summary_lookup['B1']['MAE'])}。这是整体路径前端替换的效果，不能自动归于面积或新的状态算子。", "",
        "B3对B4是面积进入转移的最直接结构比较；B3对B2同时引入旋转通道与72个活跃参数。B3对B1还包含受约束写入、局部参数化和普通Mamba卷积路径的变化，不能把这一对的全部差异归于单个经典矩阵性质。两Ridge是同部署信息的低成本特征控制；它们没有神经Flow的截距辅助损失和非线性优化，不能单凭两者差值唯一归因于非线性。", "",
        "## 近远端与水平/残余代价", "",
        "近端101–200、远端501–800和501–1000以记录坐标定义。SAME_CELL_NEAR_FAR.csv仅在同时支持近/远窗口的同一批电池上配对，明确同时改善、近好远坏、近坏远好和同时恶化数量；没有使用不同队列均值推出单电池冲突。空窗口记不可评估，不记零误差。", ""])
    joint_main = [r for r in joint if r["role"]=="target_test" and r["phase"]=="seed42" and r["control"] in ("B1","B4") and r["far_window"]=="far1000"]
    paragraphs.extend([_table(joint_main,[("fold","目标域"),("control","对照"),("joint_cells","同电池支持数"),
        ("near_MAE_gain_same_cells","近端MAE改善"),("far_MAE_gain_same_cells","远端MAE改善"),
        ("near_improved_far_worse","近好远坏电池"),("near_worse_far_improved","近坏远好电池")]), "",
        "整条支持轨迹的逐电池误差均值平方定义为level_MSE，去除该均值后的误差方差定义为centered_MSE；两者相加等于该电池MSE。它们不是物理退化成分，不能把宏RMSE的平方当作同一分解，也不能把MAE加性分解。", ""])
    level_rows = [r for r in paired if r["role"]=="target_test" and r["phase"]=="seed42" and r["window"]=="full" and r["control"] in ("B1","B4")]
    paragraphs.extend([_table(level_rows,[("fold","目标域"),("control","对照"),("paired_cells","电池"),
        ("control_signed_bias","对照有符号偏差"),("candidate_signed_bias","B3有符号偏差"),
        ("level_MSE_gain","水平MSE改善"),("centered_MSE_gain","去均值残余MSE改善")]), ""])
    if confirmation:
        paragraphs.extend(["## 三种子确认", "",
            "本部分仅含B1/B3/B4的42、2024、3407。先在每个fold内等权种子，再等权四fold；不与单种子B0/B2或确定性Ridge混成额外容量/泛化证据。",
            "", "SOURCE_VAL：", "",_table([r for r in source_confirmation if r["window"]=="full"],display_columns), "",
            "以下保留判断仅描述已完成确认结果：三种子source-validation平均后，B3对B1/B4两者均须全轨迹宏MAPE正向且至少3/4 context同向，才保留为有限算子候选。它不是新增训练门槛，不由目标分数决定，也不触发新预算。", ""])
        for control,value in confirmation_summary["comparisons"].items():
            paragraphs.extend([f"对{control}：三种子SOURCE_VAL四fold平均MAPE改善{_format(value['four_fold_MAPE_gain'])}个百分点，MAE改善{_format(value['four_fold_native_MAE_gain'])}，正向{value['positive_contexts_MAPE']}/4。", "",
                _table(value["seed_directions"],[("seed","种子"),("four_fold_MAPE_gain","SOURCE_VAL四fold MAPE改善百分点")]), ""])
        paragraphs.extend(["TARGET_TEST仅描述迁移：", "",_table([r for r in confirmation_macro if r["window"]=="full"],display_columns), ""])
    paragraphs.extend(["## 原mask公式重放与历史基线边界", "",
        "原mask重放仍只评价本轮selected预测，不重选、不重训。它与容量支持主表使用同一预测，能描述评分支持敏感性，不能证明标签加工风险抵消。", "",
        _table([r for r in legacy_macro if r["window"]=="full"],display_columns), "",
        "六个旧baseline均不满足本轮完整输入/预处理/支持等价性。BASELINE_REUSE_STATUS.csv逐项列出六模型×四fold×seed42的24次最小必要适配重训；它们不在本轮20次/条件44次预算内，尚未启动，并单列适配成本。本轮两种Ridge和B0是同信息控制，但不能据此声称超越全部六个强baseline。", "",
        "## 已排除和尚未排除的解释", "",
        "已工程排除：本轮模型间显式SOH/元数据输入差异、target scaler拟合、未来长度归一化query、B3/B4参数数与初值差异、同role标签/评分支持差异，以及用目标分数决定补种子。独立复算核对了保存的query插值、FP32 native转换、全部窗口、来源宏/点宏、Ridge选模和source gate。", "",
        "尚未排除：几何特征与优化/容量的交互、非融合矩阵指数的算力成本、未知工况和材料差异、上游测量及重采样支持、未知物理电池别名、有限目标域与历史开发曝光。数学有界性约束局部隐藏状态，不能直接保证最终SOH误差、输入扰动收缩或唯一物理退化状态可识别。", "",
        "优势是算子位置明确、特征/面积入算子/写入对照可区分且预算封存；劣势是矩阵指数额外开销和信息不可辨识性可能限制实用收益。执行身份与复算置信度高；未知条件泛化、唯一机制归因、论文新颖性和CCF B/A接受水平尚未建立。", "",
        "## 可以写与不能写", "",
        "可以写：在本轮明确的严格信号合同、合法容量支持及四个已暴露目标域上，各匹配控制的实际指标、反例和资源门槛结果；同一折线路径共线插点不变性及条件局部状态界。只有B3对B1/B4的实际方向支持时，才能把算子独立增量列为受限证据。", "",
        "不能写：首次签名+电池、普通Mamba不懂顺序、恢复真实LLI/LAM/温度、任意采样或工况不变、独立盲测泛化、优于未适配六baseline，或已达到CCF B/A录用标准。", "",
        "## 本轮后续决定", "",
        ("source门槛未满足，停止扩大EPO算子、block、签名阶数或谱以救援。目标端即使存在局部改善，也不回溯改写准入决定。" if not confirmation
         else "三种子SOURCE_VAL确认支持将EPO保留为有限算子候选，须先补足同信息强baseline比较，不能直接写成跨域稳定机制或论文级突破；本轮44次神经预算到此停止，不自动追加训练。"
         if confirmation_summary["limited_operator_candidate_supported"] else
         "初始source门槛通过，但三种子SOURCE_VAL确认未同时支持B3对B1和B4的全轨迹宏改善及多数context同向；不晋级EPO。本轮44次预算到此停止，目标端局部好结果不改写架构决定。"), "",
        f"独立复算：{verified['checks']}项检查通过，最大数值差{verified['maximum_numeric_difference']:.3g}。逐电池预测/标签/mask、checkpoint、scaler和历史仅在私有工件保留；远端仅发布代码、配置、测试与聚合结果。", ""])
    c.REPORT.mkdir(parents=True,exist_ok=True)
    (c.REPORT/"MAIN_REPORT.md").write_text("\n".join(paragraphs),encoding="utf-8",newline="\n")
    files = [c.REPORT/"MAIN_REPORT.md",c.PUBLIC/"COMPARE.csv",c.PUBLIC/"PAIRED_CELL_GAINS.csv",c.PUBLIC/"SAME_CELL_NEAR_FAR.csv",
             c.PUBLIC/"TRAINING_LEDGER.csv",c.PUBLIC/"FOUR_FOLD_SUMMARIES.json",c.PUBLIC/"DECISION.json"]
    complete = {"status":"COMPLETE_VERIFIED","new_neural_fits":len(neural),"ridge_grids":len(ridge_units),
        "source_confirmation_gate":gate["status"],"independent_replay_sha256":c.sha(c.PUBLIC/"INDEPENDENT_REPLAY.json"),
        "experiment_lock_sha256":c.sha(c.LOCK),
        "outputs":[{"path":str(path.relative_to(c.ROOT)).replace("\\","/"),"sha256":c.sha(path)} for path in files],
        "no_additional_model_or_data_scope":True}
    c.write(c.PUBLIC/"COMPLETE.json",complete)
    return decision
