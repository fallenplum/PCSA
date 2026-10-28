"""Close the zero-fit task with one evidence-dependent research decision."""
from __future__ import annotations
from datetime import datetime, timezone
from . import common as c
from .census_delivery import materialise_census
from .impact import artifact_inventory
from .correction import active_census_path
from .contracts import verify_effective_contract
from .preflight import verify_ancestry, zero_training_guard, public_path_safety

def _one(rows, model, contract="V", window="full", population="all"):
    selected = [r for r in rows if r["phase"] == "inner" and r["contract"] == contract
                and r["population"] == population and r["model"] == model
                and r["window"] == window and r["scope"] == "equal_seed_mean"]
    c.require(len(selected) == 1, "UNIQUE_FINAL_DIAGNOSTIC_ROW_REQUIRED")
    return selected[0]

def _gain(candidate, reference):
    return (reference - candidate) / reference * 100 if candidate is not None and reference not in (None, 0) else None

def _number(value, digits=8):
    return "NA" if value is None else f"{value:.{digits}f}"

def _future_queue(reuse):
    units = reuse["units"]
    affected = [u for u in units if u["primary_disposition"] != "REUSE_TRAINING_AND_SELECTION"]
    result = {"existing_units_for_frozen_sensitivity": [u["unit_id"] for u in units],
        "existing_units_matching_V_training_and_selection": [u["unit_id"] for u in units if u not in affected],
        "future_neural_refit_candidates_seed42_3407": [u["unit_id"] for u in affected
            if u["kind"] == "NEURAL" and u["seed"] in (42, 3407) and u["training_query_changed"]],
        "future_neural_reselect_or_refit_candidates_seed42_3407": [u["unit_id"] for u in affected
            if u["kind"] == "NEURAL" and u["seed"] in (42, 3407) and not u["training_query_changed"]],
        "historical_seed2024_affected_record_only": [u["unit_id"] for u in affected
            if u["kind"] == "NEURAL" and u["seed"] == 2024],
        "future_ridge_refit_candidates": [u["unit_id"] for u in affected
            if u["kind"] == "RIDGE" and u["training_query_changed"]],
        "future_ridge_alpha_reselect_candidates_without_refit": [u["unit_id"] for u in affected
            if u["kind"] == "RIDGE" and not u["training_query_changed"]],
        "current_task_started_future_units": 0, "future_neural_budget_upper_bound": 24,
        "new_contract_required_before_future_execution": True,
        "third_seed_automatic": False, "new_selection_metric_requires_new_contract": True}
    return result

def key_comparisons(score):
    pairs = (("NEURAL_A", "NEURAL_N"), ("NEURAL_D", "NEURAL_N"), ("NEURAL_D", "NEURAL_A"),
             ("RIDGE_A", "RIDGE_S"), ("RIDGE_D", "RIDGE_S"), ("NEURAL_D", "RIDGE_S"))
    output = []
    for candidate, reference in pairs:
        cand, ref = _one(score["overall"], candidate), _one(score["overall"], reference)
        domains = [r for r in score["paired"] if r["phase"] == "inner" and r["contract"] == "V"
                   and r["population"] == "all" and r["window"] == "full"
                   and r["candidate"] == candidate and r["reference"] == reference]
        c.require(len(domains) == 4, "FOUR_DOMAIN_COMPARISON_REQUIRED")
        total = sum(r["paired_batteries"] for r in domains)
        improved = sum(r["mae_improved"] for r in domains)
        output.append({"candidate": candidate, "reference": reference,
            "full_MAE_gain_percent": _gain(cand["mae"], ref["mae"]),
            "full_RMSE_gain_percent": _gain(cand["rmse"], ref["rmse"]),
            "MAE_improved_domains": sum(r["mae_delta"] < 0 for r in domains),
            "MAE_worsened_domains": [r["domain"] for r in domains if r["mae_delta"] > 0],
            "seed_mean_MAE_improved_batteries": improved, "paired_unique_batteries": total,
            "raw_improvement_fraction": improved / total,
            "equal_domain_improvement_fraction": sum(r["mae_improvement_fraction"] for r in domains) / 4,
            "domain_MAE_deltas": {r["domain"]: r["mae_delta"] for r in domains}})
    return output

def finalize_audit():
    ancestry = verify_ancestry()
    c.verify_rule_lock()
    index_path = active_census_path()
    active_index = c.read(index_path)
    effective = verify_effective_contract(active_index)
    completion = c.read(c.PUBLIC / "SCORING_COMPLETION.json")
    postscan = c.read(c.PRIVATE / "POSTSCAN_RECEIPT.json")
    c.require(postscan["status"] == "PASS" and postscan["cells"] == 576 and
              postscan["actual_scanner_process_returncode"] == 0 and
              postscan["raw_stats_verified"] == postscan["old_targets_sha_verified"] == 576 and
              postscan["output_sha_verified"] == 1152, "COMPLETE_AUTHENTICATED_POSTSCAN_REQUIRED")
    c.require(completion["status"] == "COMPLETE" and completion["archives"] == 96,
              "COMPLETE_96_ARCHIVE_SCORING_REQUIRED")
    c.require(completion["rules_sha256"] == effective["rules_sha256"] and
              completion["census_index_sha256"] == c.sha(index_path),
              "SCORING_AND_FINAL_CENSUS_RULE_IDENTITIES_DIFFER")
    for path, digest in completion["public_sha256"].items():
        c.require(c.sha(c.ROOT / path) == digest, "SCORING_PUBLIC_ARTIFACT_CHANGED")
    census = materialise_census(index_path)
    c.write(c.REPORT / "SCAN_EXECUTION_LOCK.json", c.read(c.PRIVATE / "SCAN_EXECUTION_LOCK.json"))
    impact = c.read(c.PUBLIC / "TRAIN_SELECTION_SCORE_IMPACT.json")
    reuse = c.read(c.PUBLIC / "UNIT_REUSE_AND_REFIT.json")
    score = c.read(c.PUBLIC / "FROZEN_SUPPORT_SENSITIVITY.json")
    c.require(len(reuse["units"]) == 48 and impact["target_values_modified"] == 0, "UNIT_OR_TARGET_IDENTITY_CHANGED")
    c.require(impact["rules_sha256"] == score["rules_sha256"] == completion["rules_sha256"] and
              impact["census_index_sha256"] == completion["census_index_sha256"] and
              impact["baseline_commit"] == reuse["baseline_commit"] == score["baseline_commit"] == c.BASE,
              "IMPACT_SCORING_AND_REUSE_CONTRACT_IDENTITIES_DIFFER")
    c.require(impact.get("implementation_correction_sha256") == score.get("implementation_correction_sha256") ==
              completion.get("implementation_correction_sha256") == effective["implementation_correction_sha256"] ==
              reuse.get("implementation_correction_sha256"), "IMPLEMENTATION_CORRECTION_IDENTITIES_DIFFER")
    inventory = artifact_inventory()
    c.require(len(inventory["units"]) == 48, "OLD_ARTIFACT_FINAL_AUTHENTICATION_INCOMPLETE")
    zero = zero_training_guard()
    queue = _future_queue(reuse)
    c.write(c.PUBLIC / "EXACT_FUTURE_REUSE_QUEUE.json", queue)
    affected = sum(n for name, n in reuse["primary_disposition_counts"].items() if name != "REUSE_TRAINING_AND_SELECTION")
    route = ("PAUSE_MECHANISM_AND_REBUILD_MATCHED_TARGET_CONTRACT" if affected else
             "REVIEW_MATCHED_FIXED_FIRST5_EVIDENCE_BEFORE_ANY_MECHANISM_ADVANCE")
    n, a, d = (_one(score["overall"], name) for name in ("NEURAL_N", "NEURAL_A", "NEURAL_D"))
    ridge = _one(score["overall"], "RIDGE_S")
    compare = {"D_vs_N_full_MAE_gain_percent": _gain(d["mae"], n["mae"]),
               "D_vs_A_full_MAE_gain_percent": _gain(d["mae"], a["mae"]),
               "D_vs_Ridge_S_full_MAE_gain_percent": _gain(d["mae"], ridge["mae"])}
    comparisons = key_comparisons(score)
    c.write(c.PUBLIC / "KEY_COMPARISONS.json", {"status": "COMPLETE", "contract": "V_frozen_sensitivity_only",
            "positive_gain_means_lower_error": True, "comparisons": comparisons})
    main = ("暂停机制研究；先冻结容量观测支持目标合同，再只对清单中受影响的匹配基线重建训练/选模。"
            if affected else "先核对固定first5差分的匹配多域证据，不自动进入P2或新网络设计。")
    decision = {"status": "ZERO_TRAINING_TASK_COMPLETE_STOP", "main_route": route, "main_decision": main,
                "affected_existing_units": affected, "original_P1_NO_GO_preserved": True,
                "frozen_V_comparisons": compare, "new_neural_fits": 0, "optimizer_updates": 0,
                "reselection_performed": False, "outer_scoring": 0, "P2_started": False,
                "evidence_identity": "exposed_legacy_development_frozen_weight_sensitivity",
                "confidence": {"support_and_dependency_findings": "high", "retrained_D_effect": "not_estimated"},
                "future_execution": "manifest_only_not_started"}
    c.write(c.PUBLIC / "NEXT_RESEARCH_DECISION.json", decision)
    lines = ["# 主要后续研究决定", "", f"**{main}**", "",
             "## 决定依据", "",
             f"48个原单元中，{affected}个的训练Query或source-validation选模支持与V修订不一致。输入/scaler/anchor/Query/保留点标签值均未改变；观测支持变化已逐任务和逐单元绑定。旧selected模型仍可全部复用做冻结权重敏感性分析，不能改名成新合同训练或MAE-selected。", "",
             f"V下D相对N完整MAE收益为{_number(compare['D_vs_N_full_MAE_gain_percent'],4)}%，相对A为{_number(compare['D_vs_A_full_MAE_gain_percent'],4)}%；这些数值与域/seed/跨度/逐电池分布并列，不能替代已受影响合同下的公平重建。", "",
             "## 可以写与不能写", "",
             "可以写：原百分比误差合同、旧公式过滤与容量支持是不同问题；已定位何处影响训练、选模、评分及终点。现存模型的条件风险与反例可复算；当前Ridge结论只适用于已登记特征与选择的三组Ridge。", "",
             "不能写：共享错误必然抵消、只删零即可确认机制、冻结D不优即可否定修订合同重训D、RAW没有信息、差分已识别物理因果、新mask恢复盲测、processed长度等于真实EOL。关闭/重选旧状态或恢复新标签均未执行。", "",
             "## 精确执行边界", "",
             "完整48单元清单见UNIT_REUSE_AND_REFIT.json；未来两seed候选见EXACT_FUTURE_REUSE_QUEUE.json。2024仅保留历史受影响身份，不自动补跑。神经全epoch状态不齐时不得承诺零训练完整重选；Ridge仅在训练Query不变时才可能利用已存九alpha系数重选，本次未做。", "",
             "若未来改变为source-val MAE选模，必须另立选择合同。旧末端后的支持只作为目标版本候选，不能直接并入当前V。先界定有观测支持的容量保持率轨迹，不把operational proxy或未知截止包装为完整80% EOL。", "",
             "## 优势、风险与置信度", "",
             "优势：0新增训练复用了36神经模型和12Ridge，统一规则排除了按ID删异常或按结果挑支持；精确依赖清单限制了不必要重跑。", "",
             "风险：V会改变支持组成；加工值来源仍可unknown；proxy受工况影响；开发域和seed反复暴露。bootstrap仅条件于现有域/冻结模型，不校正开发选择，不证明新域泛化。", "",
             "支持计数、坐标和工件身份结论置信度高（确定性记录与哈希核验）；重训后RAW/差分增量未估计。没有证据授权新的高级网络、配准或P2；本轮到此停止。", ""]
    (c.REPORT / "NEXT_RESEARCH_DECISION.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    final = ["# 零新增训练最终报告", "", "**任务完成；原P1 NO-GO保留。** 新增神经训练0、优化更新0、模型前向0、重选0、outer评分0、P2启动0。", "",
             "最终采用V1.1实现修复：按统一reason筛选1cell重读，仅使1个旧评分点由uncertain转为invalid，V支持和L/L0/V全部比较结果不变。V1原锁、缓存与修正前结果完整保留；没有按电池ID删点或参考模型排名改规则。", "",
             "## L/L0/V/U完整轨迹并列", "",
             "主诊断为原SOH单位MAE；各表先电池、域、seed等权。V是冻结权重的观测支持敏感性分析，未改变标签值或恢复旧终点后标签。", "",
             "|规则|模型|MAE|RMSE|MAPE副指标|电池|点|", "|---|---|---:|---:|---:|---:|---:|"]
    for contract in ("L", "L0", "V", "U"):
        for model in ("NEURAL_N", "NEURAL_A", "NEURAL_D", "RIDGE_S", "RIDGE_A", "RIDGE_D"):
            row = _one(score["overall"], model, contract=contract)
            final.append(f"|{contract}|{model}|{_number(row['mae'])}|{_number(row['rmse'])}|{_number(row['mape'],6)}|{row['batteries']}|{row['points']}|")
    final += ["", "L0只是旧N36公式在当前bridge坐标/预测上的重放。V/U的MAPE只用正值子支持，非正数、最小值与小目标贡献见完整敏感性表；不能与L随意混成同一支持排名。U无支持时为NA，不是零误差。", "",
              "## 固定比较与反例", "",
              "正收益表示误差下降，负收益表示恶化。逐电池风险先在每seed计算后均值配对，原始改善比例与等域改善比例分开；seed不是独立电池。", "",
              "|比较|MAE收益%|RMSE收益%|MAE改善域/4|MAE改善电池|等域改善比例%|反例域|", "|---|---:|---:|---:|---:|---:|---|"]
    for item in comparisons:
        final.append(f"|{item['candidate']} vs {item['reference']}|{_number(item['full_MAE_gain_percent'],4)}|{_number(item['full_RMSE_gain_percent'],4)}|{item['MAE_improved_domains']}|{item['seed_mean_MAE_improved_batteries']}/{item['paired_unique_batteries']}|{_number(100*item['equal_domain_improvement_fraction'],4)}|{', '.join(item['MAE_worsened_domains']) or '无'}|")
    final += ["", f"D相对N的完整MAE仅seed3407改善，42/2024均恶化；D相对A三个seed均改善，但MATR域恶化。N本身MAE={_number(n['mae'])}，Ridge-S={_number(ridge['mae'])}，所以神经模型与Ridge的差距不能归功于差分。这里是冻结模型数值比较，不是独立泛化或机制证明。", "",
              "## 水平与残余分量", "",
              "每电池全程平均有符号误差定义水平b，残余=e−b；MSE=level+shape+cross。MSE按电池/域/seed聚合，不等于宏平均RMSE的平方。", "",
              "|模型|平均有符号误差|水平MSE|残余MSE|总MSE|", "|---|---:|---:|---:|---:|"]
    for name in ("NEURAL_N", "NEURAL_A", "NEURAL_D"):
        r = _one(score["overall"], name)
        final.append(f"|{name}|{_number(r['bias'])}|{_number(r['level_mse'])}|{_number(r['shape_mse'])}|{_number(r['mse'])}|")
    final += ["", "在此冻结条件下，D相对N残余形状误差降低，但水平项及平均低估恶化；不能把较低RMSE直接改写为完整MAE收益，也不能将差分对A的收益全解释为水平修正。来源、工况和训练支持仍是未排除解释。", "",
              "## 同电池近远端", "", "B_joint由V近/远均有支持一次定义，所有模型和seed共用；near与far域权重相同。", "",
              "|模型|跨度|MAE|RMSE|共同电池|支持点|", "|---|---|---:|---:|---:|---:|"]
    for model in ("NEURAL_N", "NEURAL_A", "NEURAL_D", "RIDGE_S", "RIDGE_A", "RIDGE_D"):
        for window in ("full", "near", "mid", "far"):
            row = _one(score["overall"], model, window=window, population="B_joint")
            final.append(f"|{model}|{window}|{_number(row['mae'])}|{_number(row['rmse'])}|{row['batteries']}|{row['points']}|")
    final += ["", "完整各域/seed、水平/残余分量、逐电池改善比例、共同电池近远冲突、左右节点支持与2000次配对电池bootstrap均在FROZEN_SUPPORT_SENSITIVITY及其CSV中。它们是条件开发诊断，不能当作新域确认。", "",
              "共同队列Tongji仅1块电池，却与其他三个域等权；该域证据很弱，bootstrap不能创造单域内不存在的样本变异。不能用总体远端均值掩盖此支持限制。", "",
              "|D−N配对native MAE|均值差|条件95%区间|", "|---|---:|---|"]
    for r in score["bootstrap"]:
        if r["candidate"] == "NEURAL_D" and r["reference"] == "NEURAL_N" and ((r["population"] == "all" and r["window"] == "full") or (r["population"] == "B_joint" and r["window"] in ("near", "far"))):
            final.append(f"|{r['population']} / {r['window']}|{_number(r['mean_delta'])}|[{_number(r['conditional_percentile_95_low'])}, {_number(r['conditional_percentile_95_high'])}]|")
    final += ["", "区间重采样单位是域内配对独立电池，所有seed先在同电池内平均；不是新域区间，也未校正开发选择。near/far的共同队列只解决组成差异，不解决旧训练/选模合同不匹配。", "",
              "## 训练、选择和终点依赖", "",
              "|Context|训练Query移除|source-val移除|inner移除|", "|---|---:|---:|---:|"]
    for task, item in impact["contexts"].items():
        final.append(f"|{task}|{item['train']['query_removed_points']}|{item['val']['dense_removed_points']}|{item['inner']['dense_removed_points']}|")
    final += ["", "移除的点包含invalid及uncertain两类；uncertain不能一概写成坏标签。终点后候选包含可能合理的阈值停止后记录，不代表全部应恢复。", "",
              "|终点类别|电池|末端后supported候选|固定Query候选|", "|---|---:|---:|---:|"]
    for name, row in census["endpoint_status_strata"].items():
        final.append(f"|{name}|{row['batteries']}|{row['post_stop_supported_candidates']}|{row['post_stop_fixed_query_candidates']}|")
    final += ["", f"主要研究决定：**{main}**", "",
              "六项交付：OBSERVATION_RULES_V1、TARGET_SUPPORT_CENSUS、TRAIN_SELECTION_SCORE_IMPACT、FROZEN_SUPPORT_SENSITIVITY、UNIT_REUSE_AND_REFIT、NEXT_RESEARCH_DECISION。逐电池与逐点数据留本地，新分支只共享代码/测试/匿名聚合结果。", ""]
    (c.REPORT / "FINAL_REPORT.md").write_text("\n".join(final), encoding="utf-8", newline="\n")
    final_state = {"status": "COMPLETE", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                   "ancestry_verification": ancestry, "zero_training_guard": zero,
                   "postscan_receipt_sha256": c.sha(c.PRIVATE / "POSTSCAN_RECEIPT.json"),
                   "postscan_verified_cells": postscan["cells"],
                   "implementation_correction_sha256": effective["implementation_correction_sha256"],
                   "authenticated_neural_units": inventory["neural_units"],
                   "authenticated_ridge_units": inventory["ridge_units"],
                   "census_cells": census["cells"], "scoring_archives": completion["archives"],
                   "main_decision": decision, "refit_queue_started": 0}
    c.write(c.PUBLIC / "FINAL_AUDIT.json", final_state)
    paths = [p.relative_to(c.ROOT).as_posix() for folder in (c.REPORT, c.PUBLIC)
             for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "DELIVERY_MANIFEST.json"]
    paths += [p.relative_to(c.ROOT).as_posix() for p in sorted((c.ROOT / "scripts/target_observation_validity").glob("*.py"))]
    paths += [p.relative_to(c.ROOT).as_posix() for p in sorted((c.ROOT / "tests").glob("test_target_observation*.py"))]
    paths += [".gitignore", "scripts/audit_target_observation_support.py", "scripts/repair_target_observation_priority.py", "scripts/recompute_frozen_target_support.py", "scripts/finalize_target_observation_validity.py"]
    publication = public_path_safety(paths)
    c.write(c.PUBLIC / "DELIVERY_MANIFEST.json", publication)
    return {"status": "COMPLETE", "cells": census["cells"], "archives": completion["archives"],
            "new_neural_fits": 0, "optimizer_updates": 0, "main_route": route,
            "affected_existing_units": affected, "public_files": len(publication["files"])}
