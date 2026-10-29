"""Chinese QSR report from sealed aggregates, without forward/fitting calls."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path, PurePosixPath

from . import common as c

PHASES = ("P1", "P2", "P3")
REQUIRED_TABLES = ("TEST_OVERALL.csv", "PAIRED_CONTRASTS.csv",
                   "PAIRED_PROTOCOL_GROUPS.csv", "BOOTSTRAP.json", "RESEARCH_DECISION.json")
NOT_STARTED = {"NOT_STARTED", "NOT_TESTED_GATED", "NOT_AUTHORIZED", "SKIPPED_GATED"}


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(value):
    if value is None or value == "":
        return "不可估"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.9g}" if math.isfinite(value) else "非有限"
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).replace("|", r"\|").replace("\n", " ")


def table(headers, values):
    records = list(values)
    if not records:
        return "无已封存且具有该项支持的记录。"
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(fmt(v) for v in row) + " |" for row in records])


def _number(value, default=0):
    return default if value is None or value == "" else int(value)


def _validation_mae(receipt):
    summary = receipt.get("source_validation") or receipt.get("validation") or {}
    return (summary.get("full") or {}).get("mae")


def _started(receipt):
    return receipt.get("status") not in NOT_STARTED and receipt.get("fit_started", True) is not False


def _identity(row):
    return (row.get("candidate"), row.get("baseline"),
            row.get("population", "all"), row.get("window", "full"), row.get("subset", "all"))


def _unpack(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _source_gate(gate, phase):
    c.require(isinstance(gate, dict) and gate.get("status") in ("APPROVED", "NOT_APPROVED", "NOT_TESTED_GATED"),
              phase + "_SOURCE_GATE_REQUIRED")
    c.require(gate.get("test_results_used") is False and gate.get("source_validation_only") is True
              and gate.get("population") in ("all", "source_validation_only"),
              phase + "_GATE_MUST_BE_SOURCE_VALIDATION_ONLY")
    return gate


def _phase_artifacts(phase, readout, lock_sha):
    c.require(phase in PHASES and readout.get("status") == "COMPLETE", "SEALED_READOUT_REQUIRED")
    c.require(readout.get("phase", phase) == phase and readout.get("new_test_driven_selection") is False,
              "READOUT_PHASE_OR_SELECTION_POLICY_CHANGED")
    if "lock_sha256" in readout:
        c.require(readout["lock_sha256"] == lock_sha, "READOUT_LOCK_CHANGED")
    hashes = readout.get("public_sha256", {})
    c.require(set(REQUIRED_TABLES) <= set(hashes), "READOUT_REQUIRED_AGGREGATES_MISSING")
    directory = c.PUBLIC / phase
    for name, digest in hashes.items():
        relative = PurePosixPath(name)
        c.require(not relative.is_absolute() and ".." not in relative.parts
                  and "\\" not in name, "UNSAFE_AGGREGATE_PATH")
        c.require(c.sha(directory / name) == digest, "AGGREGATE_BYTES_CHANGED")
    decision = c.read(directory / "RESEARCH_DECISION.json")
    c.require(decision.get("phase", phase) == phase, "DECISION_PHASE_CHANGED")
    return {"decision": decision, "overall": rows(directory / "TEST_OVERALL.csv"),
            "paired": rows(directory / "PAIRED_CONTRASTS.csv"),
            "groups": rows(directory / "PAIRED_PROTOCOL_GROUPS.csv"),
            "bootstrap": c.read(directory / "BOOTSTRAP.json"), "readout": readout}


def _counts(ledgers, gates):
    result = {"planned_mandatory": 12, "planned_conditional_maximum": 24,
              "planned_total_maximum": 36, "started": 0, "completed": 0,
              "failed_or_limited": 0, "conditional_not_started": 0,
              "authorized_not_started": 0, "effective_successful_updates": 0,
              "physical_successful_updates": 0, "physical_step_attempts": 0,
              "physical_charged_updates": 0, "physical_amp_skips": 0,
              "physical_uncertain_or_abandoned_updates": 0,
              "new_Ridge_fits": 0, "outer_evaluations": 0,
              "new_fits_or_model_selection_by_report": False}
    by_phase = {}
    for phase in PHASES:
        values = list(ledgers.get(phase, []))
        c.require(not values or len(values) == 12, "PHASE_MUST_RETAIN_ALL_TWELVE_RECEIPTS")
        c.require(len({r["unit_id"] for r in values}) == len(values), "DUPLICATE_UNIT_RECEIPTS")
        approved = phase == "P1" or gates[phase]["status"] == "APPROVED"
        c.require(approved or not values, "GATED_PHASE_CONTAINS_NEW_TRAINING_RECEIPTS")
        started = [r for r in values if _started(r)]
        complete = sum(r.get("status") == "COMPLETE" for r in started)
        item = {"status": ("COMPLETE" if values and complete == 12 else
                           "TERMINAL_WITH_FAILURES" if values else
                           "NOT_STARTED_AUTHORIZED" if approved else "NOT_TESTED_GATED"),
                "authorized": approved, "planned": 12, "started": len(started),
                "completed": complete, "failed_or_limited": len(started) - complete,
                "not_started": 12 - len(started)}
        for key in ("effective_successful_updates", "physical_successful_updates", "physical_step_attempts",
                    "physical_charged_updates", "physical_amp_skips",
                    "physical_uncertain_or_abandoned_updates"):
            item[key] = sum(_number(r.get(key)) for r in started)
            result[key] += item[key]
        result["started"] += len(started)
        result["completed"] += complete
        result["failed_or_limited"] += len(started) - complete
        result["conditional_not_started" if not approved else "authorized_not_started"] += item["not_started"]
        by_phase[phase] = item
    result["real_data_debug_optimizer_updates"] = sum(
        _number(r.get("debug_optimizer_updates")) for values in ledgers.values() for r in values)
    result["by_phase"] = by_phase
    return result


def _followup(decisions, counts):
    if counts["authorized_not_started"] or counts["failed_or_limited"]:
        return ("EXECUTION_INCOMPLETE_NO_EFFECTIVENESS_VERDICT",
                "存在授权未启动或失败/受限单元；保留全部费用与失败记录，不能将不完整执行写成架构阴性或晋级证据。"
                "本报告不追加训练或更换配置，先依据执行限制判断本轮证据范围。")
    supported = {phase: d for phase, d in decisions.items() if d.get("development_resource_pass") is True}
    isu = [phase for phase in ("P1", "P2") if phase in supported]
    if not isu:
        return ("CLOSE_FIXED_C_TO_QUERY_C_CANDIDATE",
                "本轮没有预算在完整主要判据下获得足以晋级的同信息增量；关闭当前固定 C→query C 架构候选。"
                "保留所有内部正负对照与通用查询头信号，后续焦点转向数据合同和 source-transfer 条件，"
                "不自动增加 U/basis、谱、seed、loss、骨干或模块。")
    if "P3" in supported and any(
            supported[phase].get("budget") == supported["P3"].get("budget") for phase in isu):
        return ("CONTROLLED_DEVELOPMENT_CANDIDATE_NOT_PUBLICATION_PROOF",
                "在明确标注的通过预算内，保留受控查询读出候选；该判断不把 B 写成 A，也不倒改旧 V2 负结果。"
                "仍须同合同时间变 C SSM、Neural ODE、Li2025/BatteryMFormer 等现代强对照及未暴露验证，"
                "才讨论方法新颖性和推广；本轮停止，不自动启动这些比较。")
    return ("LIMITED_ISU_SIGNAL_NO_CROSS_SOURCE_PROMOTION",
            "仅在明确通过的 ISU 预算内保留有限开发信号。MATR 未获 source-validation 授权时记未测试；"
            "若已执行而未通过则保留该来源反例，均不晋级为跨来源方法。"
            "本轮停止，不以较弱对照、冻结干预或新模块进行事后救援。")


def _bootstrap_table(pairs, bootstrap):
    intervals = bootstrap.get("intervals", []) if isinstance(bootstrap, dict) else bootstrap
    lookup = {_identity(row): row for row in intervals}
    output = []
    for row in pairs:
        ci = lookup.get(_identity(row), {})
        output.append((row.get("contrast", f"{row.get('candidate')} − {row.get('baseline')}"),
                       row.get("population"), row.get("window"), row.get("gain_abs"),
                       row.get("gain_rel"), ci.get("gain_abs_ci95", ci.get("bootstrap_ci95")),
                       row.get("improved_battery_fraction"), row.get("improved_group_fraction"),
                       row.get("paired_batteries"), row.get("tested_groups"), row.get("points"),
                       row.get("status")))
    return table(("candidate−baseline", "人口", "窗口", "绝对收益", "相对收益", "绝对收益CI95",
                  "改善电池比例", "改善组比例", "电池", "组", "评分点", "状态"), output)


def _direction_table(pairs):
    output = []
    for row in pairs:
        if row.get("window") != "full" or row.get("population") != "all":
            continue
        for name, label in (("by_split", "G"), ("by_seed", "seed")):
            values = _unpack(row.get(name, {}))
            if not isinstance(values, dict):
                continue
            for key, item in sorted(values.items()):
                output.append((row.get("contrast"), label, key,
                               item.get("candidate_mae") if isinstance(item, dict) else None,
                               item.get("baseline_mae") if isinstance(item, dict) else None,
                               item.get("gain_abs") if isinstance(item, dict) else None,
                               item.get("gain_rel") if isinstance(item, dict) else None))
    return table(("比较", "分解", "值", "候选MAE", "对照MAE", "绝对收益", "相对收益"), output)


def _json_block(value):
    return "~~~json\n" + json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n~~~"


def _interpret(decision, pairs):
    statements = []
    for field, name in (("orthogonal_increment", "额外 C100 正交信息"),
                        ("explicit_state_increment", "显式真实状态接口")):
        value = decision.get(field, {})
        paired = value.get("paired") or {}
        passed = value.get("pass")
        result = "达到" if passed is True else "未达到" if passed is False else "缺少"
        statements.append(f"{name}：{result}预登记判据；全程绝对收益 {fmt(paired.get('gain_abs'))}，"
                          f"相对收益 {fmt(paired.get('gain_rel'))}。"
                          "方向与各G/seed支持见下表，不能只据总体符号声称稳定。")
    strongest = decision.get("strongest_matching_reference")
    statements.append(f"强参考：同预算参考族中全程风险最低者为 {fmt(strongest)}；"
                      f"完整开发资源门槛通过={fmt(decision.get('development_resource_pass'))}。"
                      "这是预登记参考族的描述性benchmark，不是按test选模型或授权下一阶段。")
    for row in pairs:
        if not str(row.get("candidate", "")).startswith("QSR_FULL_") or "_CFIX_" in str(row.get("candidate")):
            continue
        if row.get("baseline") not in {strongest, "QSR_PROJECTED_" + decision.get("budget", ""),
                                       "QSR_BYPASS_" + decision.get("budget", "")}:
            continue
        try:
            gain = float(row.get("gain_abs"))
        except (ValueError, TypeError):
            continue
        if gain < 0:
            statements.append(f"保留反例：{row.get('contrast')} 在 {row.get('population')}/{row.get('window')} "
                              f"绝对收益为 {gain:.9g}，即该人口/窗口恶化；支持电池"
                              f"{row.get('paired_batteries')}、组{row.get('tested_groups')}、点{row.get('points')}。")
    return "\n\n".join(statements)


def generate(lock, ledgers, readouts, gates):
    """Write Chinese reports and a hash manifest using final aggregate artifacts."""
    c.require(isinstance(lock, dict) and isinstance(ledgers, dict) and isinstance(readouts, dict),
              "LOCK_LEDGERS_READOUTS_REQUIRED")
    c.require(set(ledgers) <= set(PHASES) and set(readouts) <= set(PHASES), "UNKNOWN_REPORT_PHASE")
    gates = {phase: _source_gate(gates[phase], phase) for phase in ("P2", "P3")}
    lock_sha = c.sha(c.LOCK)
    c.require(c.canonical_sha(lock) == c.canonical_sha(c.read(c.LOCK)), "REPORT_LOCK_CONTENT_CHANGED")
    counts = _counts(ledgers, gates)
    records = {}
    for phase in PHASES:
        if ledgers.get(phase):
            for receipt in ledgers[phase]:
                c.require(receipt.get("lock_sha256", lock_sha) == lock_sha, "TRAINING_RECEIPT_LOCK_CHANGED")
            c.require(phase in readouts, "EXECUTED_PHASE_READOUT_MISSING")
            records[phase] = _phase_artifacts(phase, readouts[phase], lock_sha)
    c.require(set(readouts) <= set(records), "READOUT_WITHOUT_EXECUTION_LEDGER")
    decisions = {phase: record["decision"] for phase, record in records.items()}
    label, followup = _followup(decisions, counts)
    synthetic_path = c.PUBLIC / "SYNTHETIC_TESTS.json"
    synthetic = c.read(synthetic_path) if synthetic_path.exists() else {"status": "NOT_RECORDED"}
    counts["new_full_model_synthetic_optimizer_updates"] = synthetic.get("new_full_model_synthetic_optimizer_updates")
    counts["synthetic_tests_passed"] = synthetic.get("tests_passed")
    counts["synthetic_tests_failed"] = synthetic.get("tests_failed")
    labels = [d.get("finding", "FINDING_NOT_RECORDED") for d in decisions.values()]
    labels += [label, "NOVELTY_NOT_YET_ESTABLISHED"]
    reporting_status = "PARTIAL" if counts["authorized_not_started"] else "COMPLETE"
    scientific_complete = bool(not counts["authorized_not_started"] and not counts["failed_or_limited"]
                               and all(r["readout"].get("readout_status") == "COMPLETE" for r in records.values()))
    if not scientific_complete and not counts["authorized_not_started"] and not counts["failed_or_limited"]:
        label, followup = ("READOUT_INCOMPLETE_NO_EFFECTIVENESS_VERDICT",
                           "存在未能完成评分的已登记工件；不能把缺失比较作为负结果或有效性证明。"
                           "保留原失败记录与完整支持，本报告不追加拟合或选模。")
        labels[-2] = label
    engineering = {}
    for phase in records:
        path = c.PUBLIC / (phase + "_SELECTED_ENGINEERING_AUDIT.json")
        if path.exists():
            value = c.read(path)
            c.require(value.get("phase") == phase and value.get("execution_lock_sha256") == lock_sha,
                      "ENGINEERING_PHASE_OR_LOCK_CHANGED")
            engineering[phase] = value
    if any(value.get("critical_semantic_failure") for value in engineering.values()):
        scientific_complete = False
        label, followup = ("CRITICAL_ENGINEERING_FAILURE_NO_EFFECTIVENESS_VERDICT",
                           "选中模型存在关键语义验收失败；保留数值和费用，不能把失效实现的分数作有效机制证据。"
                           "本轮不放宽容差或追加重训，依据已登记停止规则归档。")
        labels[-2] = label
    parts = [
        "# Mamba 查询状态可观测性：完整研究报告",
        "**主要决定：**" + followup + "\n\n**研究标签：**" + "；".join(labels) + "。",
        "## 执行身份、预算与实际数量",
        f"固定起点 {c.BASE}，分支 {c.BRANCH}，执行锁 SHA256 {lock_sha}。"
        "P1 必执行12个 A 配置；P2 条件12个 B 配置；P3 条件12个 MATR 配置，上限36次新神经拟合。"
        "条件未启动不是失败，旧模型和原 V2 P3 停止记录不覆盖。",
        table(("阶段", "状态", "授权", "计划", "启动", "完成", "失败/受限", "未启动", "成功更新", "物理计费"),
              [(phase, r["status"], r["authorized"], r["planned"], r["started"], r["completed"],
                r["failed_or_limited"], r["not_started"], r["effective_successful_updates"],
                r["physical_charged_updates"]) for phase, r in counts["by_phase"].items()]),
        table(("启动", "完成", "失败/受限", "条件未启动", "授权未启动", "成功更新", "实际计费更新", "optimizer尝试"),
              [tuple(counts[key] for key in ("started", "completed", "failed_or_limited",
                 "conditional_not_started", "authorized_not_started", "effective_successful_updates",
                 "physical_charged_updates", "physical_step_attempts"))]),
        table(("物理成功更新", "AMP跳步", "不确定/废弃计费更新"),
              [(counts["physical_successful_updates"], counts["physical_amp_skips"],
                counts["physical_uncertain_or_abandoned_updates"])]),
        f"新增 Ridge 拟合 {counts['new_Ridge_fits']}，outer 评估 {counts['outer_evaluations']}，"
        f"真实数据调试更新 {counts['real_data_debug_optimizer_updates']}。"
        "CFIX 为同 selected 权重冻结干预，新增训练0，不计入神经拟合。恢复与不确定物理更新保留计费，"
        "不能通过重启清零；完成报告不等于全部配置成功。",
        "每配置上限800成功更新、1000尝试，每25成功更新 source-validation，minimum200/patience6；"
        "AdamW lr3e−4、wd1e−4、batch32、clip1，原 masked Query MSE、128 query、V1.1 标签和 scaler。"
        "精度、TF32策略、实际峰显存与耗时按执行锁/receipt报告，不以官方融合实现效率替代本地测量。",
        "## 信息合同、三个问题与可观测边界",
        "主预算 A 仅前100条 provided VIQ/SOH/mask 与自身 SOH100 anchor；B 仅给新 U 投影增加预测时已知计划元数据，"
        "其他 V2 路径仍为 A。未来实测 VIQ、未来 SOH、寿命、未来有效长度和 test 统计不进入模型。"
        "不同预算分表，不将 B 改善冒充 A。provided records 不能自动等同于仪器物理循环。",
        "依次判断：①FULL 对 PROJECTED 是否支持额外 C100 正交状态信息；②FULL 对 BYPASS 是否支持显式真实状态接口；"
        "③FULL 是否超过同信息最强 pooled Mamba、GRU 与 RAW/S Ridge。任一内部正对照不能覆盖强基线负结果。"
        "BYPASS 保留观测 SSM 递推和 z/C100，不是无 Mamba；三臂独立训练会共同适配，不能将其效果差写成同权重代数分解。",
        "固定上下文/同权重下 FULL−PROJECTED=E(τ)TδC(τ)(S⊥)，CFIX 恰为0。"
        "整个 query 族直接状态可观测上界384，单 query T 输出128、W后64；不使用全部2048项状态。"
        "δC 范数≤0.5‖C0‖、Cq范数≤√1.25‖C0‖是读向量边界，不是SOH稳定。"
        "新正交初态通路 E·v/E·v² 在0和无穷远均消失；FULL−BYPASS 的平行起点项可持续，不能一概称所有记忆都会遗忘。",
        "C0 投影不加 epsilon、不按 tiny 阈值丢弃；maxabs 缩放避免下溢。恰零 C0 定义投影、U、Cq 为零；"
        "仅 U 用 sqrt(norm²+1e−12) 平滑归一化。tiny-C 若有描述不改变分支/人口/准入。"
        "完整推导见 [OBSERVABILITY_AND_EQUIVALENCE](OBSERVABILITY_AND_EQUIVALENCE.md)。",
        "## 源验证准入与测试评分的隔离",
        "P2/P3 只由 source-validation 同人口风险与预登记条件决定，所有新增 test 读取均应晚于对应 phase 的完整选择 seal。"
        "新 test 是已暴露开发域的统一描述，不能路由模型、追加配置或修改阈值。MATR预算 A 优先，否则仅在 B 获准时按其预算；"
        "该预算由 source-validation 确定，不按 test 最优预算选择。",
    ]
    for phase in ("P2", "P3"):
        gate = gates[phase]
        parts.extend([f"### {phase} source-validation gate：{gate['status']}",
                      table(("条件", "结果"), sorted(gate.get("gates", {}).items())),
                      "仅源验证的比较/授权凭证：\n\n" + _json_block(gate)])
    parts.extend([
        "P2规则：FULL 对 PROJECTED/BYPASS 两G平均方向均正且各至少3/4单元正，"
        "对PROJECTED平均相对收益≥2%、绝对≥0.0005，两G近端恶化≤5%。"
        "P3还须对应预算FULL超过PROJECTED、旧pooled Mamba/GRU与同信息Ridge的预登记资源门槛且两G方向一致；"
        "不额外使用test或CI选路。",
        "## 统一评分与全部支持人口",
        "MAE/RMSE/bias 为真实 SOH 比例，0.01为1个SOH百分点；误差为0.2×(encoded prediction−target)。"
        "先电池、再协议组、再来源/G/seed平均风险，不集成预测；RMSE先逐电池开方后同层级平均。"
        "near101–200、mid201–500、far501–5000；all保持原主队列，B_joint在同电池近远端都有支持。"
        "far人口较少不能直接与near不同人口解释为同一电池改善；逐G/seed与共同支持均保留。",
    ])
    for phase in PHASES:
        if phase not in records:
            parts.extend([f"### {phase}：{counts['by_phase'][phase]['status']}",
                          "未生成该阶段新模型结果，不作来源负结果或跨来源成功判断。"])
            continue
        record, values = records[phase], ledgers[phase]
        d = record["decision"]
        overall = [r for r in record["overall"] if r.get("seed") == "mean" and r.get("subset", "all") == "all"]
        parts.extend([
            f"### {phase}：{d.get('source', record['readout'].get('source'))} / 预算{d.get('budget', '未记录')}",
            "研究标签：" + str(d.get("finding")) + "；最强同信息参考：" +
            str(d.get("strongest_matching_reference", "未建立")) + "。",
            _interpret(d, record["paired"]),
            table(("模型", "窗口", "人口", "MAE", "RMSE", "bias", "电池", "组", "评分点", "状态"),
                  [(r.get("model"), r.get("window"), r.get("population"), r.get("mae"), r.get("rmse"),
                    r.get("bias"), r.get("batteries"), r.get("groups"), r.get("points"), r.get("status")) for r in overall]),
            _bootstrap_table(record["paired"], record["bootstrap"]),
            "正收益=baseline MAE−candidate MAE；所有 full/near/mid/far 与 all/B_joint 比较保留。"
            "CI来自已保存的配对协议组 bootstrap，先平均配对种子风险，再在G内重采样组；"
            "种子不是独立电池，区间不涵盖重训/选模不确定性，也不是事后门槛。",
            _direction_table(record["paired"]),
            "逐协议组的正负例与支持完整保留于 [" + phase + " PAIRED_PROTOCOL_GROUPS]"
            "(../../results/" + c.STAGE + "/" + phase + "/PAIRED_PROTOCOL_GROUPS.csv)，"
            "不以某个最好组或种子代替主结果。",
            "三层判定及预登记资源逐项结果：\n\n" + _json_block(d),
            table(("G", "模型", "seed", "状态", "source-val全程MAE", "有效更新", "物理计费", "best",
                   "late-best", "注册参数", "有梯度参数", "非零梯度参数", "训练秒", "训练峰VRAM字节"),
                  [(r.get("split"), r.get("model", r.get("arm")), r.get("seed"), r.get("status"),
                    _validation_mae(r),
                    r.get("effective_successful_updates"), r.get("physical_charged_updates"), r.get("best_step"),
                    r.get("late_best_at_budget"), r.get("registered_parameters"), r.get("forward_gradient_parameters"),
                    r.get("nonzero_gradient_parameters"), r.get("seconds"), r.get("training_peak_vram_bytes"))
                   for r in values]),
            table(("G", "模型", "seed", "精度", "batch", "含选模/复算总秒", "总峰VRAM字节", "数值后端"),
                  [(r.get("split"), r.get("model", r.get("arm")), r.get("seed"), r.get("precision"),
                    r.get("batch_size"), r.get("total_fit_seconds_including_selection_replay"),
                    r.get("peak_vram_bytes"), r.get("numerical_backend_policy")) for r in values]),
            table(("G", "模型", "seed", "初值SHA256", "选中checkpoint SHA256", "选中验证事件"),
                  [(r.get("split"), r.get("model", r.get("arm")), r.get("seed"),
                    r.get("initial_state_sha256"), r.get("selected_checkpoint_sha256"),
                    r.get("best_validation_event_id")) for r in values]),
        ])
        cfix = c.PUBLIC / phase / "FROZEN_CFIX_SOURCE_VALIDATION.csv"
        if cfix.exists():
            cfix_rows = rows(cfix)
            parts.extend(["冻结 CFIX source-validation 干预（不是训练臂，不用于准入）：",
                          table(tuple(cfix_rows[0]) if cfix_rows else (), [tuple(r.values()) for r in cfix_rows]),
                          "该文件仅描述同 selected 权重的敏感性；关掉 U 会改变活跃路径，"
                          "不能等同于训练后的 PROJECTED/BYPASS 或固定C新模型。"])
    parts.extend([
        "## 工程证据、成本与尚未排除的解释",
        "本轮合成验收实际记录（不借用上一轮测试数）：\n\n" + _json_block(synthetic),
        "已选权重的源内工程复核（仅格式化既有汇总，本报告没有重新前向/反向）：",
        table(("phase", "状态", "通过模型", "失败/不可审核", "query严格容差失败项", "关键语义失败"),
              [(phase, value.get("status"), value.get("summary", {}).get("pass"),
                value.get("summary", {}).get("failed_or_not_auditable"),
                value.get("summary", {}).get("query_tolerance_failed_checks"),
                value.get("critical_semantic_failure")) for phase, value in engineering.items()]),
        table(("phase", "G", "模型", "seed", "source角色", "电池", "非有限", "恰零C", "0<C≤1e−6",
               "C>1e−6", "C范数[0,.05,.5,.95,1]分位"),
              [(phase, unit.get("split"), unit.get("arm", unit.get("model")), unit.get("seed"),
                population.get("role"), population.get("cells"), population.get("nonfinite"),
                population.get("zero"), population.get("positive_le_1e_6"), population.get("greater_1e_6"),
                population.get("quantile_values"))
               for phase, value in engineering.items() for unit in value.get("units", [])
               for population in unit.get("Cnorm_populations", [])]),
        "正式receipt保留每验证checkpoint、best验证事件、初值/代码/数据/scaler hash、optimizer/RNG/样本顺序恢复、"
        "独立selected复算和前几次U梯度。注册参数、有梯度参数均按张量统计，不是逐元素有效容量；"
        "A的零元数据列或CFIX失活自由度不能用注册数掩盖。实际C极小/恰零的影响以已产出的工程/源内汇总为准，"
        "未统计时保持UNKNOWN，不能据此指定失败原因。",
        "本实现纯PyTorch dense SSD为O(L²)，不能借官方fused线性scan宣称效率。"
        "latent正谱仅限定指数传播，不保证最终SOH单调、有界、物理因果或SSM状态唯一对应LLI/LAM。"
        "零C的方向无唯一光滑延拓；欧氏正交依赖学习坐标；不同臂的共同适配、函数类和优化仍可能解释差异。",
        "沿用旧支持审计，不重做P0：MATR72/128无监督query没有直接承载原test评分点，不能作为已证失败原因。"
        "MATR若执行仍为来源内协议留出重新训练，不是ISU到MATR零样本迁移；MG1/MG2可在另一划分担任source角色，"
        "不能称全局未见。预算B的MATR若只有旧Flow-A，它仅为较低信息参考，绝不冒充同信息Flow-B。",
        "优势是明确零假设、严格CFIX等价、同初始化状态接口控制、源验证条件预算和强参考。"
        "风险是反复暴露开发域、两种子/少量组、近远端人口变化与来源条件差异，"
        "以及把可读状态方向误写成物理退化机制。",
        "## 方法先例与可写/不可写结论",
        "Mamba2原生动态C；2026 RC-Mamba已有未来条件化Δ/B/C；LatentODE已有初态到连续时间预测；"
        "PhyMamba已有老化条件化更新；BatteryMFormer已有电池条件查询；Li2025已有经验轨迹参数预测。"
        "因此不能将动态C或连续状态本身称为基础理论原创，也不能声称本轮已超过未按同合同重训的文献模型。"
        "核实来源及UNKNOWN见 [METHOD_AND_PRIOR_ART](METHOD_AND_PRIOR_ART.md)。",
        "可以写：实际执行身份、匹配比较的数值与反例、额外正交接口在本合同下是否有预测增量、"
        "源验证授权和跨来源条件范围。不能写：首次电池Mamba、全部2048维被利用、物理退化已反解、"
        "冻结干预等于重训消融、两seed已证明独立泛化、已达到CCF B/A接受标准。",
        "## 最终研究决定与停止",
        followup,
        "代数与执行复算的置信度取决于实际验收；预测增量不等于物理因果。"
        "本轮不自动启动outer、下一模型、更多basis/谱、mask修复、校准或新seed。",
        "拓展思考：需要分开“接口有可读自由度”“这些自由度有预测价值”“它们比简单强预测器更必要”。"
        "\n\n你可能想知道：CFIX的精确等价是工程阻断条件；它既不能代替重新训练消融，"
        "也不能使 independently trained FULL/PROJECTED 自动具有相同权重。",
    ])
    c.REPORT.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join(parts) + "\n"
    c.public_guard(text)
    main = c.REPORT / "MAIN_REPORT.md"
    main.write_text(text, encoding="utf-8", newline="\n")
    short = "\n\n".join([
        "# 最终研究决定", "**主要决定：**" + followup,
        "**研究标签：**" + "；".join(labels) + "。",
        table(("预算/阶段", "结果标签", "开发资源门槛", "最强匹配参考"),
              [(d.get("budget", phase), d.get("finding"), d.get("development_resource_pass"),
                d.get("strongest_matching_reference")) for phase, d in decisions.items()]),
        table(("启动", "完成", "失败/受限", "条件未启动", "授权未启动", "成功更新", "物理计费"),
              [tuple(counts[key] for key in ("started", "completed", "failed_or_limited", "conditional_not_started",
                   "authorized_not_started", "effective_successful_updates", "physical_charged_updates"))]),
        f"P2源验证准入={gates['P2']['status']}；P3源验证准入={gates['P3']['status']}。"
        "未获准阶段记NOT_TESTED_GATED，不写成MATR阴性。新Ridge拟合0、outer0、CFIX新增拟合0。",
        "FULL对PROJECTED、FULL对BYPASS、最强同信息参考三层须同时解释，"
        "all/B_joint及近远端反例见MAIN_REPORT。动态C已有先例，384为整个查询族上界；"
        "未建立物理辨识、新颖性或论文接受水平。本轮停止，不自动追加模型或训练。",
    ]) + "\n"
    c.public_guard(short)
    final = c.REPORT / "FINAL_RESEARCH_DECISION.md"
    final.write_text(short, encoding="utf-8", newline="\n")
    done = {"status": reporting_status, "scientific_execution_complete": scientific_complete,
            "lock_sha256": lock_sha, "counts": counts, "labels": labels,
            "P2_source_validation_gate": gates["P2"]["status"],
            "P3_source_validation_gate": gates["P3"]["status"],
            "phase_readout_identity_sha256": {phase: value["readout"].get("readout_identity_sha256")
                                             for phase, value in records.items()},
            "phase_aggregate_sha256": {phase: value["readout"]["public_sha256"]
                                      for phase, value in records.items()},
            "synthetic_tests_sha256": c.sha(synthetic_path) if synthetic_path.exists() else None,
            "selected_engineering_audit_sha256": {
                phase: c.sha(c.PUBLIC / (phase + "_SELECTED_ENGINEERING_AUDIT.json"))
                for phase in engineering},
            "frozen_CFIX_source_validation_sha256": {
                phase: c.sha(c.PUBLIC / phase / "FROZEN_CFIX_SOURCE_VALIDATION.csv")
                for phase in records if (c.PUBLIC / phase / "FROZEN_CFIX_SOURCE_VALIDATION.csv").exists()},
            "public_sha256": {p.name: c.sha(p) for p in (main, final)},
            "report_performed_model_forward": False, "new_fits_or_model_selection_by_report": False}
    c.public_guard(done)
    c.write(c.REPORT / "REPORT_COMPLETE.json", done)
    return done
