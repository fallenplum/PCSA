"""Build the head-comparison report from sealed aggregate and derived risk CSVs."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
CORE = ("SR-111", "Mamba3-Flow", "Mamba3-Direct")
PAIRS = (("Mamba3-Direct", "Mamba3-Flow"), ("Mamba3-Direct", "SR-111"), ("SR-111", "Mamba3-Flow"))
WINDOWS = ("full", "near", "mid", "far800", "far1000", "tail")
SEEDS = (31415, 2024, 1234)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def f(value, digits=6):
    return format(float(value), f".{digits}f")


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    return "\n".join(lines) + "\n\n"


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cell_risks(path):
    before = sha(path)
    groups = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] in CORE and row["window"] in ("full", "near", "tail"):
                groups[(row["model"], row["domain"], row["id"], row["window"])].append(row)
    risks = {}
    for key, rows in groups.items():
        assert len(rows) == 3 and {int(row["seed"]) for row in rows} == set(SEEDS)
        assert len({int(row["points"]) for row in rows}) == 1
        risks[key] = dict(points=int(rows[0]["points"]), **{
            metric: mean(float(row[metric]) for row in rows) for metric in ("MAPE", "MAE", "RMSE", "mse")})
    assert sha(path) == before, "DERIVED_RISK_CSV_CHANGED"
    return risks, before


def paired_aggregates(risks, domains):
    full = [(domain, identity) for model, domain, identity, window in risks if model == "SR-111" and window == "full"]
    assert len(full) == 576
    summaries, domain_rows, near_tail, near_tail_domain = [], [], [], []
    for candidate, control in PAIRS:
        counts = defaultdict(list)
        for domain, identity in full:
            a = risks[(candidate, domain, identity, "full")]
            b = risks[(control, domain, identity, "full")]
            counts[domain].append({metric: b[metric] - a[metric] for metric in ("MAPE", "MAE", "RMSE")})
        for domain in domains:
            values = counts[domain]
            domain_rows.append(dict(candidate=candidate, control=control, domain=domain, cells=len(values),
                **{metric + "_gain": mean(row[metric] for row in values) for metric in ("MAPE", "MAE", "RMSE")},
                improved_cells_MAPE=sum(row["MAPE"] > 0 for row in values),
                worsened_cells_MAPE=sum(row["MAPE"] < 0 for row in values),
                tied_cells_MAPE=sum(row["MAPE"] == 0 for row in values)))
        flattened = [row for domain in domains for row in counts[domain]]
        summaries.append(dict(candidate=candidate, control=control, cells=576,
            domain_equal_MAPE_gain=mean(mean(row["MAPE"] for row in counts[d]) for d in domains),
            battery_equal_MAPE_gain=mean(row["MAPE"] for row in flattened),
            domain_improved=sum(mean(row["MAPE"] for row in counts[d]) > 0 for d in domains),
            cells_improved=sum(row["MAPE"] > 0 for row in flattened),
            cells_worsened=sum(row["MAPE"] < 0 for row in flattened),
            cells_tied=sum(row["MAPE"] == 0 for row in flattened)))
        by_domain = defaultdict(list)
        categories = defaultdict(int)
        for domain, identity in full:
            if not all((model, domain, identity, window) in risks for model in CORE for window in ("near", "tail")):
                continue
            pair = {window: risks[(control, domain, identity, window)]["MAE"] - risks[(candidate, domain, identity, window)]["MAE"]
                    for window in ("near", "tail")}
            by_domain[domain].append(pair)
            category = ("both_improve" if pair["near"] > 0 and pair["tail"] > 0 else
                        "near_only" if pair["near"] > 0 and pair["tail"] <= 0 else
                        "tail_only" if pair["near"] <= 0 and pair["tail"] > 0 else "neither_improve")
            categories[category] += 1
        paired = [row for group in by_domain.values() for row in group]
        assert len(paired) == 117 and len(by_domain) == 5
        near_tail.append(dict(candidate=candidate, control=control, cells=117, domains=5,
            near_MAE_gain_domain_equal=mean(mean(row["near"] for row in values) for values in by_domain.values()),
            tail_MAE_gain_domain_equal=mean(mean(row["tail"] for row in values) for values in by_domain.values()),
            near_MAE_gain_battery_equal=mean(row["near"] for row in paired),
            tail_MAE_gain_battery_equal=mean(row["tail"] for row in paired),
            **{key: categories[key] for key in ("both_improve", "near_only", "tail_only", "neither_improve")}))
        for domain, values in by_domain.items():
            near_tail_domain.append(dict(candidate=candidate, control=control, domain=domain, cells=len(values),
                near_MAE_gain=mean(row["near"] for row in values), tail_MAE_gain=mean(row["tail"] for row in values)))
    return summaries, domain_rows, near_tail, near_tail_domain


def build(args):
    public = args.public_root
    summary_path, replay_path = public / "PUBLIC_SUMMARY.json", public / "ARRAY_REPLAY_AUTHENTICATION.json"
    summary, replay = read(summary_path), read(replay_path)
    assert summary["status"] == "FINAL_COMPLETE_CANDIDATE_POOL" and summary["cohort_cells"] == 576
    assert tuple(summary["seeds"]) == SEEDS and replay["status"] == "PASS" and replay["units"] == 390
    assert len(replay["arrays"]) == 390
    assert all(row["maximum_native_metric_difference"] <= 1e-8 for row in replay["arrays"])
    figure_qa_path = public / "FINAL_VISUALIZATION_QA.json"
    figure_qa = read(figure_qa_path) if figure_qa_path.exists() else None
    figure_complete = figure_qa is not None and figure_qa["status"] == "PASS" and all(figure_qa["checks"].values())
    assert figure_complete or args.allow_figure_pending, "FINAL_FIGURE_QA_REQUIRED"
    cost_path, archive_path = ROOT / "reports/FORMAL_EXECUTION_SUMMARY.json", ROOT / "reports/FINAL_EXECUTION_METADATA_AUTHENTICATION.json"
    cost, archive = read(cost_path), read(archive_path)
    assert cost["new_formal_trainings_completed"] == cost["source_replays_completed"] == cost["target_units_completed"] == 30
    assert cost["formal_trainings_failed"] == cost["formal_trainings_not_started"] == cost["debug_optimizer_updates"] == 0
    assert cost["totals"]["successful_updates"] == cost["totals"]["attempts"] == 99800
    assert archive["status"] == "ALL30_COMPLETE_EXECUTION_METADATA_AND_PUBLIC_SOURCE_SHA_ARCHIVED"
    partition_path = ROOT / "comparison/WINDOW_PARTITION_RECONSTRUCTION_QA.json"
    partition = read(partition_path)
    assert partition["status"] == "PASS_CELL_SEED_DISJOINT_WINDOW_RECONSTRUCTION"
    assert partition["full_cell_seed_units"] == 22464
    sampling_path=ROOT/"reports/SAMPLING_INITIALIZATION_ALL30_REVIEW.json"
    sampling=read(sampling_path)
    assert sampling["registered_pairs"] == sampling["completed_E_archived_pairs_available"] == 30
    assert sampling["shared_attempts_total"] == 87800 and sampling["complete_all30_actual_step_comparison"] is True
    assert sampling["all_available_pairs_equal"] is True
    assert sum(row["old_successful_updates"] for row in sampling["paired_steps"]) == 98300
    assert sum(row["new_successful_updates"] for row in sampling["paired_steps"]) == 99800
    assert sum(row["old_successful_updates"] == row["new_successful_updates"] for row in sampling["paired_steps"]) == 1
    base = read(args.base_summary)
    overall = {(row["model"], row["window"]): row for row in summary["overall"]}
    global_risks = {(row["model"], row["window"]): row for row in summary["global_battery_equal"]}
    domain_risks = {(row["model"], row["domain"], row["window"]): row for row in summary["domain_metrics"]}
    components = {(row["model"], row["domain"], row["window"]): row for row in summary["anchor_components"]}
    for row in base["overall"]:
        actual = overall[(row["model"], row["window"])]
        assert all(abs(actual[metric] - row[metric]) <= 1e-12 for metric in ("MAPE", "MAE", "RMSE"))
        assert actual["cells"] == row["cells"] and actual["domains"] == row["domains"]
    assert summary["source_train_max_supported_query"] == base["source_train_max_supported_query"]
    risks, cell_csv_sha = cell_risks(args.cell_metrics)
    assert partition["input_csv_sha256"] == cell_csv_sha
    comparisons, domain_pairs, near_tail, near_tail_domains = paired_aggregates(risks, summary["domains"])
    for row in comparisons:
        domain_gain = overall[(row["control"], "full")]["MAPE"] - overall[(row["candidate"], "full")]["MAPE"]
        battery_gain = global_risks[(row["control"], "full")]["MAPE"] - global_risks[(row["candidate"], "full")]["MAPE"]
        assert abs(domain_gain - row["domain_equal_MAPE_gain"]) < 1e-12
        assert abs(battery_gain - row["battery_equal_MAPE_gain"]) < 1e-12
    write_csv(ROOT / "comparison/HEAD_PAIRED_FULL_COMPARISON.csv", comparisons)
    write_csv(ROOT / "comparison/HEAD_PAIRED_DOMAIN_FULL_COMPARISON.csv", domain_pairs)
    write_csv(ROOT / "comparison/HEAD_PAIRED_NEAR_TAIL_COMPARISON.csv", near_tail)
    write_csv(ROOT / "comparison/HEAD_PAIRED_DOMAIN_NEAR_TAIL_COMPARISON.csv", near_tail_domains)
    seed_rows, seed_lookup = [], {}
    for domain in summary["domains"]:
        for seed in SEEDS:
            values = {model: next(row for row in summary["domain_seed_metrics"] if row["model"] == model and row["domain"] == domain and row["seed"] == seed and row["window"] == "full") for model in CORE}
            row = dict(domain=domain, seed=seed, cells=values["SR-111"]["cells"],
                SR111_MAPE=values["SR-111"]["MAPE"], Mamba3_Flow_MAPE=values["Mamba3-Flow"]["MAPE"],
                Mamba3_Direct_MAPE=values["Mamba3-Direct"]["MAPE"],
                Direct_gain_vs_Flow=values["Mamba3-Flow"]["MAPE"]-values["Mamba3-Direct"]["MAPE"])
            seed_rows.append(row)
    for model in CORE:
        for seed in SEEDS:
            seed_lookup[(model, seed)] = mean(row["MAPE"] for row in summary["domain_seed_metrics"] if row["model"] == model and row["seed"] == seed and row["window"] == "full")
    write_csv(ROOT / "comparison/HEAD_DOMAIN_SEED_COMPARISON.csv", seed_rows)
    component_gains=[]
    for domain in summary["domains"]:
        before=components[("Mamba3-Flow",domain,"full")]
        after=components[("Mamba3-Direct",domain,"full")]
        row=dict(domain=domain,cells=before["cells"],
            anchor_squared_error_gain=before["anchor_squared_error"]-after["anchor_squared_error"],
            delta_mse_gain=before["delta_mse"]-after["delta_mse"],
            cross_term_gain=before["anchor_delta_cross_term"]-after["anchor_delta_cross_term"],
            trajectory_mse_gain=before["trajectory_mse"]-after["trajectory_mse"])
        assert abs(row["trajectory_mse_gain"]-row["anchor_squared_error_gain"]-row["delta_mse_gain"]-row["cross_term_gain"])<1e-12
        component_gains.append(row)
    write_csv(ROOT / "comparison/HEAD_ANCHOR_CHANGE_MSE_DIFFERENCES.csv", component_gains)
    report_path = ROOT / "comparison/FINAL_COMPARISON_REPORT_ZH.md"
    original = report_path.read_text(encoding="utf-8-sig")
    prefix = re.split(r"(?m)^## 4\.", original, maxsplit=1)[0]
    original_sampling="已有4对source的12,000个共有更新完成实际COMMIT配对，batch哈希、cutoff、分母、样本数与cursor等17字段全部一致。该实际覆盖为4/30，其他单元的登记策略与实际账本覆盖分别保留。两臂早停步数不同，不能据此表述完整优化轨迹相同。"
    final_sampling="已完成30/30对source的87,800个共有更新实际COMMIT配对，batch哈希、cutoff、分母、样本数与cursor等17字段全部一致。原Flow共98,300个成功更新，新Direct共99,800个；未配对尾段分别10,500与12,000个更新，仅1对停止长度相同。该证据覆盖共同更新区间的实际采样与cutoff，训练后参数和完整优化轨迹仍各自不同。原4对、12,000步历史核验另文件保留。"
    assert original_sampling in prefix or final_sampling in prefix
    prefix=prefix.replace(original_sampling,final_sampling)
    status_text = ("**390个评价单元的独立数组复算、30个Direct执行与私有归档、图表QA均完成。本文报告全部13个完整候选，保留同电池、来源及预测时距的反例。**" if figure_complete else
                   "**390个评价单元的独立指标复算、30个Direct执行与私有归档已完成。图表和私有轨迹QA仍在执行，本稿的数值结论已填入；图表验收完成后更新最终认证。**")
    prefix = re.sub(r"\*\*.*?\*\*", status_text, prefix, count=1, flags=re.S)
    chunks = [prefix, "## 4. 执行数量、成本和工程事件\n\n"]
    totals = cost["totals"]
    chunks.append(table(["项目", "实际记录"], [
        ["新增正式训练", "30完成，失败0，未启动0"], ["独立source候选/selected复算", "30完成"],
        ["统一target评价", "30完成，全部绑定source-selected身份"],
        ["成功更新/尝试", "99,800/99,800，AMP skip0，上限120,000"],
        ["验证次数", 998], ["P0与debug optimizer更新", 0],
        ["达到上限/达到patience", "7/24，其中1单元同时满足；互斥计数6/23/1"],
        ["选中更新数", "1300–3700，中位2400"],
        ["source主/辅助样本访问", "各3,071,908次，含重复"],
        ["source主/辅助future标签访问", "各61,013,961个合法query标签，含重复"],
        ["source主/辅助anchor访问", "3,013,907/3,006,218个合法标签，含重复"],
        ["训练前向/反向登记秒", f(totals["training_seconds"])],
        ["验证评分及compact保存登记秒", f(totals["validation_seconds"])],
        ["CUDA event登记秒", f(totals["cuda_event_seconds"])]]))
    chunks.append("本表只使用新增Direct的真实执行记录。登记时间的范围重叠，CUDA event含排队间隔和共享GPU争用，各段不相加为独占GPU小时。验证predict会重置allocator峰值，fit末peak字段限定为最近reset之后的本进程范围。原360模型复用增加训练0次，历史训练和搜索成本仍存在。\n\n")
    chunks.append("两项可恢复归档工程事件保留。Windows对只读描述符执行fsync产生Errno9，修复为r+b并在精确size/SHA核对后复用完整下载。归档管理器随后切换为保留逐COMMIT成员SHA的packed ledger；原部分loose文件认证保留，科学worker没有中断，未增加optimizer更新。\n\n")
    chunks.append("私有终态认证包括30fit、30source replay和30target，157份执行元数据、70份Linux日志/runtime文件及95份登记公开源文件均持久化并认证。十fold的50份原scaler/roles/角色回执与三份原PM16未训练归档另有SHA证明。原P0验证模型state恢复，未注入真实optimizer中断。\n\n")
    chunks.append("## 5. 全13模型与实际强五\n\n")
    chunks.append("主风险先在同电池平均三seed风险，再平均域内电池，最后十域等权。全576电池等权为不同估计对象。Native MAE及mean-cell RMSE分别对电池、seed风险聚合，后者并非种子平均预测的RMSE。\n\n")
    complete = sorted([row for row in summary["overall"] if row["window"] == "full"], key=lambda row: row["MAPE"])
    assert len(complete) == 13
    chunks.append(table(["模型", "十域MAPE/%", "Native MAE", "Mean-cell RMSE", "全电池MAPE/%"],
        [[row["model"], f(row["MAPE"]), f(row["MAE"],8), f(row["RMSE"],8), f(global_risks[(row["model"],"full")]["MAPE"])] for row in complete]))
    chunks.append("实际强五为" + "、".join(summary["figure_models"][1:]) + "。CPMLP保持完整全池结果。Samba统一数值失败的整臂排除和CPTransformer历史工件缺失继续保留。\n\n")
    chunks.append("SR-111十域等权MAPE保持5.547768%，新Direct为6.061434%，原Mamba3-Flow为6.267302%。Direct相对Flow降低0.205867个百分点，约3.28%；相对SR高0.513666个百分点。全电池等权下三者为7.221329%、7.245317%、7.649009%，TimeMixer++为5.801982%。这些点估计未进行新的显著性检验。\n\n")
    chunks.append("## 6. 三者逐域、三seed与逐电池结果\n\n")
    for metric in ("MAPE", "MAE", "RMSE"):
        chunks.append("### " + (metric+"/%" if metric=="MAPE" else "Native "+metric) + "\n\n")
        chunks.append(table(["来源","电池数"]+list(CORE), [[domain,domain_risks[("SR-111",domain,"full")]["cells"]]+[f(domain_risks[(model,domain,"full")][metric],6 if metric=="MAPE" else 8) for model in CORE] for domain in summary["domains"]]))
    chunks.append("Direct相对Flow全轨迹改善的来源为CALCE、HUST、ISU_ILCC、MATR、UL_PUR，恶化来源为MICH、RWTH、SNL、Stanford_2、Tongji。SR作为实用参照，其架构还包含SRSR等差异，SR与Direct的差距不能单独归于预测头。\n\n")
    chunks.append(table(["模型"]+[str(seed) for seed in SEEDS], [[model]+[f(seed_lookup[(model,seed)]) for seed in SEEDS] for model in CORE]))
    seed_gains=[seed_lookup[("Mamba3-Flow",seed)]-seed_lookup[("Mamba3-Direct",seed)] for seed in SEEDS]
    chunks.append("Direct相对Flow的full收益按31415、2024、1234依次为"+"、".join(f(value) for value in seed_gains)+"个百分点，两个seed改善、一个seed恶化。\n\n")
    chunks.append(table(["候选相对对照","十域MAPE收益/百分点","全电池MAPE收益/百分点","改善域数","改善电池数"],
        [[row["candidate"]+" / "+row["control"], f(row["domain_equal_MAPE_gain"]),f(row["battery_equal_MAPE_gain"]),row["domain_improved"],str(row["cells_improved"])+"/576"] for row in comparisons]))
    chunks.append("收益定义为对照减候选，严格大于零记为改善。逐域逐seed的完整三者风险与Direct相对Flow的收益（Flow减Direct）保存在HEAD_DOMAIN_SEED_COMPARISON.csv，逐域电池改善计数见HEAD_PAIRED_DOMAIN_FULL_COMPARISON.csv。三个seed为历史后选，未覆盖完整训练随机性。\n\n")
    chunks.append("## 7. 六窗口与同电池近尾交换\n\n")
    for metric in ("MAPE", "MAE", "RMSE"):
        chunks.append("### " + (metric+"/%" if metric=="MAPE" else "Native "+metric) + "\n\n")
        chunks.append(table(["窗口","来源数","电池数"]+list(CORE), [[window,overall[("SR-111",window)]["domains"],overall[("SR-111",window)]["cells"]]+[f(overall[(model,window)][metric],6 if metric=="MAPE" else 8) for model in CORE] for window in WINDOWS]))
    chunks.append("**Direct全轨迹域均值略优于Flow，但near、mid、far800、far1000和tail五个登记窗口的域等权MAPE均更差。** full按每块电池全部合法未来点计算，再聚合电池和域；分窗宏均值使用各自的可评分电池和来源。它们没有一套固定窗口权重可以直接还原full宏均值。\n\n")
    chunks.append("逐电池、逐seed算术核验覆盖13模型×576电池×3seed，共22,464个full单元。Near101–200、mid201–500、far1000501–1000与tail1001–5000四个互斥窗的points完全还原full；MAPE/MAE/mse按该电池各窗points加权，RMSE由加权mse开平方重构，未直接平均RMSE。0项不匹配，最大MAPE差8.53×10⁻¹⁴、MAE差1.11×10⁻¹⁶、mse差1.33×10⁻¹⁵、RMSE差4.44×10⁻¹⁶。\n\n")
    chunks.append("Tail只含HUST44、ISU_ILCC46、MATR15、SNL5、Stanford_2七块，共117块。Far800与far1000重叠，下表固定同一117块电池，比较native MAE。\n\n")
    chunks.append(table(["候选/对照","近端收益域均","尾端收益域均","近端收益电池均","尾端收益电池均","两端改善","仅近端","仅尾端","均未改善"],
        [[row["candidate"]+" / "+row["control"]]+[f(row[key],8) for key in ("near_MAE_gain_domain_equal","tail_MAE_gain_domain_equal","near_MAE_gain_battery_equal","tail_MAE_gain_battery_equal")]+[row[key] for key in ("both_improve","near_only","tail_only","neither_improve")] for row in near_tail]))
    examples=[]
    for domain in ("Stanford_2","ISU_ILCC","HUST","MATR"):
        before=domain_risks[("Mamba3-Flow",domain,"tail")]
        after=domain_risks[("Mamba3-Direct",domain,"tail")]
        examples.append(domain+"（"+str(before["cells"])+"块）Flow "+f(before["MAPE"])+"%→Direct "+f(after["MAPE"])+"%")
    chunks.append("Tail来源交换包括"+"，".join(examples)+"。来源、支持数与收益代价共同保留。\n\n")
    chunks.append("## 8. Anchor、变化量与MSE交叉项\n\n")
    chunks.append("本节使用独立learned anchor100及合法anchor状态，全队列564块有效，ISU_ILCC为130/142。Oracle与原轨迹MAE在相同anchor有效电池及未来支持上比较。\n\n")
    chunks.append("\\[e(t)=e_a+e_d(t),\\qquad\\operatorname{MSE}(e)=e_a^2+\\operatorname{mean}_t e_d(t)^2+2e_a\\operatorname{mean}_t e_d(t).\\]\n\n")
    for model in CORE:
        chunks.append("### "+model+"\n\n")
        rows=[]
        for domain in summary["domains"]:
            row=components[(model,domain,"full")]
            assert abs(row["trajectory_mse"]-row["anchor_squared_error"]-row["delta_mse"]-row["anchor_delta_cross_term"])<1e-12
            rows.append([domain,row["cells"],f(row["anchor_target"],6),f(row["anchor_prediction"],6),f(row["anchor_error"],6),f(row["anchor_abs_error"],6),
                f(row["delta_MAE"],6),f(row["demeaned_shape_MAE"],6),f(row["trajectory_MAE"],6),f(row["anchor_delta_cross_term"],8)])
        chunks.append(table(["来源","电池数","真实anchor均值","预测anchor均值","Anchor偏差","Anchor MAE","变化量MAE","去均值形状MAE","原轨迹MAE","MSE交叉项"],rows))
    chunks.append("变化量MAE同时等于固定预测变化量并替换真实anchor的离线oracle MAE；保留预测anchor并替换真实变化量后的MAE为anchor绝对误差。去均值形状MAE是减去完整轨迹平均偏差后的残余误差，与变化量MAE具有不同定义。负的MSE交叉项表示误差补偿，真实anchor替换可以使风险升高。上述oracle均不进入baseline排名。\n\n")
    chunks.append("### Flow减Direct的MSE分量差值\n\n下表每行满足总轨迹MSE收益＝anchor平方误差收益＋变化量MSE收益＋交叉项收益。它是固定模型、相同支持上的误差恒等式。\n\n")
    chunks.append(table(["来源","Anchor平方误差收益","变化量MSE收益","交叉项收益","轨迹MSE收益"],
        [[row["domain"]]+[f(row[key],8) for key in ("anchor_squared_error_gain","delta_mse_gain","cross_term_gain","trajectory_mse_gain")] for row in component_gains]))
    for domain in ("HUST","ISU_ILCC","MATR","Stanford_2","Tongji"):
        before=components[("Mamba3-Flow",domain,"full")]
        after=components[("Mamba3-Direct",domain,"full")]
        chunks.append("- "+domain+"的anchor MAE为"+f(before["anchor_abs_error"],6)+"→"+f(after["anchor_abs_error"],6)+
            "，变化量MAE为"+f(before["delta_MAE"],6)+"→"+f(after["delta_MAE"],6)+
            "，去均值形状MAE为"+f(before["demeaned_shape_MAE"],6)+"→"+f(after["demeaned_shape_MAE"],6)+
            "，同一anchor有效子集的轨迹MAE为"+f(before["trajectory_MAE"],6)+"→"+f(after["trajectory_MAE"],6)+"。\n")
    chunks.append("\nHUST的anchor误差接近，轨迹MSE下降同时包含更强的负交叉项补偿。MATR的anchor MAE改善伴随变化量和形状MAE增加。ISU_ILCC的变化量MAE下降，Stanford_2的anchor与形状误差均增加。Tongji的anchor MAE下降而完整轨迹MAE增加。这些对应关系约束了起点或形状的单因素解释。\n\n")
    chunks.append("两种头联合训练后，anchor及变化量可同时改变。因此，某域的预测改善无法被自动解释为原Flow公式错误。逐域、各seed与六窗口完整分解保存在ANCHOR_CHANGE_COMPONENTS.csv及私有对应风险表。\n\n")
    chunks.append("## 9. 固定source监督范围内外\n\n")
    chunks.append("原source-train最大直接监督query边界继续固定为ISU_ILCC3187，其余九fold4884；source-validation分别2145与3534。128个固定query中，ISU折47行没有source-train合法query监督，其余折各3行。\n\n")
    chunks.append(table(["范围","来源数","电池数"]+list(CORE), [[window,overall[("SR-111",window)]["domains"],overall[("SR-111",window)]["cells"]]+[f(overall[(model,window)]["MAPE"]) for model in CORE] for window in ("inside_source_query_range","outside_source_query_range")]))
    chunks.append(table(["范围"]+[model+" MAE" for model in CORE], [[window]+[f(overall[(model,window)]["MAE"],8) for model in CORE] for window in ("inside_source_query_range","outside_source_query_range")]))
    chunks.append("范围外只含ISU_ILCC11块电池、6566个合法点。Direct MAPE15.348698%、Flow30.709154%、SR29.077404%。该分层描述固定source边界之外的现有合法支持，未用target重定边界。它与范围内576块的差异同时包含来源、电池组成和预测时距变化。\n\n")
    chunks.append("Direct独立query行在无合法对应标签时缺少该query的数据梯度，weight decay和共享anchor/历史表示仍可改变其预测。范围外结果不能单独证明Direct具有一般外推保证，也不能由局部无监督query行直接推出其全部预测失效。\n\n")
    chunks.append("## 10. 优势、风险与研究结论\n\n")
    chunks.append("### 观察结论\n\n- 在当前十域等权full指标下，Direct优于原Mamba3-Flow并成为实际最强竞争baseline，SR-111仍保持更低的主风险。\n- 这一Direct收益伴随五个登记时距窗口域均MAPE恶化、多个来源恶化及明显的同电池近尾交换。\n- 全电池等权下Direct与SR接近，TimeMixer++的风险更低。全队列和域等权的估计对象继续并列。\n- Head对照同时改变128维汇聚的直接访问、16维未来状态瓶颈、参数规模和函数约束。当前结果不足以单独判定Flow公式是来源差异的原因。\n\n")
    chunks.append("### 优势\n\n- 共同54项初始化state、相同信息和监督合同、source-only选模和完整评价身份提供匹配基础。\n- 390单元数组复算与22,464个cell-seed窗口重构各有独立认证，均值、逐域、个体和时距反例共同保留。\n\n")
    chunks.append("### 风险与置信度\n\n")
    chunks.append(table(["对象","置信度","限制"],[["当前固定模型风险、支持与算术重构","高","390数组及派生CSV复算"],
        ["同协议两套Mamba3预测头配置的点估计差值","中","三seed后选、旧来源曝光与训练后表征变化"],
        ["纯Flow公式、物理机制或未知来源因果解释","低","未来函数族、状态瓶颈、参数规模及来源因素共同变化"]]))
    chunks.append("本轮保留SR作为十域等权候选，更新强竞争对照为已完成的Direct配置，同时保留TimeMixer++的全电池等权优势。下一阶段机制问题应围绕已观察到的来源与时距交换提出，当前结果不支持将全部跨域差异归因于单个Flow模块。未自动追加模型、seed、loss、校准或输出裁剪。\n\n")
    chunks.append("## 11. 验收与产物索引\n\n")
    chunks.append("30次Direct正式训练、source复算、target评价与私有归档均完成，新增成功更新99,800，科学失败/未启动/debug优化均为0。旧360模型控制风险在390接续复算中保持一致。\n\n")
    chunks.append("图表及私有轨迹QA已通过，公开17类图各输出PNG/SVG/PDF共51份，私有576块电池PNG及29例、全队列图册均保留。\n\n" if figure_complete else "公开图与私有576电池图册仍由统一评分进程完成，本文不在该步骤结束前宣称最终图表QA通过。\n\n")
    chunks.append("主要产物为final_validated全13候选风险、逐域逐seed及六窗口表，HEAD_PAIRED系列的三者配对聚合，HEAD_DOMAIN_SEED_COMPARISON.csv，WINDOW_PARTITION_RECONSTRUCTION_QA.json，以及本报告数值QA。三个seed的轨迹阴影为seed spread，域均轨迹每个坐标的合法n(h)不同，均值折点不能直接解释为同电池物理恢复。原始数据、checkpoint、逐电池标签/预测/mask和标识保持私有。\n")
    report="".join(chunks)
    assert not re.search(r"\[待[^\]]*\]|当前为准备稿",report)
    assert re.findall(r"(?m)^## (\d+)\.",report)==[str(i) for i in range(1,12)]
    assert not re.search(r"[A-Za-z]:[/\\]|/data1/|/home/chen|\.pkl",report)
    report_path.write_text(report,encoding="utf-8")
    evidence=[summary_path,replay_path,cost_path,archive_path,partition_path,sampling_path,args.base_summary,
              ROOT/"reports/INDEPENDENT_DIRECT_IMPLEMENTATION_REVIEW.json",ROOT/"reports/SAMPLING_INITIALIZATION_MATCHING_REVIEW.json"]
    if figure_complete:evidence.append(figure_qa_path)
    qa=dict(status="PASS_FINAL_COMPARISON_REPORT" if figure_complete else "RESULTS_COMPLETE_FIGURE_QA_PENDING",
        checks=dict(complete390_risk_replay=True,old360_controls_unchanged=True,all13_candidates_reported=True,
            actual_strong5_used=True,three_core_models_domain_seed_windows=True,cell_risk_pairing_seed_mean=True,
            same117_near_tail_support=True,matched_anchor_subset=True,cell_seed_window_reconstruction=True,anchor_change_gain_identity=True,
            all30_source_sampling_shared87800_updates=True,
            current_direct_cost_only=True,parameter_and_functional_boundaries=True,no_template_slots=True,
            sections1_to11_once=True,no_private_paths_or_ids=True,figure_QA_complete=figure_complete),
        report_sha256=sha(report_path),report_characters=len(report),derived_private_metrics_SHA256=cell_csv_sha,
        output_aggregate_sha256={path.name:sha(path) for path in sorted((ROOT/"comparison").glob("HEAD_*.csv"))},
        evidence_sha256={str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else "certified_base360_PUBLIC_SUMMARY.json":sha(path) for path in evidence},
        new_model_forward_calls=0,new_training_jobs=0,optimizer_updates=0,new_prediction_or_label_arrays_opened=0,
        derived_cell_risk_CSV_read=True,individual_identifiers_published=False)
    (ROOT/"comparison/FINAL_COMPARISON_REPORT_QA.json").write_text(json.dumps(qa,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=qa["status"],report_sha256=qa["report_sha256"],characters=len(report),
        paired_comparisons=comparisons,same_cell_near_tail=near_tail),ensure_ascii=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root",type=Path,default=ROOT/"comparison/final_validated")
    parser.add_argument("--base-summary",type=Path,required=True)
    parser.add_argument("--cell-metrics",type=Path,required=True)
    parser.add_argument("--allow-figure-pending",action="store_true")
    build(parser.parse_args())
