"""Finalize readable M0 report from verified results; never changes scientific gates."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from m0_common import OUT, FOLDS, read_json


def rows(path):
    with path.open(encoding="utf-8") as f: return list(csv.DictReader(f))
def mean(values): return float(np.mean([float(v) for v in values]))


def main():
    gate = read_json(OUT / "P1_GATE.json"); decision = read_json(OUT / "final_decision.json")
    complete = read_json(OUT / "M0_COMPLETION.json"); assert complete["status"] == "COMPLETE"
    assert read_json(ROOT / "audit/M0_FINAL_ARTIFACT_AUDIT.json")["status"] == "PASS"
    assert read_json(ROOT / "audit/M0_RESUME_REPLAY_AUDIT.json")["status"] == "PASS"
    assert read_json(ROOT / "audit/M0_SMOKE_ISOLATION_AUDIT.json")["status"] == "PASS"
    assert read_json(ROOT / "report/figures/m0_anchored_mamba2/QA.json")["status"] == "VERIFIED_AFTER_VISUAL_REVIEW"
    p1 = rows(OUT / "P1_SUMMARY.csv"); p2 = rows(OUT / "P2_SUMMARY.csv")
    candidate = gate["selected_candidate"]; bf = rows(OUT / "P2_BATTERY_FIRST_FOLD_MEANS.csv")
    resource = rows(OUT / "M0_RESOURCE_DECOMPOSITION.csv")
    profile = read_json(ROOT / "audit/M0_MATCHED_INPUT_RUNTIME_PROFILE.json")
    support = read_json(ROOT / "audit/M0_VALIDATION_SUPPORT_AUDIT.json")
    metrics = rows(OUT / "M0_METRIC_SUPPLEMENT.csv")
    domain_metrics = rows(OUT / "M0_DOMAIN_METRIC_SUPPLEMENT.csv")
    perturb = rows(OUT / "M0_PERTURBATION_SUMMARY.csv")
    paired_means = {v: mean([b["three_seed_battery_first_mape_percent"] for b in bf if b["variant"] == v]) for v in ("R0", candidate)}
    lines = ["# M0 — Anchored Mamba2 Fair Revalidation", "",
        f"**DONE：P0通过，P1 16/16，P2 24/24（其中8个为本轮seed2024复用）；共32个正式fit。最终决策：`{decision['status']}`。**", "",
        f"本轮三种子四配置：R0={paired_means['R0']:.6f}%，{candidate}={paired_means[candidate]:.6f}%，MAPE降低{decision['three_seed_macro_gain_pp']:.6f}个百分点。",
        "全部数字是 `source-validation development evidence`；outer target与Na/Zn未评估。M0筛选通过不等于论文创新或物理机制已证实。", "",
        "## PLAN", "", "核心问题：在相同前100循环信息、真实SOH100 anchor与原direct head下，替换history mixer是否有稳定开发收益。",
        "统计视角审查配对与重复电池；模型视角审查官方residual carry、位置与容量；工程视角审查数值、环境、资源及续跑。",
        "预算在P1前锁定：R0/R1/R2/R3四配置seed2024；通过后仅一款候选+R0补42/3407。每fit最多40epochs、patience10。",
        "AdamW lr3e-4、wd1e-4、B32、clip1；训练AMP FP16且损失先转FP32；选择与所有推理评价FP32。没有预训练、restart、correction或额外变体。",
        "R1：官方Mamba2 Block4，d128/state64/conv4/expand2/head64，无position；R2仅增加与R0同形状零初始化position；R3为训前无标签容量搜索的expand2/state128。", "",
        "## EXECUTED", "", "实际环境：WSL Ubuntu，Python3.12.3，torch2.8.0+cu126，mamba-ssm2.3.2.post1，RTX4060 Laptop8GiB，串行GPU。",
        "实际pytest：23 PASS、0 FAIL、0 ERROR、0 SKIP。初始compiler/linker/header失败日志全部保留；gcc补装，头文件本地解包，没有升级torch或系统libc/Python。",
        f"全部fit实际训练epoch总数：{sum(int(r['epochs']) for r in resource)}；选模与保存resume所计训练循环wall总和：{sum(float(r['fit_wall_s']) for r in resource):.2f}s。该值不含数据预处理、最终诊断与环境修复。",
        "真实执行入口（当前解释器 `/home/polaris/.venvs/tirex2/bin/python`）：", "", "```bash",
        "python scripts/run_m0_anchored_mamba2.py --preflight",
        "python scripts/run_m0_anchored_mamba2.py --stage p1 --resume",
        "python scripts/run_m0_anchored_mamba2.py --stage p2 --resume",
        "python scripts/audit_m0_anchored_mamba2.py --aggregate-only",
        "python scripts/profile_m0_matched_inputs.py",
        "python scripts/inspect_m0_hidden_representations.py",
        "python scripts/describe_m0_evidence.py",
        "python scripts/plot_m0_anchored_mamba2.py",
        "python scripts/verify_m0_delivery.py",
        "```", "",
        "完成产物逐cell有COMPLETE、manifest、epoch history、per-battery CSV和selected权重SHA。本机权重保留，Git/ZIP只包含轻量证据。",
        "完成后再次执行P1/P2 --resume，所有已完成fit证据字节未改变；R0 source小批次smoke及resume保持1epoch、SMOKE_ONLY且无COMPLETE。", "",
        "## P1 全部模型与负结果", "",
        "|模型|四配置MAPE %|R0−模型 pp|正向配置|最坏回退 pp|active参数|", "|---|---:|---:|---:|---:|---:|"]
    for variant in ("R0", "R1", "R2", "R3"):
        rs = [r for r in p1 if r["variant"] == variant]; item = gate["candidates"].get(variant)
        extra = f"{item['mean_gain_pp']:.6f}|{item['positive_folds']}/4|{max(0, item['worst_regression_pp']):.6f}" if item else "—|—|—"
        lines.append(f"|{variant}|{mean(r['source_val_mape_percent'] for r in rs):.6f}|{extra}|{rs[0]['active_parameters']}|")
    lines += ["", "|模型|配置|MAPE %|gain pp|选中epoch|实际epoch|训练循环wall s|峰值allocated GiB|状态|",
        "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in p1:
        rr = next(x for x in resource if x["variant"] == r["variant"] and x["fold"] == r["fold"] and x["seed"] == "2024")
        lines.append(f"|{r['variant']}|{r['fold']}|{float(r['source_val_mape_percent']):.6f}|{float(r['gain_pp']):+.6f}|{r['selected_epoch']}|{rr['epochs']}|{float(r['train_wall_seconds']):.2f}|{float(r['peak_allocated_bytes']) / 1024**3:.3f}|COMPLETE|")
    lines += ["", "R3的ISU_ILCC回退0.101081pp。R2−R1的显式position对照仅seed2024：平均改善0.015739pp，3/4配置正向，ISU_ILCC轻微退步。没有对R1另做三种子确认，因此普遍独立位置增益仍为UNKNOWN。",
        "R3 active686736与R0 690784相差0.586001%，符合≤5%；匹配后平均仍正向但比R1/R2弱，增大state没有一致收益。容量与状态配置仍混杂。",
        f"P1全部候选C1–C5通过；四配置平均增益最大的{candidate}被锁定进入P2，选择使用开发validation，不是无偏测试。", "",
        "## P2 三种子配对与预注册判定", "", "先在(fold,battery_id)内平均seed误差，再域等权、配置等权；没有将重复电池或seed当独立样本。",
        "|seed|配置|R0 MAPE %|R2 MAPE %|gain pp|", "|---:|---|---:|---:|---:|"]
    for seed in (2024, 42, 3407):
        for fold in FOLDS:
            a = next(r for r in p2 if r["variant"] == "R0" and r["fold"] == fold and int(r["seed"]) == seed)
            b = next(r for r in p2 if r["variant"] == candidate and r["fold"] == fold and int(r["seed"]) == seed)
            lines.append(f"|{seed}|{fold}|{float(a['source_val_mape_percent']):.6f}|{float(b['source_val_mape_percent']):.6f}|{float(b['gain_pp']):+.6f}|")
    lines += ["", "|聚合|R0−R2 pp|", "|---|---:|"]
    for seed, gain in decision["seed_gains_pp"].items(): lines.append(f"|seed {seed} 四配置|{gain:+.6f}|")
    for fold, gain in decision["fold_gains_pp"].items(): lines.append(f"|{fold} 三种子|{gain:+.6f}|")
    lines += [f"|三种子四配置|{decision['three_seed_macro_gain_pp']:+.6f}|", "",
        f"正向配对{decision['positive_pairs']}/12；正向seed均值{sum(x > 0 for x in decision['seed_gains_pp'].values())}/3；正向配置均值{sum(x > 0 for x in decision['fold_gains_pp'].values())}/4；最坏配置平均回退{max(0, -min(decision['fold_gains_pp'].values())):.6f}pp。",
        f"原门槛未更改，最终为 **`{decision['status']}`**。种子确认全部完成，没有因结果增加seed或调参。", "",
        "## Horizon、源域风险与覆盖", "",
        f"四配置validation共有{support['unique_physical_batteries']}节独立物理电池，{support['fold_battery_appearances']}次配置内出现；这些出现次数不能作为独立n。",
        "|指标|R0三种子宏平均|R2三种子宏平均|配置内电池支持次数（去除seed重复）|", "|---|---:|---:|---:|"]
    for key in ("mape_percent", "mae", "rmse", "signed_bias", "relative_bias_percent", "tau50_mape_percent", "tau100_mape_percent", "tau200_mape_percent", "h50_mape_percent", "h100_mape_percent", "h200_mape_percent", "h400_mape_percent", "long_mape_percent"):
        a = next(r for r in metrics if r["stage"] == "P2" and r["variant"] == "R0" and r["metric"] == key)
        b = next(r for r in metrics if r["stage"] == "P2" and r["variant"] == candidate and r["metric"] == key)
        lines.append(f"|{key}|{float(a['four_fold_battery_first_seed_mean']):.6f}|{float(b['four_fold_battery_first_seed_mean']):.6f}|{a['fold_battery_appearances']}|")
    lines += ["", "tau50/100/200沿用T1点定义index100+tau（物理循环101+tau）；h50/100/200/400是从index100开始的累计未来区间，long为未来>400。",
        "负结果：R2最早50-cycle累计窗口MAPE比R0高0.023081pp，available long-horizon高0.033662pp；signed/relative bias亦增加。整体MAPE改善不能解释为所有预测时段都改善。",
        "缺失点严格mask排除；long只覆盖仍有有效标签的电池，覆盖数与有效点数见M0_VALIDATION_SUPPORT_AUDIT，不可把其差值直接当等样本寿命效应。",
        "全部per-source-domain MAPE、MAE、RMSE、bias与horizon见M0_DOMAIN_METRIC_SUPPLEMENT.csv。下面是在每电池先平均三seed后的source-domain风险分布，std是域间描述标准差，不是估计误差。", "",
        "|配置|模型|source-domain risk std %|max MAPE %|最大风险source域|", "|---|---|---:|---:|---|"]
    for fold in FOLDS:
        for variant in ("R0", candidate):
            ds = [r for r in domain_metrics if r["stage"] == "P2" and r["variant"] == variant and r["fold"] == fold and r["metric"] == "mape_percent"]
            worst = max(ds, key=lambda r: float(r["battery_first_seed_mean"]))
            lines.append(f"|{fold}|{variant}|{np.std([float(r['battery_first_seed_mean']) for r in ds]):.6f}|{float(worst['battery_first_seed_mean']):.6f}|{worst['domain']}|")
    lines += ["", "## 实测时间、吞吐与显存", "",
        "逐字节相同合成输入、同设备、FP32、K100、B1/16/32：每模型每配置5次预热与30次同步计时，分别记录128-query forward与含插值的5000点完整轨迹。",
        "下面为seed2024四配置的中位profile；推理吞吐取各profile的中位数，均非新机器性能保证。训练epoch中位数排除首epoch；内存峰值仍包含首epoch/JIT。",
        "|模型|稳态训练epoch s|loader s|forward/backward s|B1完整轨迹 ms|B16 ms|B32 ms|B32 batteries/s|训练峰值allocated/reserved GiB|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for variant in ("R0", "R1", "R2", "R3"):
        rs = [r for r in resource if r["variant"] == variant and r["seed"] == "2024"]
        ps = [p for p in profile["records"] if p["variant"] == variant and p["mode"] == "trajectory5000"]
        times = [float(np.median([p["median_ms"] for p in ps if p["batch_size"] == b])) for b in (1, 16, 32)]
        rate = float(np.median([p["batteries_per_second"] for p in ps if p["batch_size"] == 32]))
        training = [float(np.median([float(r[key]) for r in rs])) for key in ("steady_training_epoch_median_s", "steady_loader_median_s", "steady_forward_backward_median_s")]
        memory = [max(float(r[key]) for r in rs) for key in ("peak_training_allocated_GiB", "peak_training_reserved_GiB")]
        lines.append(f"|{variant}|{training[0]:.4f}|{training[1]:.4f}|{training[2]:.4f}|{times[0]:.3f}|{times[1]:.3f}|{times[2]:.3f}|{rate:.1f}|{memory[0]:.3f}/{memory[1]:.3f}|")
    lines += ["", "训练循环wall含每epoch验证/选模与resume保存，但不含数据预处理、模型构造和最终诊断/计时。早停epoch不同，所以不能只比较wall而忽略实际训练步数。",
        "原per-cell runtime_profile仅相同shape、随机值随训练RNG不同，保留原证据；严谨同输入比较使用M0_MATCHED_INPUT_RUNTIME_PROFILE。缓存reserved与首fit JIT影响峰值，不能声称纯模型显存因果优势。",
        "K100下本机Mamba没有仅凭O(K)就能推定的速度优势；结论应按实际表格读取。三张独立图与SVG/PDF/PNG、source CSV、QA位于report/figures/m0_anchored_mamba2。", "",
        "## 前缀、顺序与表示诊断", "", "|模型|扰动|MAPE %|相对FULL变化 pp|", "|---|---|---:|---:|"]
    for r in perturb:
        if r["stage"] == "P2": lines.append(f"|{r['variant']}|{r['diagnostic']}|{float(r['configuration_seed_macro_mape_percent']):.6f}|{float(r['change_vs_full_pp']):+.6f}|")
    lines += ["", "FIRST/LAST仅将标准化history evidence在原slots置零，保持100个位置slot/mask和原SOH100 anchor，不是K25/K50任务；reverse/shuffle仅重排content。",
        "R2三种子逆序与打乱宏平均变化分别仅−0.000296与−0.000598pp，而FIRST_25/LAST_25遮挡分别增加1.146600/1.189847pp。当前没有观察到强顺序依赖的宏平均证据。该结论只针对这些扰动；个体误差可能抵消，置零亦存在分布变化，不能证明完全不利用顺序。",
        "原始per-domain前缀最近20点斜率与绝对MAE的Pearson关联见M0_STATE_FAILURE_DIAGNOSTICS，n<5不计算；无pooled p值、因果推断或调参。",
        "selected state另记录每电池history RMS、128维pooled L2、相邻token差、各官方Block residual/branch范数。Mamba与Transformer branch定义不同，不能直接比较范数作机制归因。",
        "**独特退化条件化状态更新失败模式：NOT_ESTABLISHED。** 这些诊断可生成假设，但没有干预selective-update机制、物理state真值或独立确认，尚不足以支持DC-Mamba机制设计。", "",
        "## 强锚定R0与历史N3R归因", "",
        "R0的当前原N1模型图、query、共享初始化与前向exact replay已通过P0；没有完整复现旧T1 selected checkpoint/精确数值，因旧权重未保存且运行时记录不完整。",
        "HUST/2024正式复现probe为1.644874359%，旧T1为1.687502513%，偏差−0.042628154pp；旧数值保留，所有主对比使用本轮同runner重训R0。",
        "float32 loss reduction规则与共享训练RNG记录是明确可查差别；环境变化是可能因素，无法确定各因素贡献。",
        "旧N3R absolute坐标的失败没有在本轮强锚点比较中重现为候选平均劣势；但未在当前环境配对重跑absolute与anchor两坐标，**坐标因果贡献与优化随机性贡献仍为UNKNOWN**。",
        "禁止混用旧N3 H0=1.827311%、N4R restart或N13 correction作为本轮主基线。", "",
        "## 优势", "", "输入、encoder/head初始化、fold统计、训练顺序、优化与选模配对；官方Mamba2严格依赖；训前无标签容量搜索；真实32fit与每文件hash、权重身份、三种子及负结果齐备。", "",
        "## 劣势（风险）", "", "开发validation反复使用并负责选模；四配置共享电池；三seed只是优化稳定性检查。R2位置对照未单独多seed，R3容量/状态混杂，旧R0不能精确checkpoint复现，资源为单设备顺序测量。没有显著性或新域泛化证明。", "",
        "## 泄漏边界", "", "canonical corpus/splits只读且SHA与P0一致，统计仅source-train。NPZ完整列临时解压后立即只复制source索引，test不进入统计/Dataset/评价/绘图，不加载EOL，不写fold cache。",
        "全部图仅source-validation；target-test与Na/Zn未运行。合成sentinel和padding测试不读取实际outer标签。main、旧codex配置与结果未修改。", "",
        "## DONE 与交付证据", "",
        "P0日志与XML：audit/M0_TEST_RESULTS；P0锁：M0_PROTOCOL_AUDIT；数据：M0_DATA_LINEAGE；公平：M0_PAIRING_AUDIT；完整32fit/权重：M0_FINAL_ARTIFACT_AUDIT。",
        "P1_GATE/P2_GATE/final_decision/M0_COMPLETION是程序生成的门槛与完成证据；续跑/冒烟/覆盖/同输入速度/hidden诊断均有独立审计。",
        "全部正式fit执行源码commit为ca8de0290770587d5aa0880126558da5d74a8c61；后续仅诊断和交付。复现依赖与权重边界见docs/M0_REPRODUCTION_README.md。", "",
        "## 不能主张的结论", "", "不主张Mamba普遍更优、容量因果解释成立、学习了SEI/LLI/LAM/knee、DC-Mamba已有创新性或新的outer LODO已完成。", "",
        "## 下一阶段 Go/No-Go", "", f"性能筛选结论为`{decision['status']}`；按原门槛解释，不用速度或显存代替准确率。",
        "若PROMOTABLE，可保留R2作为下一阶段比较候选；机制结论仍NOT_ESTABLISHED，先预注册可证伪的状态更新假设与控制，不直接堆复杂架构。本轮不启动M1。",
        "置信度：对本机已完成训练、hash核验和开发集描述结果为高；跨域泛化为低；坐标因果分解与退化状态机制为UNKNOWN。评级依据是实际证据覆盖范围，不给没有统计依据的概率。", "",
        "## 拓展思考 / 你可能想知道", "", "换history backbone可获得开发收益，但这与科研创新是两个证据问题。下一步需要明确Mamba特有、可被反例推翻的假设，而不是将本轮筛选收益直接包装为退化机制。",
        "官方参考：[Mamba2 implementation](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)；实际安装源码SHA见P0与manifest。", ""]
    (ROOT / "report/M0_ANCHORED_MAMBA2_MAIN_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Final report generated: {decision['status']}")


if __name__ == "__main__": main()
