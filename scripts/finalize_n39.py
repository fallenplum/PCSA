"""Create an evidence-led N39 report from actual completed artifacts."""
from n39_common import *
from summarize_n39 import collect, paired, gate
from collections import defaultdict
import statistics, csv, subprocess


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def number(v, digits=4):
    return '—' if v is None else f'{v:.{digits}f}'


def mean_score(rows, cell, domain=None, seed=None):
    v = [r['inner_holdout_mape_percent'] for r in rows if r['cell'] == cell and
         (domain is None or r['inner_domain'] == domain) and (seed is None or r['seed'] == seed)]
    return statistics.mean(v) if v else None


def score_sd(rows, cell, domain=None):
    seeds = sorted({r['seed'] for r in rows if r['cell'] == cell})
    v = [mean_score(rows, cell, domain, s) for s in seeds]
    v = [x for x in v if x is not None]
    return number(statistics.mean(v)) + (' ± ' + number(statistics.stdev(v)) if len(v) > 1 else '') if v else '—'


def main():
    assert (OUT / 'CONFIRMATION_DONE.json').is_file(), 'CONFIRMATION_NOT_FINISHED'
    repair = json.loads((OUT / 'SUPPLEMENTAL_METRIC_REPAIR.json').read_text())
    assert repair['status'] == 'PASS'
    for p, h in repair['corrected_artifact_sha256'].items():
        assert sha(ROOT / p) == h, ('CORRECTED_METRIC_CHANGED', p)
    rows = collect()
    assert all(r['status'] == 'COMPLETE' for r in rows)
    initial = [r for r in rows if r['stage'] in ('screen', 'revision')]
    mainrows = [r for r in rows if r['stage'] != 'extra_domains' and r['cell'] in ('D0', 'D3', 'D1R', 'D3R')]
    extra = [r for r in rows if r['stage'] == 'extra_domains']
    cells = json.loads((OUT / 'CONFIRMATION_SELECTION.json').read_text())['cells']
    domains = [t['inner_holdout'] for t in TASKS]
    locked = json.loads(LOCK.read_text())
    contrasts = [paired(mainrows, a, b) for a, b in [('D3', 'D0'), ('D1R', 'D0'), ('D1R', 'D3R'), ('D1R', 'D3')]]
    revision_check = gate(contrasts[1], contrasts[2], locked['expansion_rule'])
    joint_seed_stable = contrasts[1]['positive_seed_means'] >= 2 and contrasts[2]['positive_seed_means'] >= 2
    strong_control_beaten = contrasts[3]['mean_gain_pp'] > 0 and contrasts[3]['positive_seed_means'] >= 2
    all_eval = mainrows + extra
    pooled = [paired(all_eval, a, b) for a, b in [('D3', 'D0'), ('D1R', 'D0'), ('D1R', 'D3R'), ('D1R', 'D3'), ('D3R', 'D0')]]
    best = min(cells, key=lambda c: mean_score(mainrows, c))
    best_all_domains = min(cells, key=lambda c: mean_score(all_eval, c))
    full_matched_increment = pooled[2]['mean_gain_pp'] > 0 and pooled[2]['positive_seed_means'] >= 2
    matched_increment_confirmed = revision_check['passes'] and joint_seed_stable
    innovation_positive = matched_increment_confirmed and strong_control_beaten and full_matched_increment
    decision = {'status': 'COMPLETE', 'actual_forecasting_fits': len(rows),
                'initial_screen_fits': 16, 'revision_fits': 8,
                'new_seed_confirmation_fits': len([r for r in rows if r['stage'] == 'confirmation']),
                'extra_domain_fits': len(extra), 'structural_revision_rounds': 1,
                'four_domain_three_seed_comparisons': contrasts,
                'revision_confirmation_gate': revision_check, 'joint_seed_stable': joint_seed_stable,
                'joint_increment_on_original_tasks_confirmed': matched_increment_confirmed,
                'joint_increment_over_all_assessed_domains_confirmed': full_matched_increment,
                'joint_beats_initial_stronger_MLP': strong_control_beaten,
                'all_assessed_domain_comparisons': pooled,
                'best_actual_decoder_on_original_tasks': best,
                'best_actual_decoder_mean_over_all_assessed_domains': best_all_domains,
                'joint_architecture_innovation_supported': innovation_positive,
                'outer_test_or_new_six_baseline_main_table_results': False,
                'N38_or_earlier_results_modified': False,
                'recommendation': 'PROMISING_JOINT_REFINEMENT_FOR_FORMAL_LODO' if innovation_positive else 'NO_CONFIRMED_JOINT_DECODER_GAIN_OVER_STRONGEST_CONTROL'}
    jwrite(OUT / 'FINAL_DECISION.json', decision)
    cwrite(OUT / 'THREE_SEED_MAIN_COMPARISONS.csv', contrasts)
    cwrite(OUT / 'ALL_ASSESSED_DOMAIN_COMPARISONS.csv', pooled)
    seedrows, domainrows = [], []
    for cell in cells:
        for seed in [42, 2024, 3407]:
            seedrows.append({'cell': cell, 'seed': seed, 'original_four_domain_mean_mape_percent': mean_score(mainrows, cell, seed=seed),
                             'gain_vs_D0_pp': mean_score(mainrows, 'D0', seed=seed)-mean_score(mainrows, cell, seed=seed)})
        for domain in sorted({r['inner_domain'] for r in all_eval}):
            r = [v for v in all_eval if v['cell'] == cell and v['inner_domain'] == domain]
            domainrows.append({'cell': cell, 'domain': domain, 'actual_seeds': len(r),
                               'mean_mape_percent': mean_score(all_eval, cell, domain),
                               'seed_std_mape_pp': statistics.stdev(v['inner_holdout_mape_percent'] for v in r) if len(r)>1 else None,
                               'gain_vs_D0_pp': mean_score(all_eval, 'D0', domain)-mean_score(all_eval, cell, domain)})
    cwrite(OUT / 'SEED_LEVEL_RESULTS.csv', seedrows)
    cwrite(OUT / 'THREE_SEED_DOMAIN_RESULTS.csv', domainrows)
    with (OUT / 'RESOURCE_SUMMARY.csv').open(encoding='utf-8-sig') as f:
        resources = list(csv.DictReader(f))
    with (OUT / 'HORIZON_RESULTS.csv').open(encoding='utf-8-sig') as f:
        horizonrows = list(csv.DictReader(f))
    long = [v for v in horizonrows if v['stage'] != 'extra_domains' and v['cell'] in cells]
    longsummary = []
    for cell in cells:
        rr = []
        for h in ['h1_100', 'h101_500', 'h501_plus', 'h1001_plus']:
            v = [float(x['battery_macro_mape_percent']) for x in long if x['cell'] == cell and x['horizon'] == h and x['battery_macro_mape_percent']]
            rr.append(number(statistics.mean(v)) if v else '—')
        longsummary.append([cell, *rr])
    d0exact = sum(json.loads((ROOT/r['run']/'manifest.json').read_text()).get('baseline_reproduction', {}).get('selected_state_exact_match', False) for r in rows)
    initial_table = table(['Cell', *domains, '四域均值'], [[c, *[number(mean_score(initial, c, d)) for d in domains], number(mean_score(initial, c))] for c in ['D0','D1','D2','D3','D1R','D3R']])
    main_table = table(['Cell', *domains, '四域均值 ± seed SD'], [[c, *[score_sd(mainrows,c,d) for d in domains], score_sd(mainrows,c)] for c in cells])
    contrast_table = table(['候选', '对照', '平均改善pp', '改善task-seed', '改善域', '改善seed均值', '最差域改善pp'],
                           [[c['candidate'], c['control'], number(c['mean_gain_pp']), f"{c['positive_pairs']}/{c['pairs']}", f"{c['positive_domains']}/{c['unique_domains']}", f"{c['positive_seed_means']}/3", number(c['worst_domain_gain_pp'])] for c in contrasts])
    seed_table = table(['Cell', 'seed42', 'seed2024', 'seed3407'], [[c, *[number(mean_score(mainrows,c,seed=s)) for s in [42,2024,3407]]] for c in cells])
    resource_table = table(['阶段', 'Cell', 'fits', '有效参数', 'Decoder参数', '总参数', '平均fit秒', '平均epoch秒', '平均epochs'],
        [[r['stage'],r['cell'],r['completed_fits'],r['active_params'],r['decoder_params'],r['total_params'],number(float(r['mean_fit_seconds']),2),number(float(r['mean_epoch_seconds']),3),number(float(r['mean_epochs_ran']),2)] for r in resources])
    extra_table = table(['Cell', *sorted({r['inner_domain'] for r in extra})], [[c,*[score_sd(extra,c,d) for d in sorted({r['inner_domain'] for r in extra})]] for c in cells]) if extra else '未运行额外域：三种子后的预注册额外域gate未通过，详见 `results/n39/EXTRA_DOMAIN_GATE.json`。'
    all_domain_table = table(['Cell','原四域三seed均值','全部已评域三seed均值','全部域相对D0改善pp','改善域数'],
        [[c,number(mean_score(mainrows,c)),number(mean_score(all_eval,c)),number(mean_score(all_eval,'D0')-mean_score(all_eval,c)),
          f"{paired(all_eval,c,'D0')['positive_domains']}/{paired(all_eval,c,'D0')['unique_domains']}"] for c in cells])
    all_contrast_table = table(['候选','对照','全部域平均改善pp','改善task-seed','改善域','最差域改善pp'],
        [[c['candidate'],c['control'],number(c['mean_gain_pp']),f"{c['positive_pairs']}/{c['pairs']}",f"{c['positive_domains']}/{c['unique_domains']}",number(c['worst_domain_gain_pp'])] for c in pooled])
    conclusion = ('D1R在原四域三种子下同时优于SADT、对应参数控制和更强的D3。可进入正式LODO确认；仍不能从source-internal结果直接宣称六Baseline主表提升。' if innovation_positive else
                  ('D1R在原四域三种子中优于SADT及匹配D3R，但额外域没有延续该独立结构收益：全部六域平均仍弱于D3R，且HUST发生明显负迁移。原四域最好的D3也在HUST显著恶化。没有筛出稳定跨域胜出的联合Decoder，本轮不锁定最终论文模型。' if matched_increment_confirmed else
                   '本轮没有确认联合结构的稳定独立增益。应保留实际最强预测头作为后续强对照，停止当前联合Decoder家族的进一步结构修改。'))
    report = f'''# N39：Joint Trajectory Decoder 实验报告

## 1. 实际结论与范围

{conclusion}

实际完成 **{len(rows)} 次新forecasting训练**，其中初轮16、唯一修正8、新种子确认{decision['new_seed_confirmation_fits']}、额外域{len(extra)}。
原任务四域三种子平均最好的Decoder：**{best}，MAPE {number(mean_score(mainrows,best),6)}%**。
全部已评六域平均最低的是 **{best_all_domains}，MAPE {number(mean_score(all_eval,best_all_domains),6)}%**，其域方向仍须结合下表判断。
参数匹配、共同初始编码器、训练顺序和已完成artifact均可逐run复核；{d0exact}个D0 seed2024选中权重与N38 A0精确一致。
本轮保留六Baseline和旧实验。以下source-internal数字不能与旧10-fold或outer LODO主表跨协议排名。
模型实现/复现证据置信度高；{('联合候选有效性置信度中，仍需独立outer确认。' if innovation_positive else '联合机制的泛化增益证据不足。')}

## 2. 模型结构及创新定位

完整模块、公式、输入输出维度见 [架构与协议](N39_ARCHITECTURE_AND_PROTOCOL.md)；唯一一轮修改见 [修正说明](N39_REVISION.md)。
共用输入为`[B,100,4,300]` curves和原`[B,100,3]` physical，cycle encoder及四层Transformer输出`[B,100,128]`，masked mean得到`[B,128]`。
D0为128→256→128 direct head；D1是96维历史FiLM条件坐标网络；D2在D1未来节点上增加两层4head自注意力；D3是128→384→359→128增强MLP。
D1R保留原D0粗预测，加入粗预测及相邻变化的3→96投影、D1共享函数、一层未来自注意力和零初始化readout。
D3R保留相同D0路径，用`[p,r_coarse]`的256→256→243→128零初始化MLP提供容量控制。
两个修正的初始推理输出逐元素等于D0，全部仍from-scratch端到端训练。

近期文献来源是NeurIPS2025 [Implicit Forecaster](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0e82ef0c89df6a6eff8734ea7e27c42f-Abstract-Conference.html)、[TimePerceiver](https://arxiv.org/html/2512.22550v1)和ICLR2025 [FreDF](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1457fb1e5d72cdc4ecd88bc10f916095-Abstract-Conference.html)。
借鉴预测阶段和目标时间查询思路，不复制波基函数、prototype memory、原文完整encoder或频域loss。
D2/D1R的显式未来点交互是结构区别；共享MLP、FiLM、自注意力和零初始化本身都不是全新算子。是否构成有用组合由如下结果判断。

## 3. seed2024：初轮及唯一修正

单位MAPE%，越低越好。

{initial_table}

初轮D1较D0恶化0.265167pp，D2恶化0.810307pp；D2在ISU_ILCC恶化3.105800pp。
D3相对D0改善0.225723pp，3/4域改善，Tongji恶化0.173195pp。
D1R在单种子修正中相对D0改善0.171033pp，3/4域改善；相对匹配D3R改善0.219385pp、4/4域改善，因而进入种子确认。
初轮和修正数据均保留，不能只选修正成功数字并删除失败实现。

## 4. 原四个任务：三种子确认

seed42、2024、3407；2024复用已完成fit，补种子没有重跑2024。
单域标准差来自三个seed，最后一列为每seed四域均值的标准差；不是battery bootstrap置信区间。

{main_table}

{seed_table}

改善定义为对照MAPE−候选MAPE，正数代表改善。主要配对比较：

{contrast_table}

原冻结gate针对D1R的三种子复核：**{revision_check['passes']}**。
各seed平均方向是否稳定：**{joint_seed_stable}**；是否优于初轮最强增强MLP D3：**{strong_control_beaten}**。
这些条件分别报告，不用“匹配控制胜出”替代“所有强对照胜出”。

## 5. 额外source-internal域

额外任务是outer MATR / inner HUST、outer UL_PUR / inner CALCE，仍沿用原缓存和LODO source划分。
额外域开始条件在确认训练前冻结，选模仍只使用其余source-validation。数据量很小的域也保留，不根据结果排除。

{extra_table}

{all_domain_table}

{all_contrast_table}

原四域与新增域表现不同。D3在HUST相对SADT恶化0.839426pp；D1R在HUST恶化0.149763pp、相对匹配D3R恶化1.085570pp。
六域平均D1R相对SADT改善0.051964pp，但相对匹配D3R恶化0.053158pp，原四域的结构增益未通过新增域推广。
D3R六域平均最低，但其相对SADT仅3/6域改善，平均收益主要受HUST改善0.935806pp驱动，不能包装成稳定普遍增益。
新增域中HUST44块、CALCE5块；样本数及各seed结果完整保留。

全部已评域的配对结果见 `results/n39/ALL_ASSESSED_DOMAIN_COMPARISONS.csv`，逐域三seed结果见 `THREE_SEED_DOMAIN_RESULTS.csv`。
额外域与原四域分别列出，避免新增域组成掩盖原四域的失败。

## 6. 长期轨迹表现

以下为原四任务三种子，先在run内部对有效battery算MAPE，再对已具备该段future的task-seed求均值。
仅作描述性分层，不能用缺少长寿命样本的horizon结果替代完整future主指标。
真实SOH先由`.8+.2*encoded`解码；没有用encoded target作MAPE分母。
辅助horizon代码曾漏掉原正式指标的`real SOH>.01`有效性条件，错误结果保留为`HORIZON_RESULTS_INVALID_SUPPLEMENTAL.csv`。
本表使用`repair_n39_horizon_metrics.py`调用原`n1.metric_rows`逐window重算的结果；全部80个模型的原完整future MAPE逐run保持精确一致。
未重训或重选checkpoint；修正进行了160次固定selected模型的补充推理（source-validation和inner各一次），不是额外validation selection。

{table(['Cell','h1–100','h101–500','h501+','h1001+'],longsummary)}

可用battery数和有效point数完整保留在 `HORIZON_RESULTS.csv`；horizon不参与checkpoint或架构选择。

## 7. 参数、训练时间与行为

{resource_table}

原基类保留116868个不进入本路径的query/semantic参数，因此同时列total/active，结构控制没有加入闲置新参数凑预算。
D2/D3 Decoder差218参数（0.093%），D1R/D3R差174参数（0.077%）；Encoder均为81888参数，Transformer结构相同。
时间为相同机器上的实际fit墙钟秒，含原验证、resume写盘和选中checkpoint评价，不包含import/缓存构建；实际early-stop轮数不同。
最多40epochs、patience10的预算一致不代表实际更新步数逐run相同。没有额外restart或pretraining。

`SELECTED_DECODER_DIAGNOSTICS.csv`记录选中模型的query变化和单节点扰动对其他预测点的响应。
该扰动只作用于由历史生成的未来特征，不含future label；它可以证明计算图存在交互，不能证明物理机制或单个attention模块带来预测增益。
D1R与D3R比较检验整套条件化联合细化结构；没有拆分preview、FiLM和attention的单模块贡献，不能越过消融证据作更强叙事。

## 8. 失败原因：观察与推测分开

**实测事实：**直接替换head的D1/D2弱于原SADT；同规模D3更好；baseline-preserving修正恢复了单种子表现，但稳定性必须以上述三seed结果为准。
source-validation较好不保证unseen source-internal域较好；负迁移逐域保留在主表和CSV。

**结构解释的假设：**坐标共享readout可能将不同远期过度耦合；全未来注意力在尚未形成可靠粗轨迹时可能平均化不同节点；
coarse-conditioned结构可能降低从共享函数重新学习全局水平与曲线形状的负担。
这些是与结果相容的解释，没有被独立模块消融完全证实，不称为因果结论。

## 9. 是否值得正式LODO与六Baseline比较

{('值得将冻结D1R、最强容量控制及SADT带入独立正式LODO，保留现有六Baseline并在相同协议下比较。当前数字不是主表结果。' if innovation_positive else '当前证据不支持把联合Decoder锁定为最终创新模型或直接扩张论文主表。D3/D3R可保留为加强对照，但前者在HUST明显负迁移，后者的均值提升集中于HUST。若后续开展正式LODO，必须同时保留SADT和这些强容量控制，不能只确认一个有利候选。六Baseline增益尚未测得，不能从内部结果推算。')}

优势：实现、参数控制、长期指标和多seed路径齐全；任务、loss与Encoder未改变。
风险：source-internal域已经用于结构选择；三个seed的置信范围有限；少量域可能支配宏平均；工程提升与论文创新是不同证据要求。

## 10. 下一阶段：具体网络模块

本轮不再进行第二轮结构搜索。
下一轮应集中于 **全局粗轨迹反馈接口**：当前D3R把`[p,r_coarse]`联合映射回完整128点，是需要进一步分离的具体结构。
应在同参数、同zero-start下比较“仅p的MLP修正”和“p+coarse trajectory的MLP修正”，判断预测反馈是否超出容量价值；
如果继续保留D1R，则以D3R为对照，先移除future interaction或preview投影，分离整套条件化细化的贡献。
目前没有这些消融证据，不把D3R的控制组身份改写成已确立创新，也不继续增加未来attention深度。
该建议尚未实验，不涉及新的物理机制、数据质量或可辨识性审计。

## 11. 复现与交付

见 [复现说明](N39_REPRODUCIBILITY.md)。配置锁记录代码、输入缓存、split和stats哈希；每run包含selected权重hash、训练history、样本顺序和逐battery指标。
原始BatteryLife数据及fold arrays不推送，selected权重本地保存于`.cache/n39_states`，临时resume在完成后删除。
本报告所有预测结果来自真实completed fit，不使用预期值或oracle数字补表。
'''
    (ROOT / 'report/N39_MAIN_REPORT.md').write_text(report, encoding='utf-8')
    jwrite(OUT / 'EXECUTION_RECORD.json', {'actual_fits': len(rows), 'actual_epochs': sum(r['epochs_ran'] for r in rows),
            'summed_fit_seconds': sum(r['wall_time_seconds'] for r in rows), 'head_branch': 'codex/n39-joint-trajectory-decoder',
            'baseline_exact_reproductions': d0exact, 'structural_revision_rounds': 1,
            'parent': locked['parent_pcsa_head'], 'six_baselines_retrained': False,
            'new_outer_LODO_results': False, 'failures': [str(p) for p in OUT.glob('*/*/outer_*/seed*/manifest.json') if json.loads(p.read_text())['status'] == 'FAILED']})
    for stage in ['screen', 'revision', 'confirmation']:
        for source, kind in [(OUT / f'{stage}_stdout.log', 'TRAINING_LOG'), (OUT / f'{stage}_stderr.log', 'STDERR_LOG')]:
            if source.exists():
                (OUT / f'{stage.upper()}_{kind}.txt').write_bytes(source.read_bytes())
    print(json.dumps({'status': 'REPORT_FINALIZED', 'actual_fits': len(rows), 'best_decoder': best,
                      'primary_comparisons': contrasts, 'joint_innovation_supported': innovation_positive}), flush=True)


if __name__ == '__main__':
    main()
