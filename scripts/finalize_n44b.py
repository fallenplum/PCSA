"""Recompute completed metrics; decide each pre-registered stage without selecting domains."""
import argparse,csv,time
import n44b_common as c

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def mean(values):return float(c.np.mean(values))

def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(str(x) for x in r)+' |' for r in rows])

def validate(rows,lock):
    checks=[]
    for row in rows:
        path=c.ROOT/row['manifest'];m=c.json.loads(path.read_text());run=path.parent
        assert m['status']=='COMPLETE' and m['inner_assessment_count']==2
        for source,digest in m['source_code_sha256'].items():assert c.sha(c.ROOT/source)==digest,('MANIFEST_SOURCE_CHANGED',source)
        expected_lock=c.ROOT/'configs/N44_BMF_NATIVE_ABS_LOCK.json' if row['cell']=='N0' else c.LOCK
        assert m['lock_sha256']==c.sha(expected_lock)
        for f,h in m['artifact_sha256'].items():assert c.sha(run/f)==h,(path,f)
        contract=lock['source_contracts'][row['task']]
        assert m['split_audit']==contract['split_audit'] and m['stats_sha256']==contract['stats_sha256']
        assert m['corpus_sha256']==contract['corpus_sha256']
        batteries=read_csv(run/'metrics_by_battery.csv');other=read_csv(run/'budget40_metrics_by_battery.csv')
        for br,col in [(batteries,'inner_mape_percent'),(other,'inner_40epoch_mape_percent')]:
            assert len(br)==int(row['inner_battery_count'])==len({b['battery_id'] for b in br})
            assert {b['dataset'] for b in br}=={row['inner_domain']}
            assert abs(mean([float(b['mape_percent']) for b in br])-float(row[col]))<1e-9
        hist=read_csv(run/'training_history.csv')
        selected=min(hist,key=lambda x:float(x['source_val_mape_percent']))
        assert int(selected['epoch'])==int(row['best_epoch'])
        assert abs(float(selected['source_val_mape_percent'])-float(row['source_val_mape_percent']))<1e-10
        selected40=min(hist[:40],key=lambda x:float(x['source_val_mape_percent']))
        assert int(selected40['epoch'])==int(row['best_epoch_within40'])
        assert 40<=len(hist)==int(row['epochs_ran'])<=300
        assert m['selected_state_hash']==row['selected_state_hash']
        if row['cell'] not in ('S0','S1'):
            parent=c.OUT/'diagnostic/M0'/row['task']/f"seed{row['seed']}/manifest.json"
            if parent.exists():
                baseline=c.json.loads(parent.read_text());assert m['native_initial_hash']==baseline['native_initial_hash']
                orders=read_csv(run/'training_order_hashes.csv');ref=read_csv(parent.parent/'training_order_hashes.csv')
                for a,b in zip(orders,ref):assert a['source_order_sha256']==b['source_order_sha256']
        checks.append({'task':row['task'],'cell':row['cell'],'seed':row['seed'],'hashes_and_metrics_valid':True,
            'source_only_contract_valid':True,'selected_by_source_validation_only':True,
            'inner_states_evaluated':2,'final_mape_percent':float(row['inner_mape_percent'])})
    return checks

def historical(task,algorithm,seed):
    p=c.ROOT/'results/n43/fits'/task/'K100/P1'/f'{algorithm}_seed{2024 if algorithm=="Ridge" else seed}.json'
    if not p.exists():return None
    info=c.json.loads(p.read_text());assert info['status']=='COMPLETE'
    return float(info['row']['mape_percent'])

def summarize(rows):
    result=[]
    for cell in dict.fromkeys(r['cell'] for r in rows):
        rr=[r for r in rows if r['cell']==cell];sm=[mean([float(x['inner_mape_percent']) for x in rr if x['seed']==s]) for s in sorted({x['seed'] for x in rr})]
        result.append({'cell':cell,'label':c.LABELS.get(cell,'Native absolute full BatteryMFormer'),'mean_mape_percent':mean(sm),
            'seed_macro_std':float(c.np.std(sm,ddof=1)) if len(sm)>1 else None,
            'budget40_mean_mape_percent':mean([float(r['inner_40epoch_mape_percent']) for r in rr]),
            'total_params':int(rr[0]['total_params']),'active_params':int(rr[0]['active_params']),
            'mean_selected_epoch':mean([int(r['best_epoch']) for r in rr]),
            'selected_after40':sum(int(r['best_epoch'])>40 for r in rr),'runs':len(rr),
            'hit300':sum(int(r['epochs_ran'])==300 for r in rr),
            'mean_run_seconds':mean([float(r['training_seconds']) for r in rr])})
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['diagnostic','candidate','innovation','confirmation'],default='diagnostic');args=p.parse_args();stage=args.stage
    lock=c.json.loads(c.LOCK.read_text())
    for f,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/f)==h,('SOURCE_CHANGED',f)
    assert c.sha(c.ROOT/'report/n44_bmf_core/PROTOCOL.md')==lock['protocol_sha256']
    phase=read_csv(c.OUT/f'{stage.upper()}_MATRIX.csv')
    expected={'diagnostic':40,'candidate':4,'innovation':12,'confirmation':108}[stage];assert len(phase)==expected
    rows=read_csv(c.OUT/'DIAGNOSTIC_MATRIX.csv')+phase if stage in ('candidate','innovation') else phase
    if stage!='confirmation':
        native_status=c.OUT/'NATIVE_ABS_STATUS.json'
        while not native_status.exists() or c.json.loads(native_status.read_text()).get('status')!='COMPLETE':time.sleep(10)
        native_rows=read_csv(c.OUT/'NATIVE_ABS_MATRIX.csv');assert len(native_rows)==4
        rows+=native_rows
    assert len({(r['task'],r['cell'],r['seed']) for r in rows})==len(rows)
    checks=validate(rows,lock);summaries=summarize(rows)
    c.cwrite(c.OUT/f'{stage.upper()}_VERIFICATION.csv',checks);c.cwrite(c.OUT/f'{stage.upper()}_SUMMARY.csv',summaries)
    ix={(r['task'],r['cell'],int(r['seed'])):r for r in rows};comparisons=[]
    if stage=='diagnostic':
        interactions=[]
        for task in lock['tasks'][:4]:
            name=c.taskname(task);v={cell:float(ix[(name,cell,2024)]['inner_mape_percent']) for cell in lock['cells'] if (name,cell,2024) in ix}
            interactions.append({'task':name,'inner_domain':task['inner_holdout'],
                'SOC_gain_given_temporal_raw_pp':v['M1']-v['M0'],
                'temporal_raw_gain_given_SOC_pp':v['M2']-v['M0'],
                'all_RAW_gain_given_SOH_pp':v['M3']-v['M0'],
                'RAW_view_interaction_pp':v['M1']+v['M2']-v['M3']-v['M0'],
                'MDPM_gain_pp':v['M4']-v['M0'],'alignment_gain_pp':v['M6']-v['M0'],
                'auxiliary_objectives_gain_pp':v['M7']-v['M0'],
                'SOC_x_MDPM_interaction_pp':(v['M1']-v['M0'])-(v['M5']-v['M4']),
                'historical_SOH_Ridge_mape_percent':historical(name,'Ridge',2024),
                'historical_SOH_MLP_mape_percent':historical(name,'MLP',2024)})
        c.cwrite(c.OUT/'MODULE_INTERACTIONS.csv',interactions)
        # This authorizes a hypothesis test, not a claim that PatchNorm is a performance bottleneck.
        c.jwrite(c.OUT/'DIAGNOSTIC_DECISION.json',{'innovation_authorized':True,
            'reason':'full native module and long-budget controls completed; test the single predeclared PatchNorm statistics hypothesis',
            'performance_bottleneck_already_proven':False,'no_module_hyperparameters_selected_from_inner_results':True,
            'lock_sha256':c.sha(c.LOCK)})
        promote=False
    else:
        tasks=lock['tasks'][:4] if stage in ('candidate','innovation') else lock['tasks'];seeds=[2024] if stage in ('candidate','innovation') else lock['seeds']
        controls=['N0','M0','S0','S1','Ridge_P1','historical_MLP_P1'] if stage=='candidate' else ['N0','M0','C1','C2','S0','S1','Ridge_P1','historical_MLP_P1']
        for control in controls:
            gains=[];domain_gains=[];seed_gains={s:[] for s in seeds};support=0
            for task in tasks:
                name=c.taskname(task);gg=[]
                for s in seeds:
                    if control=='Ridge_P1':value=historical(name,'Ridge',s)
                    elif control=='historical_MLP_P1':value=historical(name,'MLP',s)
                    else:value=float(ix[(name,control,s)]['inner_mape_percent'])
                    if value is None:continue
                    gain=value-float(ix[(name,'C0',s)]['inner_mape_percent']);gains.append(gain);gg.append(gain);seed_gains[s].append(gain)
                if gg:domain_gains.append(mean(gg));support+=1
            assert gains
            positive=sum(g>0 for g in domain_gains);harm=max(0.,-min(domain_gains));pos_seeds=sum(mean(v)>0 for v in seed_gains.values() if v)
            required=3 if support==4 else 4
            passed=mean(gains)>=.03 and positive>=required and harm<=.20
            if stage=='confirmation':passed=passed and pos_seeds>=2
            comparisons.append({'control':control,'mean_gain_pp':mean(gains),'positive_domains':positive,'domains':support,
                'positive_seed_macros':pos_seeds,'seeds':len(seeds),'worst_domain_harm_pp':harm,'passed':bool(passed)})
        promote=all(r['passed'] for r in comparisons)
        c.cwrite(c.OUT/f'{stage.upper()}_PAIRED_COMPARISONS.csv',comparisons)
        c.jwrite(c.OUT/f'{stage.upper()}_DECISION.json',{'promote':promote,'necessary_conditions_passed':promote,'comparisons':comparisons,
            'decision':'PROMOTE' if promote else 'STOP_STATS_INTERFACE','all_domains_retained':True,
            'historical_MLP_additional_strong_reference':True,'lock_sha256':c.sha(c.LOCK),
            'historical_references_on_only_their_preexisting_tasks':True})
    tasks=lock['tasks'][:4] if stage!='confirmation' else lock['tasks']
    seeds=[2024] if stage!='confirmation' else lock['seeds']
    cells=list(dict.fromkeys(r['cell'] for r in rows));domain_table=[]
    for cell in cells:
        vals=[]
        for task in tasks:
            name=c.taskname(task);values=[float(ix[(name,cell,s)]['inner_mape_percent']) for s in seeds if (name,cell,s) in ix]
            vals.append(f'{mean(values):.6f}' if values else '—')
        domain_table.append([cell]+vals)
    summary_table=table(['Cell','MAPE %','40-budget MAPE %','total / active params','均选中epoch','平均秒'],[
        [r['cell'],f"{r['mean_mape_percent']:.6f}",f"{r['budget40_mean_mape_percent']:.6f}",
         f"{r['total_params']:,} / {r['active_params']:,}",f"{r['mean_selected_epoch']:.1f}",f"{r['mean_run_seconds']:.1f}"] for r in summaries])
    historical_table=[]
    for algorithm in ('Ridge','MLP'):
        vals=[historical(c.taskname(t),algorithm,2024) for t in tasks]
        available=[v for v in vals if v is not None]
        historical_table.append([f'N43 {algorithm} P1 seed2024']+[f'{v:.6f}' if v is not None else '未有记录' for v in vals]+[f'{mean(available):.6f}' if available else '—'])
    native_summary=next(r for r in summaries if r['cell']=='N0')
    full_summary=next((r for r in summaries if r['cell']=='M0'),None)
    converged_runs=sum(int(r['best_epoch'])>40 for r in rows)
    capped_runs=sum(int(r['epochs_ran'])==300 for r in rows)
    budget_comment=(f'原生完整N0的四域均值从固定40-budget的 {native_summary["budget40_mean_mape_percent"]:.6f}% '
        f'变为长预算的 {native_summary["mean_mape_percent"]:.6f}%。'
        f'当前 {len(rows)} 项中 {converged_runs} 项最佳epoch晚于40，{capped_runs} 项跑到300上限。'
        '后者不能视作已充分收敛；40和长预算各自按source-validation选取，不能在inner上二选一。')
    fit_cost_hours=sum(float(r['training_seconds']) for r in rows)/3600
    outcome='本阶段为完整母体的行为定位，不是新增方法已通过的证据。'
    if stage!='diagnostic':
        parent=next(r for r in comparisons if r['control']=='M0')
        native_parent=next(r for r in comparisons if r['control']=='N0')
        failed=[r['control'] for r in comparisons if not r['passed']]
        outcome=(f'C0对完整anchored母体M0平均改善 {parent["mean_gain_pp"]:+.6f}pp，'
            f'{parent["positive_domains"]}/{parent["domains"]} 域正向；'
            f'对原生ABS母体N0平均改善 {native_parent["mean_gain_pp"]:+.6f}pp。'
            +('未通过的必要对照为 '+', '.join(failed)+'。' if failed else '本阶段全部必要对照通过。')
            +('因必要条件失败而停止，C1/C2未运行，不能进一步将差异归因于统计恢复而非4320参数；也没有三种子稳定性或外层收益结论。' if stage=='candidate' and failed else '机制归因仍须结合等容量及错配消融，单种子结果不等同稳定性。'))
    effect_rows=[]
    if (c.OUT/'MODULE_INTERACTIONS.csv').exists():
        effects=read_csv(c.OUT/'MODULE_INTERACTIONS.csv')
        for key,label in [('SOC_gain_given_temporal_raw_pp','SOC View given Temporal RAW'),
            ('temporal_raw_gain_given_SOC_pp','Temporal RAW given SOC View'),
            ('all_RAW_gain_given_SOH_pp','Both RAW views given SOH'),('MDPM_gain_pp','MDPM with native objectives'),
            ('alignment_gain_pp','Memory Alignment objective'),('auxiliary_objectives_gain_pp','All auxiliary objectives')]:
            values=[float(x[key]) for x in effects]
            effect_rows.append([label,f'{mean(values):+.6f}',f'{sum(v>0 for v in values)}/{len(values)}',f'{min(values):+.6f}',f'{max(values):+.6f}'])
    report=f'''# N44：BatteryMFormer 核心模块审计与统计恢复接口实验

## 当前完成阶段：{stage}

已核验 {len(rows)} 项完整 fit。研究从 N43 提交开始，采用完整公开模型的原生5000输出、原轨迹重建与Memory Alignment，固定当前RAW+SOH信息条件和K=100。外层测试结果没有参与选型。

文献与逐小网络审计见 [MECHANISM_AUDIT.md](MECHANISM_AUDIT.md)，训练前协议见 [PROTOCOL.md](PROTOCOL.md)。源码版本、不可获取的出版商页面及预印本版本边界见 PRIMARY_SOURCES.json；不能把预印本阅读说成出版商PDF获取成功。

## 本轮具体结构与对照

完整母体保留30个局部曲线tokens、100个Temporal tokens、8个未来query、4层ACDecoder、Top2/64槽Memory及原生5000点输出。M0加SOH100 Anchor；N0直接使用官方原生ABS forward。S0为SADT，S1为18,944参数的SOH-only MLP。

M1=去SOC View；M2=去Temporal RAW但保留SOH；M3=同时去两个RAW视角；M4=去MDPM及alignment、保留recovery；M5=同时去SOC及MDPM；M6=只去alignment；M7=完整预测结构但无辅助目标。它们不是用来替代完整模型的弱对照，而是定位视角与目标依赖。

唯一改进C0作用于卷积后`Z[B,30,100,128]`：`U=LayerNorm(Z)`，`s=[mean_d(Z),log(std_d(Z))]`，`U'=U+MLP_2→32→128(s)`。末层全零，随后仍用原100→128→128→1 Temporal MLP汇聚，不换ACDecoder、Memory或预测头。新增4320参数；初始化保持原母体输出，训练后没有性能保证。C1=同参数的已规范化token二维投影旁路，C2=同参数的循环错配统计旁路；它们按必要条件决定是否训练，未执行不计作机制支持。

## 逐域结果

{table(['Cell']+[t['inner_holdout'] for t in tasks],domain_table)}

## 预算、复杂度与强对照

{summary_table}

{budget_comment}

本表已完成fit的累计训练墙钟计数为 {fit_cost_hours:.3f} 小时（各run时间相加；包含排队并行竞争，非项目实际历时）。

历史强对照另列，不与当前dense-loss重训混为同优化比较：

{table(['历史记录']+[t['inner_holdout'] for t in tasks]+['已有任务均值 %'],historical_table)}

历史MLP是逐特征source-train标准化及原N43优化设置；本轮S1使用既有神经输入全局标准化。若S1较弱，必须同时面对历史强MLP，不得只选较弱的SOH-only对照。

数值为原 real-SOH MAPE；active指具有梯度张量的参数计数，不意味着每个scalar、每个memory slot都获得非零更新。Native模型约24.4M包含仅训练使用的TrajectoryEncoder/Recovery，不能将这些全算成推断骨干。C0/C1/C2参数相同；module removal会改变有效容量，不能单靠这类移除实验证明机制独立。

所有新神经网络同预测MSE和最大300/30预算。40-budget只从同一次训练的前40epoch选择，最终预算也只按source-validation选择；不据inner择优。旧N43查询MSE下SADT/Ridge/MLP记录独立保留，历史参考不伪装为当前相同目标的重训结果。部分任务在两条独立队列训练，耗时不能当严格单模型吞吐基准。

## 模块交互与机制判定

{outcome}

M0/M1/M2/M3是SOH已知时Temporal-RAW×SOC-RAW的2×2；RAW-view interaction = R(M1)+R(M2)−R(M3)−R(M0)，正值表示本风险定义下的互补。M0/M1/M4/M5检验SOC与MDPM的组合，M6分离alignment监督，M7检查关闭所有辅助目标的后果。见 MODULE_INTERACTIONS.csv。交互值受学习和有效容量共同影响，不是电化学因果效应。

{table(['模块/条件','平均保留收益 pp','保留获益域','最小收益 pp','最大收益 pp'],effect_rows)}

正值表示保留模块更好；表中的方向是当前四内部域、seed2024的实测结果，既不等同跨种子稳定性，也不证明RAW不存在额外信息。小MLP和完整BMF的输入利用、容量与优化不同；即使SOH-only强，也只能说当前RAW网络没有稳定兑现信息价值。

全模型clip1会让辅助网络梯度范数参与共同裁剪系数；因此去辅助目标还改变优化动力学。已有训练loss曲线不能替代分模块梯度范数证据，不把这组消融包装成纯语义因果证明。

{'第一阶段只定位完整网络的实际行为并授权单一预注册接口检验；尚未证明PatchNorm是预测瓶颈。' if stage=='diagnostic' else table(['C0 对照','平均改善 pp','正向域','最坏域损失 pp','通过'],[[r['control'],f"{r['mean_gain_pp']:+.6f}",f"{r['positive_domains']}/{r['domains']}",f"{r['worst_domain_harm_pp']:.6f}",str(r['passed'])] for r in comparisons])}

{'下一步只运行C0统计恢复，必要条件通过后才运行C1同容量generic、C2错配统计，所有其他网络不再改动。' if stage=='diagnostic' else '**晋级判定：'+('必要条件通过，继续容量/错配控制。**' if stage=='candidate' and promote else '通过本阶段门槛。**' if promote else '未通过，停止统计恢复接口。**')}

{'C1/C2尚未训练：此阶段先检验C0对完整母体和强基线的必要条件；必要条件失败就停止，不声称已经完成新增机制的容量/错配消融。执行顺序在任何候选训练前登记于PHASE_B_EXECUTION.md。' if stage=='candidate' else ''}

## 必须回答的科研问题

1. **哪个小网络限制了模型？** PatchNorm→Temporal-MLP的信息接口是本轮唯一可证伪候选。当前结果不足以把它确认为性能瓶颈；不能从其信息非单射性直接推出它限制了完整网络。
2. **文献模块为何适用？** NST的原序列/statistics Projector针对规范化后信息恢复；本轮借其信息旁路原则，改变的是局部patch/cycle表征接口，并没有复现tau/delta公式或宣称其理论直接适用于LayerNorm。
3. **是否胜过完整成熟架构？** 本轮C0未稳定胜过完整M0和N0，具体均值、正向域及负迁移已列于配对表。相对去模块变体的结果不能替代这项结论。当前完整结构在零元信息的PCSA条件下运行，不能外推到原论文真实Qwen条件输入。

原生完整ABS坐标额外对照N0已加入；它直接调用官方forward，保留原生辅助目标。C0还必须胜过N0，避免将Anchor与绝对轨迹辅助学习的耦合误归因给encoder。注册与边界见 NATIVE_ABS_CONTROL.md。
4. **机制、容量、预算或协同？** C1/C2设计上控制新增4320参数和统计对应关系，未执行时不作为实测机制证据。所有实际新增神经网络共享预测目标和预算；M0/M6/M7以及2×2保留协同证据。历史参考的训练差异与规范化差异明确保留，不能归因于单一物理机制。
5. **是否形成论文闭环？** 结构中的零初始化包含原模型是严格性质；μ/σ信息可能有用是架构假设；独立跨域收益未通过门槛。归一化统计恢复本身已有工作，当前结果不足以支撑CCF B/A级算法创新，不声称录用潜力。

## 负结果的解释层级

| 判断 | 证据级别 | 可以得出的结论 |
|---|---|---|
| PatchNorm不显式输出局部μ/σ | 数学/源码性质 | 接口可以隐藏这些统计，但不证明整个encoder丢失预测信息 |
| C0是否改善完整模型与强对照 | 本表实测、配对门槛 | 只按全部预设域和原阈值判断；不能事后挑40-budget或有利域 |
| Temporal View已补偿这些统计 | 可能解释，未单独证实 | 双视角可能冗余，不把它写成已定位的失败原因 |
| 嵌入维统计不等于电化学状态统计 | 表征语义边界 | 借鉴NST原则不等于其时间轴理论可直接移植 |
| 零条件向量及非实测SOC坐标 | 当前适配器事实 | 限制原论文机制的可检验范围，不证明真实条件/SOC输入机制无效 |
| 辅助训练与全局裁剪影响优化 | 源码依赖、实际消融 | loss幅值不是梯度主导证据，不能把全部差异归因于某一个小网络 |

本轮的可证伪闭环是：NST的规范化信息损失问题 → 局部patch×cycle统计旁路假设 → 保留完整母体的零起点接口 → 完整母体/强基线配对结果 → 按失败门槛停止或晋级。它能形成一条诚实的检验链；若性能门槛失败，则没有形成“有效新方法”的正向闭环。

## 证据限制与交付

保留所有负结果、每run完整收敛曲线、逐电池real-SOH误差、初始化/selected state hash、训练顺序与源分割/scaler hash。主评估与40-budget诊断都预先固定；没有用outer标签选择架构。最后一批source-validation上的selected gate/entropy存于各run诊断，不能将其称为全部电池或物理机制证据。

另保留第一次M0工程失败回执`engineering_attempt1.json`及`N44_BMF_CORE_ATTEMPT0_LOCK.json`：第一epoch后指标聚合缺少bias_encoded字段，尚未进行inner评估。改为调用项目原有完整metrics包装，记录工程修订后从原初始化重跑；它不计作一个完整fit，也没有作为模型收益结果使用。

优势：以完整网络为母体，aux机制和预算明确，最小接口修改预注册等容量对照并按必要条件决定是否执行。风险：常量条件向量、跨域分布差异、规范化轴与NST不同、有限内部任务以及达到300上限的run仍限制解释。训练权重仅在RAM，不保存临时checkpoint，精确复核需重跑。

置信度：源码接口、hash和所列实际指标的核对为高；模块作用在四个内部域单种子下的方向判断为中；跨种子、完整外层及论文创新价值在未晋级时为低/证据不足。没有数据支持时不报告成功概率或显著性百分比。

## 收敛与模块效果图

Python生成SVG/PDF/PNG并保留source_data.csv。以下为四个预注册内部域、单种子2024，无显著性或置信区间结论。

![实际source-validation曲线](figures/N44_BMF_convergence.png)

圆点标记各run按source-validation选出的epoch，虚线为40。M0=完整锚定母体；M7=相同预测结构无辅助目标；N0=原生ABS完整母体；S0=SADT。展示完整曲线，没有平滑或删掉早期不利epoch。

![全部移除消融](figures/N44_BMF_ablation_effects.png)

正值表示移除模块后误差上升。M1–M7含义见协议和上表；所有域完整保留，小数四舍五入不表示零效应，精确数值见CSV。

{'![统计恢复候选与完整母体及强对照](figures/N44_BMF_candidate.png)' if stage!='diagnostic' else ''}

## 下一阶段判断

{'按已锁门槛继续必要对照，不另开网络搜索。' if promote else '本阶段不冻结为论文新模型，不启动外层LODO或六Baseline重跑；保留完整母体和强SOH-only对照。统计恢复必要条件若失败，则停止该接口，不能用挑域、放宽阈值或改名包装创新。'}

本轮提供逐网络问题、来源、结构性质和可证伪消融，但不把局部LayerNorm非单射自动等同整个encoder的信息瓶颈。当前没有证据支持再堆叠OT、MoE、复杂物理模块或重复N33–N43失败设计。

运行入口：diagnostic与native队列完成后执行`python scripts/continue_n44b.py`，它落实C0必要条件、C1/C2和confirmation的顺序门槛。低层`run_n44b.py --stage innovation`不是允许绕过CANDIDATE停止判定的入口。版本与SHA检查会阻止静默修改模型或数据。
'''
    rp=c.ROOT/'report/n44_bmf_core/N44_BMF_RESEARCH_REPORT.md';rp.write_text(report,encoding='utf-8')
    snapshot=rp.with_name(f'N44_BMF_RESEARCH_REPORT_{stage}.md');snapshot.write_bytes(rp.read_bytes())
    c.jwrite(c.OUT/f'{stage.upper()}_DONE.json',{'status':'COMPLETE','entries':len(rows),'stage':stage,
        'promote':promote,'lock_sha256':c.sha(c.LOCK),'report_sha256':c.sha(snapshot),
        'report_path':snapshot.relative_to(c.ROOT).as_posix(),'time':time.time(),
        'all_artifacts_and_metrics_verified':True,'outer_used_for_selection':False,'checkpoints_saved':False})
    if stage!='diagnostic':
        c.jwrite(c.OUT/'STATUS.json',{'status':'NEXT_STAGE_AUTHORIZED' if promote else 'COMPLETE',
            'stage':stage,'verified_fits':len(rows),'promote':promote,
            'completion_scope':'pre-registered stage and stopping decision; not a claim of three-seed or outer completion',
            'unrun_after_failed_necessary_gate':['C1','C2','six-domain three-seed','outer LODO'] if stage=='candidate' and not promote else []})
    print(c.json.dumps({'stage':stage,'complete':len(rows),'promote':promote,'summaries':summaries,'comparisons':comparisons}))

if __name__=='__main__':main()
