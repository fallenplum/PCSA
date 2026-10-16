"""Apply fixed Gate A and report negative results without searching another model."""
import csv,json
import numpy as np
import n44b_common as c

OUT=c.ROOT/'results/n45';REPORT=c.ROOT/'report/n45'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    lockpath=c.ROOT/'configs/N45_RETRIEVAL_LOCK.json';lock=json.loads(lockpath.read_text())
    for path,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/path)==h
    assert c.sha(REPORT/'PROTOCOL.md')==lock['protocol_sha256']
    results=[];coverage=[];costs=[];allsegments=[];allpaired=[];hist=[];corr=[];usage=[];support=[]
    for task in lock['tasks']:
        name=c.taskname(task);run=OUT/name;d=json.loads((run/'DONE.json').read_text());assert d['status']=='COMPLETE'
        assert d['lock_sha256']==c.sha(lockpath)
        for p,h in d['artifact_sha256'].items():assert c.sha(run/p)==h
        rec=json.loads((run/'SOURCE_BANK_RECEIPT.json').read_text());replay=json.loads((run/'M4_REPLAY_VERIFICATION.json').read_text())
        planned=next(r for r in lock['replay_reference'] if r['task']==task and r['cell']=='M4')
        assert replay['status']=='MATCH' and replay['selected_hash']==planned['selected_hash']
        ss=read(run/'SUMMARY.csv');full={r['cell']:r for r in ss if r['split']=='inner' and r['segment']=='full'}
        get=lambda cell:float(full[cell]['mape_percent'])
        fullsupport=[r for r in read(run/'SUPPORT_BY_BATTERY_SEGMENT.csv') if r['split']=='inner' and r['key']=='combined' and r['segment']=='full']
        macro=float(np.mean([float(r['coverage']) for r in fullsupport]));micro=sum(int(r['supported_points']) for r in fullsupport)/sum(int(r['target_points']) for r in fullsupport)
        rr={'task':name,'domain':task['inner_holdout'],'M4':get('M4'),'Ridge':get('Ridge'),
            **{cell:get(cell) for cell in ('A1_ret_only','A2_true_mix','A3_wrong_mix','A4_mean_mix','A5_pearson_mix')},
            'A2_gain_pp':get('M4')-get('A2_true_mix'),'A2_vs_A3_gain_pp':get('A3_wrong_mix')-get('A2_true_mix'),
            'A2_vs_A4_gain_pp':get('A4_mean_mix')-get('A2_true_mix'),'A2_bias_soh_pp':float(full['A2_true_mix']['bias_soh_pp']),
            'M4_bias_soh_pp':float(full['M4']['bias_soh_pp']),
            'A2_mae_soh':float(full['A2_true_mix']['mae_soh']),'M4_mae_soh':float(full['M4']['mae_soh']),
            'retrieval_coverage_battery_macro':macro,'retrieval_coverage_point_micro':micro,
            'coverage_threshold':rec['support_coverage_threshold'],'coverage_pass':macro>=rec['support_coverage_threshold']}
        results.append(rr);coverage.append({'task':name,'domain':task['inner_holdout'],'source_LOO_q10':rec['source_LOO_coverage_q10'],
            'threshold':rec['support_coverage_threshold'],'inner_battery_macro':macro,'inner_point_micro':micro,'pass':rr['coverage_pass']})
        for filename,target in [('SUMMARY.csv',allsegments),('PAIRED_GAIN.csv',allpaired),('SIMILARITY_ERROR_CORRELATIONS.csv',corr),('BANK_USAGE.csv',usage),('SUPPORT_BY_BATTERY_SEGMENT.csv',support)]:
            target.extend(dict(task=name,domain=task['inner_holdout'],**r) for r in read(run/filename))
        for cell in ('M0','M4','S0','S1','M7'):
            oldpath=c.OUT/'diagnostic'/cell/name/'seed2024/manifest.json';m=json.loads(oldpath.read_text());oldrows=read(oldpath.parent/'metrics_by_battery.csv')
            hist.append({'task':name,'domain':task['inner_holdout'],'cell':cell,'mape_percent':m['summary_row']['inner_mape_percent'],
                'mae_soh':float(np.mean([float(r['mae']) for r in oldrows])),
                'bias_soh_pp':20*float(np.mean([float(r['bias_encoded']) for r in oldrows])),
                'reuse_only':True,'original_manifest_sha256':c.sha(oldpath)})
            costs.append({'task':name,'cell':cell,'kind':'original_N44_training_reused','seconds':m['summary_row']['training_seconds'],
                'epochs':m['summary_row']['epochs_ran'],'selected_epoch':m['summary_row']['best_epoch']})
        costs.append({'task':name,'cell':'M4','kind':'new_N45_exact_state_replay','seconds':replay['replay_seconds'],
            'epochs':replay['selected_epoch'],'selected_epoch':replay['selected_epoch']})
        costs.append({'task':name,'cell':'Gate_A','kind':'N45_task_analysis_plus_replay','seconds':d['seconds_including_replay'],
            'epochs':None,'selected_epoch':None})
        assert abs(get('M4')-next(r['mape_percent'] for r in hist if r['task']==name and r['cell']=='M4'))<2e-5
    repair=json.loads((REPORT/'PROTOCOL_REPAIR.json').read_text())
    costs.append({'task':'outer_HUST__inner_ISU_ILCC','cell':'M4','kind':'discarded_replay_due_Ridge_shape_error',
        'seconds':repair['discarded_replay_seconds'],'epochs':repair['first_completed_replay']['selected_epoch'],'selected_epoch':repair['first_completed_replay']['selected_epoch']})
    conditions={'mean_gain_at_least_0.03pp':float(np.mean([r['A2_gain_pp'] for r in results]))>=.03,
        'positive_domains_at_least_3':sum(r['A2_gain_pp']>0 for r in results)>=3,
        'worst_domain_loss_at_most_0.20pp':min(r['A2_gain_pp'] for r in results)>=-.20,
        'beats_wrong_values_in_at_least_3_domains':sum(r['A2_vs_A3_gain_pp']>0 for r in results)>=3,
        'beats_source_mean_in_at_least_3_domains':sum(r['A2_vs_A4_gain_pp']>0 for r in results)>=3,
        'source_derived_support_threshold_all_domains':all(r['coverage_pass'] for r in results)}
    passed=all(conditions.values())
    gate={'status':'PASS' if passed else 'STOP','conditions':conditions,'mean_gain_pp':float(np.mean([r['A2_gain_pp'] for r in results])),
        'positive_domains':sum(r['A2_gain_pp']>0 for r in results),'worst_loss_pp':max(0,-min(r['A2_gain_pp'] for r in results)),
        'domains_better_than_wrong_values':sum(r['A2_vs_A3_gain_pp']>0 for r in results),
        'domains_better_than_source_mean':sum(r['A2_vs_A4_gain_pp']>0 for r in results),
        'new_architectures_trained':0,'gate_B_authorized_by_A':passed,'outer_experiments_run':False,
        'source_only_calibration_run':False,'lock_sha256':c.sha(lockpath),'scope':'Fixed alpha=.25 combined-key primary; Pearson cannot replace it post hoc.'}
    assert json.loads((OUT/'DIAGNOSTIC_NUMERICAL_REPAIR.json').read_text())['primary_MAPE_was_already_filtered']
    c.jwrite(OUT/'GATE_A_DECISION.json',gate)
    for filename,rows in [('GATE_A_COMPARISON.csv',results),('COVERAGE_GATE.csv',coverage),('COMPUTE_LEDGER.csv',costs),
        ('ALL_SUMMARY.csv',allsegments),('ALL_PAIRED_GAIN.csv',allpaired),('HISTORICAL_CONTROLS.csv',hist),
        ('ALL_SIMILARITY_CORRELATIONS.csv',corr),('ALL_BANK_USAGE.csv',usage),('ALL_SUPPORT.csv',support)]:c.cwrite(OUT/filename,rows)
    validcorr=read(OUT/'VALID_SIMILARITY_CORRELATIONS.csv');keyrows=[]
    for r in results:
        cc=[x for x in validcorr if x['task']==r['task'] and x['outcome']=='retrieval_future_mape_percent']
        u=next(x for x in usage if x['task']==r['task'] and x['split']=='inner' and x['key']=='combined')
        mass=json.loads(u['source_dataset_weight_mass']);dominant=max(mass,key=mass.get)
        keyrows.append([r['domain'],f"{float(next(x['spearman_r'] for x in cc if x['split']=='val')):+.4f}",
            f"{float(next(x['spearman_r'] for x in cc if x['split']=='inner')):+.4f}",u['top1_unique'],u['top5_unique'],
            f"{dominant} {mass[dominant]*100:.1f}%"])
    riskrows=[];biasrows=[];segmentrows=[];historyrows=[];commonrows=[]
    for r in results:
        riskrows.append([r['domain']]+[f"{r[k]:.4f}" for k in ('M4','Ridge','A1_ret_only','A2_true_mix','A3_wrong_mix','A4_mean_mix','A5_pearson_mix')]+[f"{r['A2_gain_pp']:+.4f}"])
        biasrows.append([r['domain'],f"{r['M4_bias_soh_pp']:+.4f}",f"{r['A2_bias_soh_pp']:+.4f}",
            f"{r['M4_mae_soh']:.6f}",f"{r['A2_mae_soh']:.6f}",f"{r['retrieval_coverage_battery_macro']:.3f}",f"{r['coverage_threshold']:.3f}"])
        historyrows.append([r['domain']]+[f"{next(h['mape_percent'] for h in hist if h['task']==r['task'] and h['cell']==cell):.4f}" for cell in ('M0','M4','S0','S1','M7')])
        commoncells={x['cell']:x for x in allsegments if x['task']==r['task'] and x['split']=='inner' and x['segment']=='full'}
        commonrows.append([r['domain']]+[f"{float(commoncells[cell+'_common_support']['mape_percent']):.4f}" for cell in ('A2_true_mix','A3_wrong_mix','A4_mean_mix')])
        for segment in ('101_200','201_500','501_1000','1001_plus'):
            cells={x['cell']:x for x in allsegments if x['task']==r['task'] and x['split']=='inner' and x['segment']==segment}
            fm=lambda cell:f"{float(cells[cell]['mape_percent']):.4f}" if cells[cell]['mape_percent'] else 'NA'
            segmentrows.append([r['domain'],segment,cells['M4']['batteries'],cells['M4']['n_points'],fm('M4'),fm('A2_true_mix'),
                fm('A3_wrong_mix'),fm('A4_mean_mix')])
    st=next(r for r in results if r['domain']=='Stanford_2')
    final_status='Gate A通过；只能进入已预注册Gate B，不能直接声称架构晋级。' if passed else '**Gate A失败，STOP。不训练Forecast-Space Adapter，不启动Gate B/六域三种子/外层LODO。**'
    report=f'''# N45：Forecast-Space Retrieval Memory

## 决定

{final_status}

主混合较M4四域平均改善 **{gate['mean_gain_pp']:+.6f}pp**，正向 **{gate['positive_domains']}/4**，最坏单域损失 **{gate['worst_loss_pp']:.6f}pp**；分别胜过错配value和source均值 **{gate['domains_better_than_wrong_values']}/4、{gate['domains_better_than_source_mean']}/4**。

{table(['预注册条件','通过'],[[k,v] for k,v in conditions.items()])}

这检验固定key、Top5、temperature0.1、alpha0.25、支持门版本；不把结果升级为所有检索方法的结论。没有依据内部域结果更换key、alpha、温度、阈值或选择有利域。

## 文献事实 → 迁移假设

[RAFT ICML2025](https://proceedings.mlr.press/v267/han25d.html)提供训练历史key/future-value检索与多周期预测融合；本文不是提出这一算法。N45将其思想适配到跨电池SOH100残差及变长真实标签mask，检验同类早期历史的源future是否在未见dataset有用。原文与固定commit代码、RKD/VICReg/PCGrad/CAGrad的边界及梯度连通图见[LITERATURE_AND_GRADIENT_AUDIT.md](LITERATURE_AND_GRADIENT_AUDIT.md)。

BatteryMFormer完整预测架构和N44M现象是起点，不预设MDPM无效或少数槽等于塌缩。固定0.25混合不等于RAFT官方多周期可训练模型，更不等于尚未训练的N45 Gate B Adapter。

## 协议与Bank

四个既有内部域、seed2024、K100、原5000坐标、real-SOH MAPE。所有Bank/尺度/阈值逐task只拟合source-train；outer域排除。源真实future仅在原mask为真处参与，无法支持的future坐标回退同一M4，完全没有补造标签或按inner寿命重新定权。

支持门固定≥2个有效候选且质量≥0.2；覆盖阈值为源LOO每电池覆盖10%分位数与0.8的较大值，内部域Gate采用每电池覆盖宏均值，点级micro覆盖另列COVERAGE_GATE.csv。阈值全部在内部检索评价前锁定。

训练query排除规范化ID和完全相同RAW+SOH前缀等价组，Bank每组按ID固定取代表。保留所有候选ID、group、weight、mask哈希及合法区间。没有物理序列号的隐蔽别名无法凭空排除，这一身份元数据风险保留；dataset名称只用于划分/结果分组，不作检索特征。

source-validation与inner pack的future绝不传入Bank构造或key打分；底层既有corpus加载器会读取已有数组，未声称操作系统层从未读取非源文件。后续真实future误差和相关性仅用于事后诊断。

## 四域主结果（MAPE %）

{table(['域','M4','Ridge','A1纯检索*','A2真实混合','A3错配混合','A4均值混合','A5 Pearson混合','A2收益pp'],riskrows)}

*A1纯检索只在有支持的真实future上评价，不是完整任务可比排名。A2/A3/A4/A5全部完整目标评价，未支持位置回退M4。A4混合用A2同一支持门；A3的value和mask整体错配，其支持可改变，另外保留三者共同支持结果，不能用其替代主Gate。Ridge固定alpha10且按合法目标坐标拟合，少于2个源样本时为锚点预测先验，不将此先验当标签。

![固定混合收益与支持门槛](figures/N45_Gate_A.png)

图1：所有收益以同权重M4为参照；支持fraction为每电池宏均值，竖线连接观测覆盖与预注册源统计门槛。单训练种子，无跨训练重复误差条。

### 共同支持敏感性比较

{table(['域','A2共同支持MAPE','A3共同支持MAPE','A4共同支持MAPE'],commonrows)}

这是同一组三方均有支持坐标上的风险，不是完整任务排名。共同支持下真实value仍只在ISU/Tongji优于两种控制，MATR/Stanford仍更差，未能将control失败解释为错配mask改变覆盖所致。此补充不替代原Gate。

## 偏差与覆盖

{table(['域','M4 bias SOH pp','A2 bias SOH pp','M4 MAE SOH','A2 MAE SOH','覆盖macro','源阈值'],biasrows)}

Stanford：M4 {st['M4']:.6f}% → A2 {st['A2_true_mix']:.6f}%，有符号偏差 {st['M4_bias_soh_pp']:+.4f} → {st['A2_bias_soh_pp']:+.4f}个SOH百分点。偏差改变量与MAPE必须一起判断；即使某域改善，也不能覆盖其他域损失。

## 分段结果与生存支持

{table(['域','实际cycle段','电池数','目标点数','M4','A2','A3','A4'],segmentrows)}

分段结果为段内有标签电池的等权MAPE；不同段支持的电池集合可能不同，不能把跨段变化解释为同一总体的单纯horizon效应。ALL_SUPPORT.csv记录逐电池/段检索覆盖；各run HORIZON_METRICS.csv含每个坐标的目标数、实际评价数、检索支持目标数和MAPE/MAE/bias。无标签标空值/NA，绝非0误差。

具体失败：MATR的101–200/201–500段分别由0.5986/2.0363变为0.8599/2.2811%；Stanford的1001+段由1.8141变2.5197%，但该段仅7块电池。Tongji在501–1000仅1块、1001+无标签，不支持“长期普遍改善”的说法。MATR在1001+与M4相同，须结合零检索支持/回退判断，不能解释为成功迁移。

![分段收益、真实目标电池支持与检索覆盖](figures/N45_Segment_Gains.png)

图2：n为段内有可评估目标的电池数，cov为该段有标签电池的检索覆盖宏均值；不同面板纵轴范围不同。无目标的Tongji1001+明确NA，cov四舍五入到整数仅供标注，数值表保留全精度。

## 检索本身是否有增量

ALL_PAIRED_GAIN.csv保留每电池A2相对同权重M4收益；ALL_BANK_USAGE.csv保留Top1/Top5覆盖和候选source-domain质量。候选未来误差只在双方合法目标交集及原MAPE数值定义域上算，正式诊断使用diagnostics_corrected/下的CANDIDATE_DIAGNOSTICS.csv与VALID_SIMILARITY_CORRELATIONS.csv，不能回用于训练、重定权或挑候选。原始诊断CSV保留以便追溯，不作为正式相关性结论。

{table(['内部域','源验证ρ(key相似, future误差)','内部域ρ','Top1候选数','Top5候选数','内部域候选最大源质量'],keyrows)}

key相似–future误差关联在源验证上均负，但在未见内部域接近0或转正，未复现RAFT在其数据上得到的稳定对应。此处是探索性Spearman，无显著性/因果声明。MATR组合key约92.9%检索质量落在MICH，属于结果分组而非dataset输入，提示SOH-key近邻可能未提供可迁移的future对应；不据此替换key。A5 Pearson对照四域较M4均改善，但它不是主A2，且无获准的Adapter/匹配训练证据，不能事后换成A5宣布通过。

Gate A混合没有新增可学习参数，也没有改变M4优化，因此本轮相对M4的收益不是新网络容量/训练动力学增益；但真实value没有稳定胜过源均值/错配，仍不能将收益归为个体化检索。Stanford源均值混合4.2500%优于真实检索4.2931%，两者仍弱于SOH-only MLP的2.9665%和本轮Ridge的3.1701%。

“真实value是否优于错配/均值”由Gate中的两项control wins直接回答；未满足不能宣称个体检索独立价值。source均值对照不是新网络容量对照；可训练gate和参数匹配修正只属于尚未获准/尚未执行的Gate B。

### 严格数学性质与解释边界

令有效支持门q∈{{0,1}}、a=0.25q，则每个目标坐标上e_new=e_base+a(e_ret−e_base)，故平方误差变化严格等于2a·e_base(e_ret−e_base)+a²(e_ret−e_base)²。是否改善取决于误差方向与幅度，不能仅由key相似或retrieval单独MAPE判断。原SOH为正的评价点上，绝对百分误差满足凸组合上界，但该上界不保证优于base。这是普通代数性质，不是新检索理论或跨域保证。错配/源均值也可能纠正base偏差，因此必须要求真实value在控制组上具有额外收益。

## 历史强对照

{table(['域','M0完整BMF','M4无MDPM','SADT','SOH-only MLP','M7无辅助'],historyrows)}

这些是旧N44锁定结果，不增加独立重复。M4仍训练recovery Teacher；M7仍保留Memory预测图；二者不能混作严格单因素“无memory无aux”对照。Ridge为固定解析式拟合而非同AdamW预算，不能将其拟合成本或不同优化协议隐去。新M8无teacher基座只在Gate B定义，本轮没有用M7冒充M8。

## 复现、成本与工程修复

四项M4 selected-state SHA、source-validation每epoch轨迹及DataLoader次序均与N44一致，原选模没有重做。COMPUTE_LEDGER.csv同时列原N44训练耗时/总epoch、N45恢复至selected epoch成本和本轮分析成本；不同kind不能重复相加。恢复不等于独立重新训练实验。

首次ISU恢复后，sklearn单坐标Ridge返回1D，广播错误中断。只增加reshape并记录旧锁/新锁、已完成但未持久化权重的额外恢复成本 {repair['discarded_replay_seconds']:.2f}秒；未改变任何实验决策。该次失败与修订见PROTOCOL_REPAIR.json及N45_RETRIEVAL_LOCK_v0.json。失败后重放成本计入，不假装免费复用权重。

原相似度诊断遗漏real SOH>0.01数值过滤，遇到部分原mask为真的零SOH产生inf；正式主MAPE从一开始已过滤。事后诊断修复仅补相同数值域，保持预测、Bank、支持门、主指标和Gate不变，原始表未覆盖。DIAGNOSTIC_NUMERICAL_REPAIR.json保留回执；MAPE_DOMAIN_SUPPORT.csv另列有效MAPE标签上的覆盖。保留原canonical mask不等于确认全部零值标签的物理来源，本轮没有修改数据。

PARAMETER_GRAPH_COUNTS.csv逐参数列实际原模型注册量和各loss图可达量：M0预测5,126,025，M4预测4,157,961；M4仍有19,296,137参数可达recovery分支。它们不是每步全部非零标量梯度。Gate A检索/混合无可训练网络参数；Ridge实际拟合坐标/参数见各run RIDGE_RECEIPT.json。没有增加PCGrad/CAGrad、冻结Teacher或第二个新架构。

## 结论、优势与风险

优势：固定预测空间混合直接对照真实/错配/源均值，变长支持透明，同权重恢复可核验。风险：四内部域单种子；固定比例可能不适合未知域；支持不足导致模型回退；缺少真实物理序列号时身份排除有元数据边界。源拟合相关与样本匹配不提供因果保证。

事实置信度高（状态/指标/来源/支持回执）；跨seed与完整outer泛化未证实。不能宣称直接预测空间融合已经消除旧MDPM弱贡献，不能凭此支持CCF B/A独立结构贡献。下一步严格由Gate决定，失败即“不支持当前直接future-value retrieval版本”，不换指标继续追结果。
'''
    (REPORT/'N45_RETRIEVAL_REPORT.md').write_text(report,encoding='utf-8')
    c.jwrite(OUT/'GATE_A_DONE.json',{'status':'COMPLETE','gate_status':gate['status'],'gate_B_required':passed,
        'new_architecture_trained':False,'report_sha256':c.sha(REPORT/'N45_RETRIEVAL_REPORT.md'),'lock_sha256':c.sha(lockpath)})
    print(json.dumps(gate))

if __name__=='__main__':main()
