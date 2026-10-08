"""Build the Chinese M2 report from independently verified completed evidence."""
import statistics
from verify_m2_delivery import ROOT,OUT,AUDIT,audit,read,rows,mean,cell

def main():
    proof=audit(False);decision=read(OUT/'M2_DECISION.json');stage='M21' if proof['new_formal_fits']==36 else 'M20'
    gate=decision[stage+'_gate'];summary=rows(OUT/f'{stage}_SUMMARY.csv');seed_count=3 if stage=='M21' else 1
    values={v:mean(float(r['mape_percent']) for r in summary if r['variant']==v) for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT')}
    body=['# M2.0 — Anchored Mamba2 × Trend–Horizon Correction Transfer','',
        f"**实际状态：{decision['status']}。** 新正式训练 {proof['new_formal_fits']} 次，共 {proof['new_training_epochs']} epoch；历史基线复用 {proof['reused_baseline_cells']} 个 cell。",
        f"M2.0={decision['M20_gate']['status']}；M2.1={decision['M21_gate']['status']}。训练仅使用源训练与源验证；outer/NaZn 保持未评估。",'',
        '## 核心结论','',
        '问题是固定 N13 趋势—时距修正是否在强 anchored Mamba2 主干上提供可稳定归因的收益。B2 对 B1 的差值检验趋势输入作用，B2 对 B0 的差值检验总收益；两项均须通过冻结门槛。',
        '本轮全部门槛通过。结果仍属于重复使用源验证集的开发证据，不构成独立泛化或显著性证明。' if gate['status']=='PASS' else '本轮未满足全部冻结门槛。这条固定趋势—时距修正迁移方向按规则停止；不重新选择窗口、不设计新损失，也不由 B3 的结果替代 B2 门槛。','',
        '|组别|主干与预测头|MAPE %|名义可训练参数|','|---|---|---:|---:|']
    descriptions={'B0':'R2_NO_SSM + 原 Direct Head（复用）','B1':'R2_NO_SSM + Generic Horizon Correction','B2':'R2_NO_SSM + Trend–Horizon Correction','B3':'完整 split-path Mamba2 + Trend–Horizon Correction','R2_DIRECT_CONTEXT':'完整 Mamba2 + 原 Direct Head（历史诊断参照）'}
    for v in values:
        count=next(r['active_parameters'] for r in summary if r['variant']==v)
        body.append(f'|{v}|{descriptions[v]}|{values[v]:.6f}|{count}|')
    body+=['',f"统计顺序：每电池未来点 MAPE → 每配置 source-domain 等权 → 四配置及 {seed_count} seed 等权。五行中只对 B1/B2/B3 进行了新训练；历史完整 Direct Head 仅用于互补性诊断。",'',
        '## 冻结门槛与逐电池结果','',
        '|比较|平均改善 pp|正配置|正 pair|唯一电池改善|电池中位数改善 pp|门槛|','|---|---:|---:|---:|---:|---:|---|']
    for c in gate['comparisons']:
        u=c['unique_battery'];nfold=sum(v>1e-9 for v in c['fold_gains_pp'].values())
        body.append(f"|{c['candidate']} vs {c['baseline']}|{c['mean_gain_pp']:+.6f}|{nfold}/4|{c['positive_pairs']}/{c['pair_count']}|{u['improved']}/{u['unique_batteries']} ({u['improvement_ratio']*100:.2f}%)|{u['median_gain_pp']:+.6f}|{'PASS' if c['pass'] else 'NO_GO'}|")
    body+=['','每个唯一物理电池先在可用配置/种子内等权平均，再投一票。56 个唯一电池的重复出现记录不作为独立样本。改善为 baseline−candidate；正值为候选更好。',
        'M2.0：B2 对 B1 ≥0.01pp、对 B0 ≥0.03pp；两比较均至少3/4配置改善、最坏配置退化≤0.15pp、至少50%唯一电池改善且中位数改善严格为正。M2.1 额外要求≥9/12正pair、≥2/3正seed。所有门槛在新正式训练前冻结；是资源分配标准，不是统计检验。','']
    for c in gate['comparisons']:
        failed=[k for k,v in c['checks'].items() if not v];u=c['unique_battery']
        body.append(f"- {c['candidate']} vs {c['baseline']}：未通过项={', '.join(failed) if failed else '无'}；最差配置退化 {c['worst_fold_regression_pp']:.6f}pp；最差电池改善 {u['minimum_gain_pp']:+.6f}pp；最大电池改善 {u['maximum_gain_pp']:+.6f}pp。")
        if u['top5_share_of_sum_positive_gains'] is not None: body.append(f"  前5个受益电池占所有正改善量之和的 {u['top5_share_of_sum_positive_gains']*100:.2f}%；该指标只作集中度描述，不是事后改门槛。")
    body+=['','## Source-domain 风险','',
        '|组别|平均 source-domain 风险标准差 %|平均配置内最坏 domain MAPE %|所有配置/seed 最坏 domain MAPE %|',
        '|---|---:|---:|---:|']
    domains=rows(OUT/f'{stage}_SOURCE_DOMAIN_RISK.csv')
    for v in values:
        rr=[r for r in summary if r['variant']==v]
        body.append(f"|{v}|{mean(float(r['source_risk_std_percent']) for r in rr):.6f}|{mean(float(r['source_risk_max_percent']) for r in rr):.6f}|{max(float(r['mape_percent']) for r in domains if r['variant']==v):.6f}|")
    gains=[]
    for d in sorted({r['dataset'] for r in domains}):
        a={(r['fold'],r['seed']):float(r['mape_percent']) for r in domains if r['dataset']==d and r['variant']=='B2'}
        for baseline in ('B1','B0'):
            b={(r['fold'],r['seed']):float(r['mape_percent']) for r in domains if r['dataset']==d and r['variant']==baseline};assert a.keys()==b.keys()
            gains.append((mean(b[k]-a[k] for k in a),d,baseline))
    worst=min(gains)
    body+=['',f"最差平均 source-domain 对比为 {worst[1]}：B2 相对 {worst[2]} 改善 {worst[0]:+.6f}pp。Domain 风险只在该 domain 作为源验证时计算，不能解释为它被留出作为 outer test 时的泛化。",'',
        '## 预测时距','', '|组别|未来1–50 MAPE %|1–100|1–200|1–400|>400|','|---|---:|---:|---:|---:|---:|']
    hh=rows(OUT/f'{stage}_HORIZON_ERRORS.csv');names=('h50','h100','h200','h400','long')
    for v in values:
        vv=[mean(float(r['mape_percent']) for r in hh if r['variant']==v and r['horizon']==h and r['mape_percent']!='') for h in names]
        body.append('|'+v+'|'+'|'.join(f'{x:.6f}' for x in vv)+'|')
    support={h:sum(int(r['battery_support']) for r in hh if r['variant']=='B0' and r['horizon']==h)//seed_count for h in names}
    body+=['',f"每 seed 支持记录数：{support}。区间为累计前缀，>400为未来第401周期之后；支持不足的电池不会补零。所有组同一 masked evaluator/同一电池支持。tau 点与区间定义保持 M0/M1，不事后重定义。",'',
        '## SSM carry 与趋势修正：只能作诊断','']
    context=rows(OUT/f'{stage}_SSM_TREND_CONTEXT.csv');did=mean(float(r['descriptive_difference_in_differences_pp']) for r in context)
    body.append(f"B3 相对 B2 的均值改善为 {values['B2']-values['B3']:+.6f}pp。完整主干的趋势修正相对其历史 Direct Head 改善 {values['R2_DIRECT_CONTEXT']-values['B3']:+.6f}pp；reset 主干对应改善 {values['B0']-values['B2']:+.6f}pp。描述性差分之差为 {did:+.6f}pp。")
    body+=['缺少“完整 Mamba2 + Generic Correction”组，无法把完整主干上的趋势收益与通用容量收益再隔离。因此差分之差不能单独证明 trend-specific SSM 互补，更不能声称状态转移机制创新。B3不能挽救失败的B2 gate。','',
        '## 实现与复用审计','',
        '原 N13 5→32→1 网络、GELU、0.1 Dropout、零初始化输出层、tau/tau²、80:100最近斜率、50:100中期斜率、最近减60:80斜率（均×1000）保持不变。趋势是已有K100输入的确定性摘要，未引入新观测或未来标签。',
        'B1/B2修正网络、初始张量、原主干初始化、训练shuffle顺序、损失、预算和模型选择规则相同；sole input difference是3个趋势坐标。16个前置测试零失败/零跳过，使用真实官方SSD/causal-conv CUDA。',
        '修正头原生Dropout使用checkpointed独立CUDA随机流（seed+13000），避免改变主干全局Dropout序列；恢复状态含CPU/CUDA/NumPy/shuffle和修正头RNG。零修正直接加到已anchored M1输出，保留FP16零起点；不减anchor后重加。与旧N13相比，锚点加法结合顺序和RNG编排属于明确的迁移协议适配，不声称重放旧Transformer整条训练路径。',
        '联合梯度裁剪仍为所有trainable参数clip1，新修正梯度会参与联合范数，这是新增头的训练效果。保留主干RNG不意味着后续已训练权重相同。候选没有加载baseline selected checkpoint作warm start。',
        '历史baseline按原artifact/source/checkpoint/lineage/optimizer/初始化/运行环境核验，再只用源验证重放。原CSV和选中epoch完全保留；编译wrapper路径不同但内容hash一致。']
    reuse=[read(cell(v,f,s)/'reuse_audit.json') for v in ('B0','R2_DIRECT_CONTEXT') for f in ('HUST','ISU_ILCC','RWTH','MATR') for s in ([2024,42,3407] if seed_count==3 else [2024])]
    body+= [f"最初1e-9数值容差在既有完整Mamba Direct Head参照的1.600891748054778e-7pp差异处（B0重放完全一致）触发三次失败，发生于新正式训练前，日志保留。重放容差明确冻结为1e-5（最小晋级边际的1/1000）；实际所有重放最大绝对指标差异 {max(r['maximum_absolute_metric_difference'] for r in reuse):.12g}。门槛和原baseline指标未调整。",'',
        '## 数值失败与恢复：明确的执行偏差','',
        'B2/MATR 在 epoch10 的非有限梯度导致原 fail-fast runner 三次恢复失败。训练梯度诊断从同一 epoch9 checkpoint 重放，scale65536出现梯度inf；按已有backoff_factor0.5减至32768后该epoch全部14批梯度有限。诊断未调用验证集，诊断权重与优化更新全部丢弃。',
        '只调整checkpoint内scaler.scale和growth_tracker；模型、optimizer、best state、数据shuffle及CPU/CUDA/NumPy/修正RNG均逐字段完全保留。原checkpoint单独保留、SHA绑定。正式训练重新从epoch9边界完成epoch10，最多epoch40/patience10不变；已完成B0/B1及其他M2 cell均未重训。',
        '这是数值失败之后添加的运营恢复步骤，并非原先预注册的重试流程；不能把整次执行描述为没有偏差的完全自动协议。各组模型初始化、最大训练预算、网络、损失、学习率、趋势窗口和晋级门槛没有变化。AMP实际loss scale是状态变量，这个cell的scale路径已改变，相关风险与失败日志保留。',
        '回退依据：[PyTorch 2.8 AMP说明](https://docs.pytorch.org/docs/2.8/amp.html)。`audit/M2_AMP_NUMERICAL_RECOVERY.json`保存训练梯度证据、scale前后、备份SHA和正式恢复完成标记。','',
        '## 优势与劣势（风险）','',
        '**优势：** 固定原N13网络和信息变换；配对初始化/随机流/训练顺序；审计式复用B0；先低成本筛查再条件三seed；唯一电池收益约束；负结果及失败日志保留。',
        '**劣势（风险）：** 反复使用源验证集有开发偏差，四配置重复电池并非独立重复。B1名义225参数中的96个输入权重因置零而函数上无效，所以等参数不能完全排除函数类差异。单seed筛查不能证实种子稳定性。时距支持条件不同；缺少完整泛化评估和完整factorial对照。',
        '**置信度：** 完成状态、指标和冻结门槛重算为高；当前源验证方向判断为中；独立跨域泛化与机制归因为低。未给出缺乏独立数据支持的概率或显著性。','',
        '## 交付与复现','',
        '标准库脚本 `scripts/verify_m2_delivery.py --evidence-only` 可在无torch/原始数据/权重的解压目录重算指标、门槛及唯一电池票数；完整本地审核还核查所有selected权重SHA。训练命令 `python scripts/run_m2_trend_horizon.py --stage pipeline --resume` 会核验已完成cell并按原gate停止或确认。',
        '代码、锁定协议、逐epoch记录、batch-order hashes、逐电池指标、domain/horizon风险、门槛、审计、图和源CSV都保留。训练checkpoint与canonical原始数据只保留本地，不进入轻量ZIP或Git。','',
        '## 拓展思考','',
        '固定修正未通过门槛时，应保留强reset基线和反证，而不是靠更多模块追求源验证均值。即使少数电池获益，也要解释未受益电池的支持、退化形状与主干误差。','',
        '## 你可能想知道','',
        '趋势摘要来自已有输入，显式注入收益属于表示/优化增益，而非额外传感信息。若以后重新探索新的损失或窗口，需要作为新版本预注册，不能改写本轮结论。','']
    (ROOT/'report/M2_TREND_HORIZON_TRANSFER_REPORT.md').write_text('\n'.join(body),encoding='utf-8')
    (ROOT/'report/M2_README_FIRST.md').write_text('# M2 evidence handoff\n\nRead M2_TREND_HORIZON_TRANSFER_REPORT.md and M2_PREREGISTRATION.md.\n\nPortable verification: `python -I scripts/verify_m2_delivery.py --evidence-only`.\n\nFull training requires the recorded CUDA/mamba runtime, external read-only canonical data and original M1 selected baseline weights. Environment and hashes are in audit/M2_PREFLIGHT.json. Compiler wrapper must point to the verified existing local toolchain. No dependency upgrades are part of this protocol.\n\nRun preflight, then smoke, then `python scripts/supervise_m2_pipeline.py`. Use the frozen execution source record and the original source commit when reproducing training. Candidates initialize from seeds; baseline weights are used solely for source-only replay. Source validation is the sole selection/evaluation split. Outer targets and Na/Zn are not evaluated.\n\nCheckpoints and raw data are intentionally external to the lightweight evidence ZIP. The recorded original baseline paths are local provenance, not portable dependencies for evidence-only replay.\n',encoding='utf-8')
    print('M2 verified report written',values)
if __name__=='__main__':main()
