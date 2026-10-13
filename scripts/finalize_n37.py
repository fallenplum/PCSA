"""Post-fit domain aggregation, fixed gates, and evidence-bound reporting."""
from n37_common import *
import pandas as pd


def table(df):
    if df.empty:return 'NOT_AVAILABLE'
    cols=df.columns.tolist();lines=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for row in df.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{v:.6f}' if isinstance(v,(float,np.floating)) and np.isfinite(v) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def run():
    lock=read(LOCK);trace=read(OUT/'TRACE_COMPLETE.json');probe=read(OUT/'PROBE_COMPLETE.json')
    raw=pd.read_csv(OUT/'RAW_SOURCE_TRACE.csv');ph=pd.read_csv(OUT/'PHASE_ALIGNMENT_AUDIT.csv');branch=pd.read_csv(OUT/'CACHE_BRANCH_RECONSTRUCTION.csv')
    counts=raw.groupby('domain').agg(source_union_batteries=('battery_id','size'),raw_bytes=('raw_bytes','sum'))
    counts['aligned_eligible']=raw[raw.feature_status=='ELIGIBLE'].groupby('domain').size();counts=counts.fillna(0).reset_index()
    counts['aligned_fraction']=counts.aligned_eligible/counts.source_union_batteries
    counts.to_csv(OUT/'ALIGNMENT_DOMAIN_COVERAGE.csv',index=False,encoding='utf-8-sig')
    b=pd.read_csv(OUT/'PROBE_BY_BATTERY.csv');summary=pd.read_csv(OUT/'PROBE_METRICS.csv')
    # Pair each battery before aggregating task means and unique-domain means.
    keys=['task','CV','heldout_domain','domain','battery_id','alpha'];pivot=b.pivot(index=keys,columns='cell',values='mape_percent').reset_index()
    pairs=[];domains=[];gates={}
    for cv in sorted(b.CV.unique()):
        for alpha in [100.,10.]:
            selected=pivot[(pivot.CV==cv)&(pivot.alpha==alpha)]
            for candidate,control in [('Q3','Q0'),('Q3','Q1'),('Q3','Q2'),('Q3','Q4'),('Q3','Q5'),('Q2','Q1')]:
                s=selected.copy();s['gain_pp']=s[control]-s[candidate]
                bytask=s.groupby(['task','domain']).gain_pp.mean().reset_index()
                bydomain=bytask.groupby('domain').gain_pp.mean()
                for d,g in bydomain.items():domains.append({'CV':cv,'alpha':alpha,'candidate':candidate,'control':control,'domain':d,'mean_gain_pp':float(g),
                    'paired_battery_evaluations':int((s.domain==d).sum()),'not_independent_tasks':True})
                values=bydomain.to_numpy();rng=np.random.default_rng(2024)
                ci=np.quantile(rng.choice(values,(10000,len(values))).mean(1),[.025,.975]) if len(values) else [None,None]
                pairs.append({'CV':cv,'alpha':alpha,'candidate':candidate,'control':control,'unique_domains':len(values),
                    'mean_gain_pp':float(values.mean()) if len(values) else None,'positive_domains':int((values>0).sum()),
                    'worst_domain_gain_pp':float(values.min()) if len(values) else None,'exploratory_domain_bootstrap_low_pp':ci[0],
                    'exploratory_domain_bootstrap_high_pp':ci[1]})
    csvwrite(OUT/'PAIRED_DOMAIN_GAINS.csv',domains);csvwrite(OUT/'PAIRED_SUMMARY.csv',pairs)
    for alpha in [100.,10.]:
        p={r['control']:r for r in pairs if r['CV']=='SOURCE_DOMAIN_LODO' and r['alpha']==alpha and r['candidate']=='Q3'}
        within={r['control']:r for r in pairs if r['CV']=='WITHIN_DATASET_FIXED_EFFECT' and r['alpha']==alpha and r['candidate']=='Q3'}
        checks={'four_unique_domains':all(p[c]['unique_domains']>=4 for c in ['Q1','Q2','Q4']),
            'beats_full_SOH_history':p['Q1']['mean_gain_pp']>=.05,'beats_SOH_operating_static':p['Q2']['mean_gain_pp']>=.05,
            'positive_domain_fraction':p['Q2']['positive_domains']/max(p['Q2']['unique_domains'],1)>=.7,
            'worst_domain_bounded':p['Q2']['worst_domain_gain_pp']>=-.15,
            'beats_wrong_correspondence':p['Q4']['mean_gain_pp']>=.03,
            'within_dataset_increment':within.get('Q2',{}).get('mean_gain_pp',-np.inf)>0 and within.get('Q4',{}).get('mean_gain_pp',-np.inf)>0}
        gates[str(alpha)]={'PASS':all(checks.values()),'checks':checks}
    status='CONDITIONAL_INCREMENT_SUPPORTED_IN_EXPOSED_SOURCE_DEVELOPMENT' if all(g['PASS'] for g in gates.values()) else 'NO_STABLE_CONDITIONAL_INCREMENT_UNDER_LOCKED_ALIGNMENT'
    write(OUT/'GATE_STATUS.json',{'status':status,'gates':gates,'gate_not_relaxed':True,'SADT_architecture_gain_established':False})
    risk=b.groupby(['CV','alpha','cell','task','domain']).mape_percent.mean().groupby(['CV','alpha','cell','domain']).mean().groupby(['CV','alpha','cell']).mean().reset_index()
    risk.to_csv(OUT/'DOMAIN_EQUAL_PROBE_RISK.csv',index=False,encoding='utf-8-sig')
    exclusions=raw.groupby(['domain','feature_status']).size().reset_index(name='batteries')
    exclusions.to_csv(OUT/'RAW_EXCLUSION_REASONS.csv',index=False,encoding='utf-8-sig')
    phase_reasons=ph.groupby(['domain','status']).size().reset_index(name='observed_window_cycles')
    phase_reasons.to_csv(OUT/'PHASE_QUALITY_FAILURES.csv',index=False,encoding='utf-8-sig')
    cache=branch.groupby('branch').agg(sampled_batteries=('battery_id','size'),min_exact_fraction=('exact_fraction_after_float16','min'),
        mean_exact_fraction=('exact_fraction_after_float16','mean'),max_abs_difference=('max_abs_difference','max')).reset_index()
    recovery=read(ROOT/'configs/N37_IMPLEMENTATION_RECOVERY.json')
    early=next(r for r in pairs if r['CV']=='SOURCE_DOMAIN_LODO' and r['alpha']==100 and r['candidate']=='Q3' and r['control']=='Q0')
    increment=next(r for r in pairs if r['CV']=='SOURCE_DOMAIN_LODO' and r['alpha']==100 and r['candidate']=='Q3' and r['control']=='Q2')
    report=f'''# N37 物理对齐早期变化的条件预测信息审计

## 1. 主结论

**{status}**。这是统计探针的开发域证据，原SADT的编码器、Transformer、direct anchored预测head和选中权重没有修改。没有训练新forecasting架构；不能把Ridge收益称为SADT提升。

主alpha100在完整SOH历史以上有平均增量，但控制早期Q(V)和操作条件后只剩{increment['mean_gain_pp']:.6f}pp，{increment['positive_domains']}/{increment['unique_domains']}域正向；相对SOH100-only增益为{early['mean_gain_pp']:.6f}pp，方向为负。真实对应与域内固定效应有部分正信号，不宜说“变化毫无信息”；也不能称“信息已稳定跨域转移”。

## 2. 只读追溯与原任务

四组source-train白名单复用N36，读取其并集{trace['raw_files']}个BatteryLife标准化PKL，共{raw.raw_bytes.sum()/1e9:.3f}GB。原文件以rb打开并记录内容SHA，前后大小和mtime一致；没有对raw或canonical缓存写入。每个任务只使用自身source-train IDs，其他任务碰巧是source的同一文件也不得进入其inner/outer模型。pickle反序列化读取整文件字节，特征只接收前100个观测slot，未声称OS没读未来字节。

锁定K=100、完整未来真实SOH轨迹（.8+.2encoded）、128个固定物理query100:4999、原查询插值和SOH100 anchor。Probe训练用各query的masked监督，不与SADT神经网络的原优化过程等价；全有效未来点均参与最终MAPE，不能以稀疏query评分代替完整轨迹评分。训练不足五条标签的query承接最后已支持query的预测，尾部误差仍计入，覆盖见逐电池表。

## 3. 采样轴、相位、单位与缓存

原PKL字段为V、A、Ah、s；本机各dataset转换代码和SHA逐项追溯于UNIT_CONVERSION_CODE_TRACE.json。Tongji/HUST/CALCE包含mA→A等转换；部分Ah是I×dt积分衍生量，不能当独立传感器测量。float64容器和字段spacing只证明数值存储，不能证明传感器精度；仪器采集文件及校准没有独立核验。raw SOC_interval是协议范围，legacy SOC由容量构造，不是实测SOC。

本机time_normalization_utils还包含按dataset名缩放时间、修复reset和压缩>300s间隔的逻辑，原PKL究竟由哪个版本转换没有唯一证明；因此未自动改正时间或将I×dt一致性当原始计时无误的证明。代码边界见TIME_NORMALIZATION_CODE_BOUNDARY.json。抽样phase失败例（ILLUSTRATIVE_PHASE_FAILURES.json）显示负电流段包含多档/变化电流；HUST/MATR/RWTH全部未通过本轮完整负电流段恒流规则，不是证明这些域的电池曲线不可物理对齐。没有后验重新切片来救门禁。

canonical V/I/Q为float16，电流经名义Ah归一化为C-rate，新增normalized coordinate不是SOC。原cache key对capacity与protocol_soc发生碰撞={trace['key_collision']}；扩大到{trace['sampled_cache_branch_batteries']}个source样本，两分支重建对比如下，不能扩大为全部corpus的唯一分支证明：

{table(cache)}

新变化特征不读旧resampling cache，不改cache键；按实际V点重新插值，明确相位和电流匹配，无外插、无索引轴伪装物理轴。

## 4. 可信对齐范围与失败

slot6–10与96–100各至少三条合格放电曲线；最长连续负电流段至少20点，电流CV≤0.10，Ah和电流积分相对差≤0.20，时间单调、容量回退和电压上跳受限，早晚电流相对差≤0.10或绝对差≤0.02C。固定3.1–3.4V七点至少五点共同支持，容量按名义Ah归一化。不同化学体系相同V不代表同SOC或同反应，未做温度匹配，不宣称物理因果。

{table(counts)}

{table(exclusions)}

质量失败是这个对齐方案的覆盖限制，可能存在假阴性；不是判定该dataset无退化信息。没有利用未来标签调整窗口、网格或质量阈值。

UL_PUR仅一块合格电池，不能构造域内不同电池错配，因此四个task均从所有cell的共同子集中排除并记录BLOCKED_SINGLETON_WRONG_CONTROL；没有把它作为有效第七个迁移域。低覆盖域的源内留域证据不等于原outer LODO的新确认。

## 5. 简单条件Probe

Q0=SOH100；Q1=完整100点SOH历史；Q2=Q1+早期Q(V)+观测电流和电压范围+可用性；Q3=Q2+真实跨圈delta Q(V)；Q4=Q2+同dataset、同CV分区错配delta；Q5=Q2+同维固定随机列。所有cell相同电池子集，训练分区独立填补和StandardScaler。alpha100主分析和10敏感性均预注册，不挑更好的alpha。只有域内固定效应辅助诊断提供共同dataset ID；跨dataset主检验完全不输入ID。

{table(risk)}

## 6. 配对转移与dataset confounding

逐电池配对→task/domain平均→unique domain等权，重复任务不算新独立域。域bootstrap仅探索区间，没有确认性p值。下面包括源内LODO和同域不同电池留出+共同dataset固定效应：

{table(pd.DataFrame(pairs))}

## 7. 冻结门禁与架构决策

{json.dumps(gates,ensure_ascii=False,indent=2)}

只有两个alpha都通过全部门禁，才称具有稳定条件信息。当前是否GO由GATE_STATUS.json机械决定。尚未证明固定SADT可利用变化特征，也未证明新架构或六baseline论文收益；统计门未过就不自动追加MLP或更复杂架构挽救。

## 8. 优势、风险与置信度

优势：原始内容SHA、read-only统计核对、显式相位/电压/电流约束、完整SOH与操作条件控制、未见source dataset、域内固定效应、错配和等维噪声对照、完整未来轨迹计分。

风险：严格筛选改变有效研究总体；小域不足，温度/采集校准不完整，当前状态不能消除所有工况影响；跨化学共同电压窗只支持局部物理可比；源域已反复暴露且物理同胞身份未独立去重。Ridge负结果可能来自线性能力或长尾外推限制，不能断言互信息为零。代码/只读和缓存诊断置信度高，广义退化机制结论置信度低。

## 9. 资源与复现

raw追溯{trace['wall_seconds']:.1f}s，探针{probe['wall_seconds']:.1f}s；实际{probe['complete_cell_CV_alpha_fits']}个cell×CV×alpha拟合、内部masked多输出Ridge solver拟合{probe['ridge_solver_fits']}次。GPU forecasting fits=0。探针不保存大模型或临时曲线，仅保留小型特征与审计文本。lock SHA={sha(LOCK)}；实现NaN转换在任何标签读取和fit前修复，PRE_PROBE_IMPLEMENTATION_REPAIR.json记录原锁、修复锁及Git历史。

另有{recovery['aborted_successful_ridge_solver_fits']}次Ridge solver在单query输出形状错误后中止、没有完成评分，原日志保留，随后只修复二维shape并记录IMPLEMENTATION_RECOVERY。独立审计用无sklearn的正规方程重算8个cell、40条完整轨迹MAPE（不是新architecture）；线性解数及差值见DELIVERY_AUDIT.json，单列而不冒称首次拟合。六块source电池追加只读相位示例，没有额外预测训练。

命令：`python -X utf8 scripts/run_n37_source_trace.py`，`python -X utf8 scripts/run_n37_conditional_probes.py`，`python -X utf8 scripts/finalize_n37.py`，`python -X utf8 scripts/audit_n37_delivery.py`。使用tslib环境，OMP/MKL/OPENBLAS线程4；完成原始追溯后不重复扫描。旧N36原数据缓存按read-only本机路径引用，不上传原始数据。

## 10. 文献与下一步

[Severson等Nature Energy原文](https://doi.org/10.1038/s41560-019-0356-8)使用早期放电电压曲线；本轮借鉴物理Q(V)诊断，但没有复现其寿命分类任务。[BatteryLife官方仓库及源脚本](https://github.com/Ruifeng-Tan/BatteryLife)提供字段标准化和数据版本说明，其README披露过time_in_s修复。不能以脚本版本自动认定本机PKL就是某一公开版本。本轮只根据实际内容hash、单位一致性和相位质量判定可用性。

拓展思考：若质量门使部分域缺席，先补同相位、同电流、温度可知的原始prefix资源，再研究迁移；不要仅将容器升精度或更换网络当作恢复物理信息。你可能想知道：这些探针的全未来计分保留了无源标签支持尾部，未来长度只作评估监督mask，不会作为测试query的输入。
'''
    (ROOT/'report').mkdir(exist_ok=True);(ROOT/'report/N37_MAIN_REPORT.md').write_text(report,encoding='utf-8')
    write(OUT/'STATUS.json',{'status':'EXPERIMENTS_COMPLETE_AUDIT_PENDING','main_decision':status,'raw_files':trace['raw_files'],
        'aligned_batteries':trace['eligible_batteries'],'source_only':True,'outer_or_inner_evaluated':False,'new_forecast_architecture_fits':0,
        'SADT_head_changed':False,'actual_probe_cell_fits':probe['complete_cell_CV_alpha_fits'],'actual_ridge_solver_fits':probe['ridge_solver_fits'],
        'lock_sha256':sha(LOCK),'statistical_probe_not_architecture_gain':True})
    print(json.dumps(read(OUT/'STATUS.json')))

if __name__=='__main__':run()
