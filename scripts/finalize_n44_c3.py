"""Audit the C3 confirmation independently of the failed original C5 gate."""
import time
import n44_common as c
from finalize_n44 import read_csv,mean,mdtable
from run_n44_c3 import OUT,LOCK


def main():
    lock=c.json.loads(LOCK.read_text());rows=read_csv(OUT/'MATRIX.csv')
    assert len(rows)==90 and c.json.loads((OUT/'STATUS.json').read_text())['status']=='COMPLETE'
    assert c.sha(c.LOCK)==lock['parent_screen_lock_sha256']
    assert c.sha(c.OUT/'SCREEN_DECISION.json')==lock['parent_screen_decision_sha256']
    assert c.sha(c.ROOT/'report/n44/C3_CONFIRMATION_PROTOCOL.md')==lock['confirmation_protocol_sha256']
    for p,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/p)==h
    ix={(r['task'],r['cell'],int(r['seed'])):r for r in rows};assert len(ix)==90
    manifests={};checks=[];horizon_rows=[];behavior=[]
    for key,r in ix.items():
        path=c.ROOT/r['manifest'];m=c.json.loads(path.read_text());assert m['status']=='COMPLETE'
        assert m['inner_assessment_count']==1
        for f,h in m['artifact_sha256'].items():assert c.sha(path.parent/f)==h
        assert m['selected_state_hash']==r['selected_state_hash']
        contract=lock['source_contracts'][r['task']]
        assert m['stats_sha256']==contract['stats_sha256'] and m['split_audit']==contract['split_audit']
        assert m['corpus_sha256']==contract['corpus_sha256']
        battery=read_csv(path.parent/'metrics_by_battery.csv')
        assert len(battery)==int(r['inner_battery_count'])==len({x['battery_id'] for x in battery})
        assert {x['dataset'] for x in battery}=={r['inner_domain']}
        value=mean([float(x['mape_percent']) for x in battery])
        assert abs(value-float(r['inner_holdout_mape_percent']))<1e-9
        if r['cell'] in ('C2','C3','C4'):
            assert int(r['total_params'])==1005284
            assert int(r['active_params'])==int(r['nonzero_gradient_params'])==888416
            dg=c.json.loads((path.parent/'selected_attention_diagnostics.json').read_text())
            assert dg['used_for_selection'] is False
            for record in dg['statistics']:behavior.append(dict(record,cell=r['cell'],task=r['task'],seed=int(r['seed'])))
        for h in ('h1_100','h101_500','h501_plus','h1001_plus'):
            v=[float(x[h+'_mape_percent']) for x in battery if x.get(h+'_mape_percent','')!='']
            horizon_rows.append({'cell':r['cell'],'task':r['task'],'inner_domain':r['inner_domain'],
                'seed':int(r['seed']),'horizon':h,'battery_count':len(v),'mape_percent':mean(v) if v else None})
        checks.append({'cell':r['cell'],'task':r['task'],'seed':int(r['seed']),'artifact_hashes_valid':True,
                       'metric_recalculated':value,'source_contract_identical':True,'inner_evaluations':1})
        manifests[key]=(m,path,battery)
    for (task,cell,s),(m,path,battery) in manifests.items():
        base,bpath,bb=manifests[(task,'C0',s)]
        assert m['base_initial_hash']==base['base_initial_hash']
        assert m['shared_encoder_history_hash']==base['shared_encoder_history_hash']
        for a,b in zip(read_csv(path.parent/'training_order_hashes.csv'),read_csv(bpath.parent/'training_order_hashes.csv')):
            assert a['source_order_sha256']==b['source_order_sha256'] and a['sample_count']==b['sample_count']
        assert [(x['battery_id'],x['valid_points']) for x in battery]==[(x['battery_id'],x['valid_points']) for x in bb]
    scopes={'primary_unseen_seeds':[42,3407],'all_three_seeds':[42,2024,3407]}
    summaries=[];by_domain=[];paired=[];seed_rows=[]
    for scope,seeds in scopes.items():
        for cell in lock['cells']:
            rv=[r for r in rows if r['cell']==cell and int(r['seed']) in seeds]
            sm=[mean([float(x['inner_holdout_mape_percent']) for x in rv if int(x['seed'])==s]) for s in seeds]
            summaries.append({'scope':scope,'cell':cell,'mean_mape_percent':mean(sm),
                'seed_macro_std':float(c.np.std(sm,ddof=1)),
                'total_params':int(rv[0]['total_params']),'active_params':int(rv[0]['active_params']),
                'recorded_mean_run_seconds':mean([float(x['wall_time_seconds']) for x in rv]),
                'mean_epochs':mean([int(x['epochs_ran']) for x in rv])})
            for s,value in zip(seeds,sm):seed_rows.append({'scope':scope,'cell':cell,'seed':s,'macro_mape_percent':value})
            for task in lock['tasks']:
                name=c.taskname(task);v=[float(ix[(name,cell,s)]['inner_holdout_mape_percent']) for s in seeds]
                by_domain.append({'scope':scope,'cell':cell,'task':name,'inner_domain':task['inner_holdout'],
                    'mean_mape_percent':mean(v),'std_across_seeds':float(c.np.std(v,ddof=1))})
        for control in lock['gate']['comparators']:
            domain_gains=[];seed_gains={s:[] for s in seeds}
            for task in lock['tasks']:
                name=c.taskname(task);gg=[]
                for s in seeds:
                    gain=float(ix[(name,control,s)]['inner_holdout_mape_percent'])-float(ix[(name,'C3',s)]['inner_holdout_mape_percent'])
                    gg.append(gain);seed_gains[s].append(gain)
                domain_gains.append(mean(gg))
            pos=sum(x>0 for x in domain_gains);pos_seed=sum(mean(x)>0 for x in seed_gains.values())
            harm=max(0.,-min(domain_gains));gain=mean(domain_gains)
            passed=gain>=.03 and pos>=4 and pos_seed>=2 and harm<=.20
            paired.append({'scope':scope,'candidate':'C3','control':control,'mean_gain_pp':gain,
                'positive_domains':pos,'domains':6,'positive_seed_macros':pos_seed,'seeds':len(seeds),
                'worst_domain_harm_pp':harm,'gate_passed':bool(passed)})
    passed=all(x['gate_passed'] for x in paired)
    c.jwrite(OUT/'DECISION.json',{'candidate':'C3','status':'CONFIRMED_INTERNAL' if passed else 'STOP',
        'all_comparisons_passed':passed,'comparisons':paired,'lock_sha256':c.sha(LOCK),
        'candidate_selected_after_original_screen':True,'original_c5_decision_unchanged':True,
        'architecture_hyperparameters_changed_after_selection':False,'outer_lodo_authorized_by_this_evidence':passed})
    for name,values in [('SUMMARY',summaries),('BY_DOMAIN',by_domain),('PAIRED_COMPARISONS',paired),
                        ('SEED_MACROS',seed_rows),('HORIZONS',horizon_rows),('SELECTED_ATTENTION',behavior),('VALIDATION',checks)]:
        c.cwrite(OUT/(name+'.csv'),values)
    summary_table=mdtable(['Cell','未见种子 MAPE %','三种子 MAPE % ± seed SD','有梯度参数'],[
        [cell,f"{next(x for x in summaries if x['scope']=='primary_unseen_seeds' and x['cell']==cell)['mean_mape_percent']:.6f}",
         f"{next(x for x in summaries if x['scope']=='all_three_seeds' and x['cell']==cell)['mean_mape_percent']:.6f} ± {next(x for x in summaries if x['scope']=='all_three_seeds' and x['cell']==cell)['seed_macro_std']:.6f}",
         next(x for x in summaries if x['cell']==cell)['active_params']] for cell in lock['cells']])
    domains=[t['inner_holdout'] for t in lock['tasks']]
    domain_table=mdtable(['Cell']+domains,[[cell]+[f"{next(x for x in by_domain if x['scope']=='all_three_seeds' and x['cell']==cell and x['inner_domain']==d)['mean_mape_percent']:.6f}" for d in domains] for cell in lock['cells']])
    pairing=mdtable(['范围','对照','C3 平均改善 pp','正向域','正向种子','最坏域损失 pp','通过'],[
        [r['scope'],r['control'],f"{r['mean_gain_pp']:+.6f}",f"{r['positive_domains']}/6",f"{r['positive_seed_macros']}/{r['seeds']}",
         f"{r['worst_domain_harm_pp']:.6f}",str(r['gate_passed'])] for r in paired])
    report=f'''# N44-C3 独立确认报告

## 结论

**{'C3 达到内部确认门槛。' if passed else 'C3 未达到独立确认门槛，停止继续扩展。'}**

N44 原主候选 C5 的 STOP 判定保持不变。C3 是四域 seed=2024 筛选后选出的探索性结果；本报告明确区分该选择样本与新的确认样本。结构、λ=0.5、输入、K=100、锚点、分割、优化器、loss 和模型选择均未调整。

完成六域 × 三种子 × 五模型的 90 项结果，复用 48 项，新增 42 次训练；主要确认集仅 seeds 42/3407，共六域 12 个 task-seed 配对。全部三种子作为补充完整结果。没有运行外层目标域或重跑六 Baseline。

## 汇总

{summary_table}

SD 是 seed 的六域宏均值标准差，不是独立电池置信区间。MAPE 为 real-SOH 百分比；所有域等权。

## 逐域三种子均值

{domain_table}

CALCE 的样本很少，仍按原协议保留，不因不利结果排除。各 seed、逐电池、有效 horizon 支持数均已提交。

## 预先冻结的判定

{pairing}

每个对照在未见种子和全部三种子两个范围都必须通过。标准来自训练前写入的 `C3_CONFIRMATION_PROTOCOL.md` 与配置 SHA256，未看结果修改。

## 机制判断

实测失败集中在两个方面：四域筛选中，C3 对 SADT 的平均 0.235740 pp 改善有约 0.213117 pp 来自单个 Stanford_2 任务；新种子中，C3 在该域对等参数 C2 的平均收益变成负值。新增 HUST 上，C3 的两个未见种子均值为 6.322613%，SADT 为 5.646389%，损失 0.676224 pp。不能把这种负迁移用其余域的小幅改善掩盖。

所有差分投影均实际参与训练；selected-state C3 修正权重范数范围 0.343893–0.844674，注意力行和均值为 0.5。因此结果并非来自“零初始化分支一直没有启动”。这些观测支持判定结构收益不稳，但没有唯一定位其因果原因；优化轨迹改变与内容检索改变仍同时存在。

严格代数：`A−0.5B = 0.5A+0.5(A−B)`，所以修正既包含原检索，也包含差分。它不满足公共 value 偏置完全消除，不能解释成严格噪声消除器。C2 对照加性容量、C4 对照零行和差分；这些比较还会改变优化中的特征/梯度尺度，不能从预测误差唯一识别物理原因。

{'内部证据支持这一具体差分检索结构的增量价值，但尚未证明其电化学含义或论文新颖性；下一步应冻结结构做完整外层协议。' if passed else '筛选中最低的均值没有充分跨种子、跨域复现。不能把单种子收益包装成已验证的差分去噪机制，也不继续调 λ、增加门控或更换健康带宽以追逐这些验证结果。'}

DIFF Transformer 已存在两图相减；这里的固定部分差分和 baseline-preserving 集成不构成全新注意力族。即使性能通过，也仍需明确新的任务贡献及强外层实证，不能据此承诺 CCF B/A 录用。

## 核验与成本

- 90 项 manifest 和内部 artifact hash 全部通过；逐电池 MAPE 可重算；source split/scaler、共享初始化和训练样本顺序与 SADT 一致。
- C2/C3/C4 均为 1,005,284 总参数、888,416 有梯度参数。没有通过未使用参数配平。
- 记录 selected-state attention 行为、完整学习曲线、每次 selected hash；无临时网络权重落盘。
- 累计新增训练耗时 {sum(float(r['wall_time_seconds']) for r in rows if r['result_reused']=='False'):.2f} 秒，不包含文件准备和报告；原阶段复用的耗时不重复计算。
- 优势：同一结构在未见种子和新增域上直接验证，机制对照同参数。风险：同一数据集体系上的多次探索仍可能累积选择偏差，内部复验不能代替从未用于选型的外层检验。
- 置信度：实现与本轮数值核验高；跨数据总体结论有限；噪声或电化学解释未得到识别。

## 复现入口

![筛选与独立确认](figures/n44_screening_confirmation.png)

图 a 保持原四个任务不变，逐个展示选型种子和新增种子的配对收益；图 b 展示六域两个新增种子对等容量 C2 的全部结果。正值才表示 C3 更好，不绘制虚构置信区间。

```powershell
python scripts/run_n44_c3.py
python scripts/finalize_n44_c3.py
```

使用已提交的 `configs/N44_C3_CONFIRMATION_LOCK.json`；原 N44 结果依赖和正式数据沿用仓库，不替换旧文件。两轮结果独立保存，选择过程可追踪。
'''
    report_path=c.ROOT/'report/n44/N44_C3_CONFIRMATION_REPORT.md';report_path.write_text(report,encoding='utf-8')
    c.jwrite(OUT/'DONE.json',{'status':'COMPLETE','entries':90,'new_fits':42,'reused':48,
        'decision':'CONFIRMED_INTERNAL' if passed else 'STOP','lock_sha256':c.sha(LOCK),
        'report_sha256':c.sha(report_path),'completed_unix':time.time(),
        'no_checkpoints_saved':not any(OUT.rglob('*.pt')),'all_artifact_and_metric_checks_passed':True})
    print(c.json.dumps({'passed':passed,'summaries':summaries,'comparisons':paired}))

if __name__=='__main__':main()
