"""Validate every completed cell and apply the pre-registered decision rule."""
import argparse,csv,platform,subprocess,time
import n44_common as c


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def mean(x):return float(c.np.mean(x))


def mdtable(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['screen','confirmation'],default='screen');args=p.parse_args()
    lock=c.json.loads(c.LOCK.read_text());stage=args.stage
    for path,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/path)==h,(path,'CODE_CHANGED')
    assert c.sha(c.ROOT/'report/n44/DESIGN_AND_LITERATURE.md')==lock['literature_protocol_sha256']
    rows=read_csv(c.OUT/f'{stage.upper()}_MATRIX.csv')
    nt=4 if stage=='screen' else 6;seeds=[2024] if stage=='screen' else lock['seeds']
    assert len(rows)==nt*len(seeds)*len(c.LABELS)
    indexed={(r['task'],r['cell'],int(r['seed'])):r for r in rows};assert len(indexed)==len(rows)
    validations=[];manifest_map={};horizons=[];diagnostics=[]
    for r in rows:
        path=c.ROOT/r['manifest'];m=c.json.loads(path.read_text());run=path.parent
        assert m['status']=='COMPLETE' and m['inner_assessment_count']==1
        for file,h in m['artifact_sha256'].items():assert c.sha(run/file)==h,(path,file)
        assert m['selected_state_hash']==r['selected_state_hash']
        task=r['task'];contract=lock['source_contracts'][task]
        assert m['split_audit']==contract['split_audit'] and m['stats_sha256']==contract['stats_sha256']
        assert m['corpus_sha256']==contract['corpus_sha256']
        batteries=read_csv(run/'metrics_by_battery.csv')
        assert len(batteries)==int(r['inner_battery_count'])
        assert len({b['battery_id'] for b in batteries})==len(batteries)
        groups={}
        for b in batteries:
            assert b['dataset']==r['inner_domain']
            groups.setdefault(b['dataset'],[]).append(float(b['mape_percent']))
        calculated=mean([mean(v) for v in groups.values()])
        assert abs(calculated-float(r['inner_holdout_mape_percent']))<1e-9
        key=(task,r['cell'],int(r['seed']));manifest_map[key]=(m,path)
        for h in ('h1_100','h101_500','h501_plus','h1001_plus'):
            values=[float(b[h+'_mape_percent']) for b in batteries if b.get(h+'_mape_percent','')!='']
            horizons.append({'cell':r['cell'],'task':task,'inner_domain':r['inner_domain'],'seed':int(r['seed']),
                'horizon':h,'batteries_with_support':len(values),'mape_percent':mean(values) if values else None})
        if r['cell'] not in ('C0','C1'):
            assert int(r['total_params'])==1005284
            assert int(r['active_params'])==int(r['nonzero_gradient_params'])==888416
            assert m['lock_sha256']==c.sha(c.LOCK)
            diagnostic=c.json.loads((run/'selected_attention_diagnostics.json').read_text())
            assert not diagnostic['used_for_selection']
            for d in diagnostic['statistics']:
                diagnostics.append(dict(d,cell=r['cell'],task=task,seed=int(r['seed'])))
        validations.append({'cell':r['cell'],'task':task,'seed':int(r['seed']),
            'artifact_hashes_valid':True,'metric_recomputed_from_battery_rows':calculated,
            'source_contract_unchanged':True,'inner_assessment_count':1})
    for (task,cell,seed),(m,path) in manifest_map.items():
        baseline,bpath=manifest_map[(task,'C0',seed)]
        assert m['base_initial_hash']==baseline['base_initial_hash']
        assert m['shared_encoder_history_hash']==baseline['shared_encoder_history_hash']
        aa=read_csv(path.parent/'training_order_hashes.csv');bb=read_csv(bpath.parent/'training_order_hashes.csv')
        assert len(aa)>0 and len(bb)>0
        for a,b in zip(aa,bb):
            assert a['source_order_sha256']==b['source_order_sha256'] and a['sample_count']==b['sample_count']
        ab=read_csv(path.parent/'metrics_by_battery.csv');ba=read_csv(bpath.parent/'metrics_by_battery.csv')
        assert [(x['battery_id'],x['valid_points']) for x in ab]==[(x['battery_id'],x['valid_points']) for x in ba]
    summaries=[];domain_rows=[]
    for cell,label in c.LABELS.items():
        rr=[r for r in rows if r['cell']==cell];vals=[float(r['inner_holdout_mape_percent']) for r in rr]
        seedmeans=[mean([float(r['inner_holdout_mape_percent']) for r in rr if int(r['seed'])==s]) for s in seeds]
        summaries.append({'cell':cell,'label':label,'mean_mape_percent':mean(vals),
            'seed_macro_std':float(c.np.std(seedmeans,ddof=1)) if len(seeds)>1 else None,
            'mean_gain_vs_sadt_pp':mean([float(indexed[(r['task'],'C0',int(r['seed']))]['inner_holdout_mape_percent'])-float(r['inner_holdout_mape_percent']) for r in rr]),
            'total_params':int(rr[0]['total_params']),'active_params':int(rr[0]['active_params']),
            'mean_epochs_ran':mean([int(r['epochs_ran']) for r in rr]),
            'recorded_mean_run_seconds':mean([float(r['wall_time_seconds']) for r in rr]),
            'new_fits':sum(r['result_reused']=='False' for r in rr)})
        for task in lock['tasks'][:nt]:
            name=c.taskname(task);rv=[float(indexed[(name,cell,s)]['inner_holdout_mape_percent']) for s in seeds]
            bv=[float(indexed[(name,'C0',s)]['inner_holdout_mape_percent']) for s in seeds]
            domain_rows.append({'cell':cell,'task':name,'inner_domain':task['inner_holdout'],
                'mape_percent':mean(rv),'std_across_seeds':float(c.np.std(rv,ddof=1)) if len(seeds)>1 else None,
                'gain_vs_sadt_pp':mean(c.np.array(bv)-c.np.array(rv))})
    comparisons=[]
    pairs=[('C5',x) for x in lock['gate']['comparators']]+[('C4','C2'),('C3','C2'),('C4','C3')]
    for candidate,control in pairs:
        gains=[];seed_gains={s:[] for s in seeds};domain_gains=[]
        for task in lock['tasks'][:nt]:
            name=c.taskname(task);local=[]
            for s in seeds:
                gain=float(indexed[(name,control,s)]['inner_holdout_mape_percent'])-float(indexed[(name,candidate,s)]['inner_holdout_mape_percent'])
                gains.append(gain);local.append(gain);seed_gains[s].append(gain)
            domain_gains.append(mean(local))
        positive=sum(x>0 for x in domain_gains);worst_harm=max(0.,-min(domain_gains))
        passed=mean(gains)>=.03 and positive>=(3 if stage=='screen' else 4) and worst_harm<=.20
        if stage=='confirmation':passed=passed and sum(mean(x)>0 for x in seed_gains.values())>=2
        comparisons.append({'candidate':candidate,'control':control,'mean_paired_gain_pp':mean(gains),
            'positive_domains':positive,'domains':nt,'positive_seed_macros':sum(mean(x)>0 for x in seed_gains.values()),
            'worst_domain_harm_pp':worst_harm,'gate_passed':bool(passed),'used_in_promotion':candidate=='C5'})
    promote=all(x['gate_passed'] for x in comparisons if x['used_in_promotion'])
    c.jwrite(c.OUT/f'{stage.upper()}_DECISION.json',{'stage':stage,'candidate':'C5','promote':promote,
        'lock_sha256':c.sha(c.LOCK),'comparisons':comparisons,'decision':'PROMOTE' if promote else 'STOP_STATE_MATCHED_MECHANISM',
        'posthoc_threshold_changes':False,'scope':'source-internal validation; not outer LODO'})
    for name,records in [('SUMMARY',summaries),('BY_DOMAIN',domain_rows),('PAIRED_COMPARISONS',comparisons),
                         ('HORIZONS',horizons),('SELECTED_ATTENTION',diagnostics),('VALIDATION',validations)]:
        c.cwrite(c.OUT/f'{stage.upper()}_{name}.csv',records)
    c.jwrite(c.OUT/'ENVIRONMENT.json',{'python':platform.python_version(),'platform':platform.platform(),
        'torch':c.torch.__version__,'numpy':c.np.__version__,'cuda':c.torch.version.cuda,
        'gpu':c.torch.cuda.get_device_name(),'cpu_threads_per_training_process':4})
    domain_index={(x['cell'],x['inner_domain']):x for x in domain_rows}
    domains=[x['inner_holdout'] for x in lock['tasks'][:nt]]
    table=mdtable(['Cell','MAPE %','相对 SADT 改善 pp','总参数 / 有梯度参数','平均训练秒'],[
        [r['cell']+' '+r['label'],f"{r['mean_mape_percent']:.6f}",f"{r['mean_gain_vs_sadt_pp']:+.6f}",
         f"{r['total_params']:,} / {r['active_params']:,}",f"{r['recorded_mean_run_seconds']:.2f}"] for r in summaries])
    domain_table=mdtable(['Cell']+domains,[[cell]+[f"{domain_index[(cell,d)]['mape_percent']:.6f}" for d in domains] for cell in c.LABELS])
    compare_table=mdtable(['候选 / 对照','平均改善 pp','正向域','最坏域损失 pp','通过锁定门槛'],[
        [r['candidate']+' / '+r['control'],f"{r['mean_paired_gain_pp']:+.6f}",f"{r['positive_domains']}/{nt}",
         f"{r['worst_domain_harm_pp']:.6f}",str(r['gate_passed'])] for r in comparisons])
    full=c.np.array([r['mean_mape_percent'] for r in summaries]);best=summaries[int(full.argmin())]
    claim_rows=[]
    for title,candidate,control in [('差分检索独立价值','C4','C2'),('真实状态匹配的增量','C5','C4'),('状态对应性','C5','C6')]:
        r=next(x for x in comparisons if x['candidate']==candidate and x['control']==control)
        claim_rows.append([title,f'{candidate} vs {control}',f"{r['mean_paired_gain_pp']:+.6f} pp，{r['positive_domains']}/{nt} 域正向",
                           '达到本轮筛选标准，仍需独立确认' if r['gate_passed'] else '证据不足，不成立为论文主张'])
    report=f'''# N44 实验报告：State-Matched Differential History Attention

## 1. 实际完成范围与结论

本阶段 `{stage}` 已完成 {len(rows)} 个 cell-task-seed 结果，其中新增 {sum(r['result_reused']=='False' for r in rows)} 个，其他复用经 hash 校验的旧结果；另完成一次 SADT exact reproduction。未改变 N1–N43 结果、数据、输入、K=100、锚点、loss 或评价协议。

主候选 C5 的预注册决策：**{'通过筛选，进入六域三种子确认' if promote and stage=='screen' else '确认门槛通过，后续才可规划外层 LODO' if promote else '未通过，停止状态匹配差分注意力扩展'}**。本表最低均值为 {best['cell']}：{best['mean_mape_percent']:.6f}%。最低均值不自动赋予机制解释，也不替代预注册晋级门槛。

## 2. 文献到网络的可追踪路径

详细原文来源、模块拆解、适用边界、数学定义和训练前假设见 [DESIGN_AND_LITERATURE.md](DESIGN_AND_LITERATURE.md)。主要依据是 BatteryMFormer 的循环冗余问题、Differential Transformer 的无关上下文注意力问题，以及 TimeBridge 对长期信息保留的区分。DITING 的弱信号动机提供限制条件，不是本轮效果保证。

保留 SADT 全部原路径；只在四层历史注意力旁加入等参数的检索修正。C2 加性检索、C3 非零行和差分、C4 零行和差分、C5 SOH 状态邻域参考、C6 置乱参考状态。当前所有五种结构总参数一致。

严格数学性质：零输出投影保证初始化与 SADT 一致；固定注意力图时，零行和修正抵消常量 value 偏移。两者均不证明整体输入噪声不变性、实验室噪声消除或电化学机理分离。

## 3. 逐域预测结果

所有值为原 real-SOH MAPE（%），四/六个内部域等权。不是旧单阶段 dev 或外层 LODO 结果。

{domain_table}

## 4. 参数与训练成本

{table}

正的改善值表示 MAPE 下降。C0/C1 的时间取自被复用结果记录，不是本轮同时计时；新结构的时间含训练、验证和 selected-state 诊断，不能据此声称严格硬件吞吐比。相同最大 epoch/patience 不保证实际早停 epoch 一致，逐 run 已记录。

## 5. 机制消融和负迁移

{compare_table}

晋级严格遵循训练前配置：C5 必须同时胜过 C0/C1/C2/C4/C6，平均改善至少 0.03 pp、正向域达到门槛且最坏域负迁移不超过 0.20 pp。没有选择有利域、改动阈值或根据结果重新定义主要候选。

{mdtable(['待证机制','直接消融','实测','结论'],claim_rows)}

## 6. 实现与行为证据

- `STRUCTURE_CHECK.json`：三个种子、五个新 cell，共 15 组真实 source-train 输入检查，FP32 eval 和 AMP train 初始化输出差异均为 0。
- `reproduction/C0/.../manifest.json`：SADT 首个任务 selected-state SHA256 与原结果完全一致；MAPE 为 4.154381406179%，不与其他协议 1.8273% 混淆。
- `{stage.upper()}_VALIDATION.csv`：逐 run 文件 hash、逐电池 MAPE 重算、原分割/scaler hash、初始化及训练 sample 顺序检查通过。
- `{stage.upper()}_SELECTED_ATTENTION.csv`：实际 selected state 的每层参考熵、差分幅度、修正幅度和权重范数。没有用这些统计挑选 checkpoint；注意力变化本身不说明预测机制有效。
- `{stage.upper()}_HORIZONS.csv`：按既有真实 SOH 解码和 mask 重算的 horizon 指标，保留每个窗口的有效电池数，不对空窗口填零。
- 原始指标、学习曲线、selected-state hash 和代码全部保留。按磁盘要求不保存临时神经网络/optimizer 权重，复核需要运行相同训练。

## 7. 解释、创新性和下一步

{'本轮达到的是内部验证筛选标准；不能宣称跨域机制已经证实，必须完成预定六域三种子消融。' if promote else '本轮不支持把该状态匹配注意力作为最终网络的核心创新。失败并不说明原论文无效，也不证明所有历史信息无用；它否定的是当前任务、带宽与预算下这一具体模块的稳定独立价值。'}

相减注意力和零初始化都已有相关工作；本轮任务化变化是用已观测健康状态约束参考检索，并给出加性、非零行和、无状态和错配状态控制。**实现清楚和理论恒等式不能代替实证新颖性。**

C3 为本次筛选中探索性选出的辅助候选，后续单独冻结的确认计划见 [C3_CONFIRMATION_PROTOCOL.md](C3_CONFIRMATION_PROTOCOL.md)，结果见 [N44_C3_CONFIRMATION_REPORT.md](N44_C3_CONFIRMATION_REPORT.md)。此确认不改变本节 C5 的失败判定，也没有重训或扩展 C5。

优势：原预测路径和信息条件保持、容量相同、消融可直接证伪。风险：SOH 相近不保证同退化机制；固定置换可被部分补偿；固定带宽只有一次检验；单种子/少量内部域不能支撑完整 LODO 的论文结论。

置信度：实现与结果文件核验为高；在本轮任务上的经验判断以表内结果为限；对新的目标域及物理噪声解释没有结论。{'继续锁定的多种子确认，不增添新模块。' if promote else '停止扩展该模块；不重跑六 Baseline，不通过增加门控/分支挽救负结果。后续如开启新方向，应先形成不同且可直接消融的检索假设，不能把本轮同一结构换名重跑。'}

## 8. 复现

Windows 原环境 Python：`D:/Anaconda/envs/tslib/python.exe`；版本见 `ENVIRONMENT.json`。在包含已有 BatteryLife 数据和父阶段结果的同一仓库运行：

```powershell
python scripts/check_n44_structure.py
# 配置已提供；首次建立且不存在 LOCK 时才运行 prepare_n44.py。
python scripts/run_n44.py --stage reproduction
python scripts/run_n44.py --stage screen
python scripts/finalize_n44.py --stage screen
# 仅 SCREEN_DECISION.json 中 promote=true 才允许：
python scripts/run_n44.py --stage confirmation
python scripts/finalize_n44.py --stage confirmation
```

已完成 run 会校验结果后复用。若要全新训练，应使用独立输出目录/干净工作副本，并保留原正式结果。文献公开下载缓存不推送，可通过 `capture_n44_literature.py` 重新获取；URL 与当时 hash 已保留，远端代码后续变更应另记版本。
'''
    destination=c.ROOT/'report/n44/N44_EXPERIMENT_REPORT.md';destination.write_text(report,encoding='utf-8')
    done={'status':'COMPLETE','stage':stage,'entries':len(rows),'new_fits':sum(r['result_reused']=='False' for r in rows),
        'reproduction_fits':1,'decision':'PROMOTE' if promote else 'STOP','lock_sha256':c.sha(c.LOCK),
        'completed_unix':time.time(),'validation':'all artifacts, metrics, source contracts, initializations and shared training order checked',
        'report_sha256':c.sha(destination),'outer_lodo_run':False,'no_checkpoints_saved':not any(c.OUT.rglob('*.pt'))}
    c.jwrite(c.OUT/f'{stage.upper()}_DONE.json',done)
    print(c.json.dumps({'decision':done['decision'],'summaries':summaries,'comparisons':comparisons}))


if __name__=='__main__':main()
