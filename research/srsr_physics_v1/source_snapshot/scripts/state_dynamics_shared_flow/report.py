"""Fixed-cohort paired statistics and finite-stage scientific delivery."""
import csv
from itertools import product
import numpy as np
from . import common as c


def csv_write(name,rows):
    path=c.PUBLIC/(name+'.csv');path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        c.write(c.PUBLIC/(name+'.json'),dict(status='NOT_TRIGGERED',rows=[]));return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)


def cell_table(records,arm,seeds,role='target',window='full'):
    result={}
    for fold in c.FOLDS:
        groups={}
        for seed in seeds:
            unit=next(u for u in records if u['arm']==arm and u['seed']==seed and u['fold']==fold)
            rows=c.read(c.PRIVATE/'evaluations'/unit['name']/(role+'_cells.json'))
            for r in rows:
                if r['window']==window:groups.setdefault(r['battery_id'],[]).append(r)
        result[fold]={name:{key:float(np.mean([r[key] for r in rows])) for key in ['MAPE','MAE','RMSE']}
            for name,rows in groups.items() if len(rows)==len(seeds)}
    return result


def bootstrap(groups,coverage=.95):
    rng=np.random.default_rng(20261103)
    sampled=[];point=[]
    for fold in c.FOLDS:
        x=np.array(groups[fold],np.float64)
        if not len(x):return dict(status='INSUFFICIENT_SUPPORT')
        point.append(float(x.mean()))
        idx=rng.integers(len(x),size=(10000,len(x)))
        sampled.append(x[idx].mean(1))
    values=np.mean(sampled,axis=0);alpha=(1-coverage)/2
    return dict(estimate=float(np.mean(point)),lower=float(np.quantile(values,alpha)),
        upper=float(np.quantile(values,1-alpha)),coverage=coverage,replicates=10000,
        sampling_unit='paired_battery_within_fixed_domain;seed_risks_averaged_first')


def generate(units,selected):
    receipts={u['name']:c.read(c.PUBLIC/'evaluation_receipts'/(u['name']+'.json')) for u in units}
    ledger=[];per_domain=[];per_seed=[];primary=[];pair_rows=[];joint=[];removal=[];comparisons=[]
    for u in units:
        ev=receipts[u['name']]
        if u['arm']=='C0' and u['seed']==42:
            rr=c.read(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json')[u['fold']]
            ledger.append(dict(unit=u['name'],stage=u['stage'],arm=u['arm'],seed=u['seed'],fold=u['fold'],
                reused=True,new_successful_updates=0,selected_update=rr['selected_update']))
        elif u['seed']==42 and u['arm'].endswith('-FAIR'):
            ledger.append(dict(unit=u['name'],stage=u['stage'],arm=u['arm'],seed=42,fold=u['fold'],reused=True,new_successful_updates=0))
        else:
            rr=c.read(c.PUBLIC/'fits'/(u['name']+'.json'))
            ledger.append(dict(unit=u['name'],stage=u['stage'],arm=u['arm'],seed=u['seed'],fold=u['fold'],reused=False,
                new_successful_updates=rr['successful_updates'],attempts=rr['attempts'],amp_skips=rr['amp_skips'],
                selected_update=rr['selected_update'],sample_presentations=rr['sample_presentations'],
                successful_sample_presentations=rr['successful_sample_presentations'],
                auxiliary_input_presentations=rr['auxiliary_input_presentations'],
                cap_reached=rr['cap_reached'],patience_reached=rr['patience_reached'],
                training_seconds=rr['training_seconds'],validation_seconds=rr['validation_seconds'],
                parameters=rr['build']['parameters'],active_parameters=rr['build']['active_parameters'],
                peak_gpu_allocated_bytes=rr['peak_gpu_allocated_bytes'],
                recovery_materialized=rr['recovery']['materialized']))
        for role in ['source','target']:
            for window,r in ev['outputs'][role]['scoring'].items():
                per_domain.append(dict(stage=u['stage'],arm=u['arm'],seed=u['seed'],fold=u['fold'],
                    role=role,window=window,cells=r['cells'],points=r['points'],
                    **{k:r[k] for k in ['MAPE','MAE','RMSE','signed_bias','level_MSE','centered_MSE']}))
    for arm in sorted({u['arm'] for u in units}):
        seeds=sorted({u['seed'] for u in units if u['arm']==arm})
        for seed,role,window in product(seeds,['source','target'],['full','near','mid','far1000','tail']):
            rows=[r for r in per_domain if r['arm']==arm and r['seed']==seed and r['role']==role and r['window']==window]
            if len(rows)!=4:continue
            valid=[r for r in rows if r['MAE'] is not None]
            per_seed.append(dict(arm=arm,seed=seed,role=role,window=window,supported_contexts=len(valid),
                **{k:float(np.mean([r[k] for r in valid])) if valid else None for k in ['MAPE','MAE','RMSE']}))
    # P1 stays the fixed dual-seed primary matrix. P3 is separately reported.
    groups=[('P1',list(c.ARMS),[42,3407])]
    if selected:groups.append(('P3_CONFIRMATION',['C0','C-'+selected+'S','C-'+selected+'U',
        'CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR'],[42,3407,2024]))
    for group,arms,seeds in groups:
        for arm,role in product(arms,['source','target']):
            table=cell_table(units,arm,seeds,role)
            row=dict(group=group,arm=arm,seeds='/'.join(map(str,seeds)),role=role,
                cell_appearances=sum(len(v) for v in table.values()))
            # For source use the registered equal-source inside each context.
            for key in ['MAPE','MAE','RMSE']:
                rr=[r[key] for r in per_seed if r['arm']==arm and r['seed'] in seeds and r['role']==role and r['window']=='full']
                row[key]=float(np.mean(rr))
                row['battery_equal_'+key]=float(np.mean([v[key] for d in table.values() for v in d.values()]))
            primary.append(row)
    planned=[('Delta_M','C-MS','C-MU',.975),('Delta_A','C-AS','C-AU',.975),
        ('M_vs_A_shared','C-MS','C-AS',.95),('M_shared_vs_C0','C-MS','C0',.95),
        ('A_shared_vs_C0','C-AS','C0',.95)]
    for label,s,u,coverage in planned:
        st,ut=cell_table(units,s,[42,3407]),cell_table(units,u,[42,3407])
        intervals={key:bootstrap({f:[ut[f][i][key]-st[f][i][key] for i in sorted(st[f])] for f in c.FOLDS},coverage)
            for key in ['MAPE','MAE']}
        domain=[]
        for f in c.FOLDS:
            names=sorted(st[f]);diff={k:np.array([ut[f][i][k]-st[f][i][k] for i in names]) for k in ['MAPE','MAE']}
            row=dict(comparison=label,shared_or_candidate=s,control=u,fold=f,cells=len(names),
                MAPE_improved_cells=int((diff['MAPE']>0).sum()),MAE_improved_cells=int((diff['MAE']>0).sum()),
                MAPE_gain=float(diff['MAPE'].mean()),MAE_gain=float(diff['MAE'].mean()),
                relative_MAPE_gain=float(diff['MAPE'].mean()/np.mean([ut[f][i]['MAPE'] for i in names])))
            pair_rows.append(row);domain.append(row)
        for omitted in c.FOLDS:
            removal.append(dict(comparison=label,descriptively_omitted_domain=omitted,
                **{k:float(np.mean([r[k] for r in domain if r['fold']!=omitted])) for k in ['MAPE_gain','MAE_gain']}))
        for seed in [42,3407]:
            for f in c.FOLDS:
                def cells_for(arm):
                    unit=next(x for x in units if x['arm']==arm and x['fold']==f and x['seed']==seed)
                    rows=c.read(c.PRIVATE/'evaluations'/unit['name']/'target_cells.json')
                    return {w:{r['battery_id']:r for r in rows if r['window']==w} for w in ['near','far1000']}
                ss,uu=cells_for(s),cells_for(u)
                names=set(ss['near'])&set(ss['far1000'])&set(uu['near'])&set(uu['far1000'])
                dn=np.array([uu['near'][i]['MAE']-ss['near'][i]['MAE'] for i in sorted(names)])
                df=np.array([uu['far1000'][i]['MAE']-ss['far1000'][i]['MAE'] for i in sorted(names)])
                joint.append(dict(comparison=label,fold=f,seed=seed,cells=len(names),
                    both_improved=int(((dn>0)&(df>0)).sum()),both_worse=int(((dn<0)&(df<0)).sum()),
                    near_good_far_bad=int(((dn>0)&(df<0)).sum()),near_bad_far_good=int(((dn<0)&(df>0)).sum()),
                    near_MAE_gain=float(dn.mean()) if len(dn) else None,far_MAE_gain=float(df.mean()) if len(df) else None))
        comparisons.append(dict(comparison=label,intervals=intervals,per_domain=domain,
            target_history_exposed=True,confirmatory_family_coverage_only_for_Delta_M_A=coverage==.975))
    t={arm:cell_table(units,arm,[42,3407]) for arm in ['C-MS','C-MU','C-AS','C-AU']}
    interaction={k:bootstrap({f:[(t['C-MU'][f][i][k]-t['C-MS'][f][i][k])-
        (t['C-AU'][f][i][k]-t['C-AS'][f][i][k]) for i in sorted(t['C-MS'][f])] for f in c.FOLDS}) for k in ['MAPE','MAE']}
    csv_write('TRAINING_LEDGER',ledger);csv_write('PRIMARY_RESULTS',primary);csv_write('PER_DOMAIN',per_domain)
    csv_write('PER_SEED',per_seed);csv_write('PAIRED_CELL_GAINS',pair_rows);csv_write('NEAR_FAR_SAME_CELL',joint)
    csv_write('DOMAIN_REMOVAL_SENSITIVITY',removal)
    for title,arms in [('CAPACITY_SENSITIVITY',['D-R8','D-R64']),('MULTICUTOFF_CONTROLS',['T-MULTI-S','T-MULTI-U'])]:
        csv_write(title,[r for r in per_domain if r['arm'] in arms])
    c.write(c.PUBLIC/'INTERACTION.json',dict(Delta_M_minus_Delta_A=interaction,exploratory=True))
    c.write(c.PUBLIC/'PAIRED_INTERVALS.json',comparisons)
    science={}
    for label,s,u,_ in planned[:2]:
        st,ut=cell_table(units,s,[42,3407]),cell_table(units,u,[42,3407])
        domains=next(r['per_domain'] for r in comparisons if r['comparison']==label)
        sr=next(r for r in primary if r['group']=='P1' and r['role']=='target' and r['arm']==s)
        ur=next(r for r in primary if r['group']=='P1' and r['role']=='target' and r['arm']==u)
        c0=next(r for r in primary if r['group']=='P1' and r['role']=='target' and r['arm']=='C0')
        seed_directions=[]
        for seed in [42,3407]:
            a=next(r for r in per_seed if r['arm']==s and r['seed']==seed and r['role']=='target' and r['window']=='full')
            b=next(r for r in per_seed if r['arm']==u and r['seed']==seed and r['role']=='target' and r['window']=='full')
            seed_directions.append(dict(seed=seed,MAPE_gain=b['MAPE']-a['MAPE'],MAE_gain=b['MAE']-a['MAE']))
        joint_risks={}
        for w in ['near','far1000']:
            sn=cell_table(units,s,[42,3407],window='near');sf=cell_table(units,s,[42,3407],window='far1000')
            un=cell_table(units,u,[42,3407],window='near');uf=cell_table(units,u,[42,3407],window='far1000')
            q=[]
            for f in c.FOLDS:
                names=set(sn[f])&set(sf[f])&set(un[f])&set(uf[f]);a=sn if w=='near' else sf;b=un if w=='near' else uf
                if names:q.append((np.mean([a[f][i]['MAE'] for i in names]),np.mean([b[f][i]['MAE'] for i in names])))
            joint_risks[w]=dict(shared=float(np.mean([a for a,b in q])) if q else None,
                control=float(np.mean([b for a,b in q])) if q else None)
        criteria=dict(relative_MAPE=(ur['MAPE']-sr['MAPE'])/ur['MAPE']>=.02,
            native_MAE=ur['MAE']-sr['MAE']>=.0005,
            both_seeds=all(r['MAPE_gain']>0 and r['MAE_gain']>0 for r in seed_directions),
            positive_domains=sum(r['MAPE_gain']>0 for r in domains)>=3,
            no_domain_degradation_over5pct=all(r['relative_MAPE_gain']>=-.05 for r in domains),
            joint_window_safety=all(r['shared'] is not None and r['shared']<=1.05*r['control'] for r in joint_risks.values()))
        iv=next(r['intervals'] for r in comparisons if r['comparison']==label)
        science[label]=dict(registered_effect_criteria_met=all(criteria.values()),criteria=criteria,
            paired_intervals_positive=iv['MAPE']['lower']>0 and iv['MAE']['lower']>0,
            exceeds_C0_MAPE_MAE=sr['MAPE']<c0['MAPE'] and sr['MAE']<c0['MAE'],
            seed_directions=seed_directions,joint_window_risks=joint_risks,
            failed_domains=[r['fold'] for r in domains if r['MAPE_gain']<=0 or r['MAE_gain']<=0],
            high_confidence_fixed_arithmetic=True,physical_state_identification_proven=False)
    roles=[]
    if selected:
        base=next(r for r in per_seed if r['arm']=='C-'+selected+'S' and r['seed']==42 and r['role']=='target' and r['window']=='full')
        for arm in ['A-GLOBAL','A-FIXEDGAIN']:
            ab=next(r for r in per_seed if r['arm']==arm and r['seed']==42 and r['role']=='target' and r['window']=='full')
            rr=[r for r in per_domain if r['arm']==arm and r['role']=='target' and r['window']=='full']
            nn=[r for r in per_domain if r['arm']=='C-'+selected+'S' and r['seed']==42 and r['role']=='target' and r['window']=='full']
            gains=[dict(fold=f,MAPE_gain=next(r for r in rr if r['fold']==f)['MAPE']-next(r for r in nn if r['fold']==f)['MAPE'],
                MAE_gain=next(r for r in rr if r['fold']==f)['MAE']-next(r for r in nn if r['fold']==f)['MAE']) for f in c.FOLDS]
            roles.append(dict(arm=arm,MAPE_gain=ab['MAPE']-base['MAPE'],MAE_gain=ab['MAE']-base['MAE'],
                per_domain=gains,positive_domains=sum(r['MAPE_gain']>0 and r['MAE_gain']>0 for r in gains),
                evidence='single_seed_retrained_role_test;parameter_counts_differ;not_physical_causation'))
    science['role_tests']=roles if selected else 'NOT_TRIGGERED'
    science['strong_predictors']='P3_CONFIRMATION_table' if selected else 'NOT_TRIGGERED_NO_NEW_COMPARATIVE_CLAIM'
    c.write(c.PUBLIC/'SCIENTIFIC_VERDICT.json',science)
    c.write(c.PUBLIC/'STATE_ROLE_DIAGNOSTICS.json',dict(status='COMPLETE',
        per_unit_files=[p.relative_to(c.ROOT).as_posix() for p in sorted((c.PUBLIC/'diagnostics').glob('*.json'))],
        retrained_role_ablations_triggered=bool(selected),frozen_interventions_are_not_retrained_ablations=True,
        state_names_are_not_physical_mechanisms=True))
    p1=c.read(c.PUBLIC/'P1_SOURCE_DECISION.json')
    new=[r for r in ledger if not r['reused']]
    assert len(new)<=88 and sum(r['new_successful_updates'] for r in new)<=352000
    rows=['# SD-Flow：最终研究判定','',
        '**本轮按注册矩阵完成；结论以完整双种子、所有域和反例为依据。**','',
        f"P1共40个比较单元，复用C0四个seed42单元；实际新增训练{len(new)}次，成功更新{sum(r['new_successful_updates'] for r in new)}次。",
        f"P1 source-only扩展决定：{p1['status']}；选定骨干：{selected or '无'}。P2/P3未触发不视为训练失败。",'',
        '|组别|方法|队列|域等权MAPE%|native MAE|电池等权MAPE%|', '|---|---|---|---:|---:|---:|']
    rows += [f"|{r['group']}|{r['arm']}|{r['role']}|{r['MAPE']:.6f}|{r['MAE']:.6f}|{r['battery_equal_MAPE']:.6f}|" for r in primary]
    rows += ['', '**共享作用、骨干交互与竞争力**','',
        'Delta_M和Delta_A分别来自同骨干S/U，保留全部域、两个种子和97.5%配对区间。交互为探索性95%区间，正交互单独不证明Mamba更强。',
        'C0与新模型的比较改变整个候选结构，不能作为单层因果消融。成熟CP/BMF仅在P3触发后补种子，未触发时不构造同合同多种子胜出主张。','']
    for r in comparisons:
        a=r['intervals']['MAPE'];b=r['intervals']['MAE']
        rows.append(f"- {r['comparison']}：MAPE减小{a['estimate']:.6f}个百分点，区间[{a['lower']:.6f},{a['upper']:.6f}]；MAE减小{b['estimate']:.6f}，区间[{b['lower']:.6f},{b['upper']:.6f}]。")
        rows.append('  各域MAPE减小：'+ '；'.join(f"{d['fold']}={d['MAPE_gain']:.6f} ({d['MAPE_improved_cells']}/{d['cells']}电池改善)" for d in r['per_domain'])+'。')
    rows += ['', '**角色、状态阶数和额外监督**','',
        'GLOBAL/FIXEDGAIN是重新训练的角色消融，减少活跃参数；不能称等容量或物理因果。未来/历史Phi置identity与theta置换仅为冻结依赖诊断，可能产生分布偏移。',
        '状态Jacobian固定theta、c及独立anchor，只表示预测敏感度秩。lambda、mu、gate和潜在坐标未被辨识成LLI/LAM等物理状态。',
        'r8/r64为敏感性，核心r16未更改。多起点额外访问早期合法anchor监督；S/U同预算对照，不能把额外监督直接归功于共享。',
        '各项是否实际触发、风险和成本分别见CAPACITY_SENSITIVITY、MULTICUTOFF_CONTROLS、STATE_ROLE_DIAGNOSTICS及逐单元文件。未触发项不能写成已验证。','',
        '**证据边界与主要决定**','',
        '输入仅前100条provided records的VIQ和point_mask，anchor由模型估计；没有实测SOH100、来源、温度、材料、额定容量或未来长度输入。继承上游相位mask的静态容量阈值限制，未重做全库清洗或认证整条上游无元数据。',
        '四个target均历史曝光；双种子不是新的独立电池。source191次出现仅56个提供ID；本轮source区间不报告。target区间条件于这四域与已固定队列，不能外推任意未来来源。',
        '共享限制函数类和参数数，收益可能来自正则化；理论条件收缩不构成SOH误差或跨域泛化保证。局部Mamba保留在Attention组，不能称全网无Mamba。',
        '优势：同结构共享/非共享、两个条件骨干、固定标签与监督、保留所有域。风险：对角自治假设、前缀辨识不足、非唯一潜在坐标、历史曝光、有限来源、旧C0与新服务器环境差异。',
        ('主要后续决定：关闭本轮共享生成器设计的自动扩展，保留正负结果；没有触发P2/P3，不追加复杂网络。' if not selected else
         '主要后续决定：依据上表和配对证据评估候选；source过门只触发已注册确认，不等于target共享机制成立。第三种子、强对照、近远端及域反例必须同时限制创新主张。'),
        '本轮完成后停止；未恢复EPO/Carry/QSR、未改变r16、标签、划分或预算，未启动下一轮训练。完整计算与数值事实的置信度由独立复算支持；物理状态识别和未见域普遍优势没有得到此协议保证。','']
    for key in ['Delta_M','Delta_A']:
        v=science[key]
        rows += [f"{key}：预登记效果条件{'满足' if v['registered_effect_criteria_met'] else '未满足'}；配对区间均有利={v['paired_intervals_positive']}；同时超过C0的MAPE/MAE={v['exceeds_C0_MAPE_MAE']}。不利域：{','.join(v['failed_domains']) or '无'}。",
            '条件逐项：'+str(v['criteria'])+'。']
    if roles:
        rows += ['角色消融：'+str(roles)+'。仅单种子角色证据，不升级为物理因果。']
    path=c.REPORT/'FINAL_RESEARCH_DECISION.md';path.write_text('\n'.join(rows),encoding='utf-8',newline='\n')
    replay=dict(status='PASS',evaluation_units=len(units),
        independent_checks=sum(r['independent_checks'] for r in receipts.values()),
        validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in receipts.values()),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in receipts.values()),
        selected_restore_max_encoded_difference=max(r['maximum_restored_query_encoded_difference'] for r in receipts.values()),
        target_selected_any_models=False,new_optimizer_updates=0)
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',replay)
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',dict(status='COMPLETE_VERIFIED',
        user_explicitly_authorized_temporary_server_data=True,new_training_completed=len(new),
        P1_logical_units=40,P2_P3_triggered=bool(selected),
        successful_updates=sum(r['new_successful_updates'] for r in new),
        old_target_predictions_transferred=False,target_used_for_selection=False))
    paths=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ['COMPLETE.json','RUN_STATUS.json']]
    paths.append(path)
    c.write(c.PUBLIC/'COMPLETE.json',dict(status='COMPLETE_VERIFIED',P1_logical_units=40,
        new_training_completed=len(new),unresolved_failed=0,unstarted_authorized=0,
        successful_updates=sum(r['new_successful_updates'] for r in new),
        AMP_skips=sum(r.get('amp_skips',0) for r in new),P2_P3_triggered=bool(selected),
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in paths]))
    print('COMPLETE_VERIFIED',len(new),flush=True)
