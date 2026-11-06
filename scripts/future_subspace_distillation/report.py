"""Preregistered four-arm scoring and source-transfer contrasts."""
import csv
from itertools import product
import numpy as np
from . import common as c
from .evaluate import verify_analysis_lock,verify_source_replay_seal
from scripts.common_flow_state_encoder_factorial import report as shared

ARMS=c.ARMS
SEEDS=(3407,2024)
GROUPS={'MATCHED_TWO':SEEDS,'SEED3407':(3407,),'SEED2024':(2024,)}
WINDOWS=shared.WINDOWS
METRICS=shared.METRICS
CONTRASTS={'SUB_VS_ISO':('FSD-SUB','FSD-ISO'),'SUB_VS_CAP':('FSD-SUB','FSD-CAP'),
    'SUB_VS_PM16':('FSD-SUB','PM16'),'ISO_VS_CAP':('FSD-ISO','FSD-CAP'),'SUB_VS_AQ':('FSD-SUB','PA16-QUERY')}


def csv_write(name,rows):
    assert rows
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


class Tables:
    def __init__(self,units):
        self.units={(u['arm'],u['seed'],u['fold']):u for u in units}
        assert set(self.units)==set(product(ARMS,SEEDS,c.FOLDS)) and len(self.units)==40
        self.cache={}

    def cells(self,arm,seeds,role='target',window='full'):
        result={}
        for fold in c.FOLDS:
            runs=[]
            for seed in seeds:
                unit=self.units[(arm,seed,fold)];key=(unit['name'],role)
                if key not in self.cache:self.cache[key]=c.read(c.PRIVATE/'evaluations'/unit['name']/(role+'_cells.json'))
                selected=[r for r in self.cache[key] if r['window']==window]
                run={r['battery_id']:r for r in selected};assert len(run)==len(selected);runs.append(run)
            assert all(set(r)==set(runs[0]) for r in runs)
            result[fold]={}
            for name in sorted(runs[0]):
                assert len({r[name]['points'] for r in runs})==1
                assert len({r[name]['domain'] for r in runs})==1
                result[fold][name]=dict(points=runs[0][name]['points'],domain=runs[0][name]['domain'],
                    **{metric:shared.mean([r[name][metric] for r in runs]) for metric in METRICS})
        return result


def matched_intervals(table):
    target={a:table.cells(a,SEEDS) for a in ARMS}
    for arm in ARMS:shared.assert_matched(target[ARMS[0]],target[arm])
    rng=np.random.default_rng(20261106);means=[];replicates=[]
    for fold in c.FOLDS:
        names=sorted(target[ARMS[0]][fold]);n=len(names)
        values=np.asarray([[[target[a][fold][name][m] for m in ('MAPE','MAE','RMSE')] for a in ARMS] for name in names])
        index=rng.integers(n,size=(10000,n));samples=np.empty((10000,len(ARMS),3))
        for arm in range(len(ARMS)):
            for m in range(3):samples[:,arm,m]=values[:,arm,m][index].mean(1)
        means.append(values.mean(0));replicates.append(samples)
    mean=np.mean(means,axis=0);draws=np.mean(replicates,axis=0);result={}
    for name,(candidate,control) in CONTRASTS.items():
        x,y=ARMS.index(candidate),ARMS.index(control);result[name]={}
        for m,metric in enumerate(('MAPE','MAE','RMSE')):
            interval=np.quantile(draws[:,y,m]-draws[:,x,m],[.025,.975])
            result[name][metric]=dict(estimate=float(mean[y,m]-mean[x,m]),lower=float(interval[0]),upper=float(interval[1]),
                coverage=.95,replicates=10000,bootstrap_seed=20261106,all_five_arms_share_draws=True,
                primary=name=='SUB_VS_ISO' and metric=='MAPE',
                sampling_unit='provided_battery_within_fixed_domain_after_seed_risk_average',
                full_training_randomness_or_new_domain_coverage=False)
    return result


def generate():
    c.verify_lock();verify_analysis_lock();verify_source_replay_seal()
    units=c.units();table=Tables(units);ledger=[];cost=[];domain=[];source_details=[];receipts={}
    bindings=c.read(c.PRIVATE/'REUSE_BINDINGS.json')
    for u in units:
        name=u['name'];r=c.read(c.PUBLIC/'evaluation_receipts'/(name+'.json'));receipts[name]=r
        assert r['status']=='COMPLETE' and r['unit']==u and not r['target_used_for_selection']
        fitpath=c.PUBLIC/'fits'/(name+'.json') if u['action']=='new_train' else bindings[name]['fit_receipt_path']
        fit=c.read(fitpath);init=c.verify_lock()['initializations'][u['arm']+'/'+str(u['seed'])]
        assert fit['build']['initial_state_sha256']==init['initial_state_sha256']
        common=dict(unit=name,arm=u['arm'],fold=u['fold'],seed=u['seed'],reused=u['action']=='reuse')
        ledger.append(dict(common,new_successful_updates=fit['successful_updates'] if u['action']=='new_train' else 0,
            original_successful_updates=fit['successful_updates'],selected_update=fit['selected_update'],attempts=fit['attempts'],
            amp_skips=fit['amp_skips'],recovery_materializations=fit['recovery']['materialized'],parameters=fit['build']['parameters'],
            initial_state_sha256=init['initial_state_sha256'],fit_receipt_sha256=c.sha(fitpath),
            source_selected_point_MAPE=fit['source_validation']['full']['point_MAPE']))
        row=dict(common,parameters=fit['build']['parameters'],successful_updates=fit['successful_updates'],
            selected_update=fit['selected_update'],attempts=fit['attempts'],amp_skips=fit['amp_skips'],
            sample_presentations=fit['sample_presentations'],
            successful_sample_presentations=fit['successful_sample_presentations'],
            auxiliary_input_presentations=fit['auxiliary_input_presentations'],
            mean_main_batteries_per_successful_update=fit['successful_sample_presentations']/fit['successful_updates'],
            recovery_materializations=fit['recovery']['materialized'],training_seconds=fit['training_seconds'],
            validation_seconds=fit['validation_seconds'],shared_training_seconds_per_update=fit['training_seconds']/fit['successful_updates'],
            cuda_event_seconds=fit.get('cuda_event_seconds'),cuda_event_scope=fit.get('cuda_event_scope'),
            peak_gpu_allocated_bytes=fit.get('peak_gpu_allocated_bytes'),peak_gpu_reserved_bytes=fit.get('peak_gpu_reserved_bytes'),
            exclusive_speed_or_equal_FLOPs_claim=False)
        if u['action']=='new_train':
            main_slots=100*fit['sample_presentations']
            aux_slots=sum(int(k)*v['samples'] for k,v in fit['per_cutoff_supervision'].items())
            row.update(main_prefix_record_slots=main_slots,auxiliary_prefix_record_slots=aux_slots,
                mean_effective_prefix_record_slots_per_successful_update=(main_slots+aux_slots)/fit['successful_updates'],
                padded_frontend_record_slots=100*(fit['sample_presentations']+fit['auxiliary_input_presentations']),
                data_volume_definition='provided-record slots;legal points vary with inherited mask;main/aux share transferred input tensors')
            row.update({k:fit[k] for k in ('training_main_forward_microbatches','training_auxiliary_forward_microbatches',
                'main_future_label_presentations','main_anchor_label_presentations','auxiliary_future_label_presentations','auxiliary_anchor_label_presentations')})
            events=c.read(c.PRIVATE/'WORKER_EVENTS_source.json');starts={x['pid']:x for x in events if x['event']=='START' and x['unit']==name};exits=[x for x in events if x['event']=='EXIT' and x['unit']==name]
            assert set(starts)=={x['pid'] for x in exits}
            row.update(source_worker_dispatches=len(starts),failed_source_dispatches=sum(not x['receipt_COMPLETE'] for x in exits),
                source_dispatch_wall_seconds=sum(x['unix']-starts[x['pid']]['unix'] for x in exits),
                uncheckpointed_failure_compute_may_not_be_in_fit_seconds=True)
        cost.append(row)
        for role,block in r['outputs'].items():
            assert c.sha(c.PRIVATE/'evaluations'/name/(role+'.npz'))==block['archive_sha256']
            for window,score in block['scoring'].items():
                domain.append(dict(arm=u['arm'],fold=u['fold'],seed=u['seed'],role=role,window=window,
                    cells=score['cells'],points=score['points'],point_MAPE=score['point_MAPE'],**{m:score[m] for m in METRICS}))
                if role=='source':source_details.extend(dict(arm=u['arm'],context=u['fold'],seed=u['seed'],window=window,source_domain=d,**v) for d,v in score['sources'].items())
    per_seed=[]
    for arm,seed,role,window in product(ARMS,SEEDS,('source','target'),WINDOWS):
        rows=[r for r in domain if (r['arm'],r['seed'],r['role'],r['window'])==(arm,seed,role,window)];assert len(rows)==4
        per_seed.append(dict(arm=arm,seed=seed,role=role,window=window,**{m:shared.mean([r[m] for r in rows]) for m in METRICS}))
    primary=[];windows=[];contrasts=[];joint=[];warnings=[];removals=[]
    for group,seeds in GROUPS.items():
        for arm,role,window in product(ARMS,('source','target'),WINDOWS):
            rows=[r for r in per_seed if (r['arm'],r['role'],r['window'])==(arm,role,window) and r['seed'] in seeds]
            cells=table.cells(arm,seeds,role,window)
            row=dict(group=group,arm=arm,role=role,window=window,cell_appearances=sum(len(v) for v in cells.values()),
                **{m:shared.mean([r[m] for r in rows]) for m in METRICS},
                **{'battery_equal_'+m:shared.mean([r[m] for v in cells.values() for r in v.values()]) for m in ('MAPE','MAE','RMSE')})
            windows.append(row)
            if window=='full':primary.append(row)
        for name,(candidate,control) in CONTRASTS.items():
            for role,window in product(('source','target'),WINDOWS):
                for row in shared.differences(table,candidate,control,seeds,role=role,window=window):
                    contrasts.append(dict(comparison=name,group=group,role=role,window=window,**row))
            for row in shared.joint_windows(table,candidate,control,seeds):
                joint.append(dict(comparison=name,group=group,**row))
                for window,m in product(('near','far1000'),('MAPE','MAE','RMSE')):
                    warnings.append(dict(comparison=name,group=group,fold=row['fold'],window=window,metric=m,cells=row['cells'],
                        points=row[window+'_points'],control=row[window+'_control_'+m],candidate=row[window+'_candidate_'+m],
                        absolute_increase=row[window+'_'+m+'_absolute_increase'],relative_degradation=row[window+'_'+m+'_relative_degradation'],
                        over5pct_warning=row[window+'_'+m+'_over5pct_warning']))
            full=[r for r in contrasts if (r['comparison'],r['group'],r['role'],r['window'])==(name,group,'target','full')]
            for omitted in c.FOLDS:
                remaining=[r for r in full if r['fold']!=omitted]
                removals.append(dict(comparison=name,group=group,descriptively_omitted_domain=omitted,
                    **{'gain_'+m:shared.mean([r[m+'_gain'] for r in remaining]) for m in ('MAPE','MAE','RMSE')}))
    assert sum(len(v) for v in table.cells('FSD-SUB',SEEDS).values())==337
    intervals=matched_intervals(table)
    diagnostics=[];gradients=[];predictability=[];strata=[];fusion=[];val_completion=[];val_spectrum=[]
    seen_folds=set()
    for u in units:
        if u['action']!='new_train':continue
        value=c.read(c.PUBLIC/'fsd_usage'/(u['name']+'.json'))
        common=dict(unit=u['name'],arm=u['arm'],fold=u['fold'],seed=u['seed'])
        diagnostics.append(dict(common,source_cells=value['source_cells'],
            fusion_global_ratio_mean=value['usage']['fusion_global_ratio']['mean'],
            fusion_global_ratio_median=value['usage']['fusion_global_ratio']['p50'],
            fusion_global_ratio_p95=value['usage']['fusion_global_ratio']['p95']))
        fit=c.read(c.PUBLIC/'fits'/(u['name']+'.json'))
        gradients.extend(dict(common,**r) for r in fit['bridge_gradient_diagnostics'])
        predictability.extend(dict(common,**r) for r in value['student_code_predictability'])
        strata.extend(dict(common,**r) for r in value['support_strata'])
        original=value['interventions']['ORIGINAL']['scoring'];off=value['interventions']['FUSION_ZERO']['scoring']
        for w in WINDOWS:
            fusion.append(dict(common,window=w,cells=original[w]['cells'],points=original[w]['points'],
                **{m+'_with_fusion':original[w][m] for m in METRICS},
                **{m+'_without_fusion':off[w][m] for m in METRICS},
                **{m+'_off_minus_original':off[w][m]-original[w][m] if off[w][m] is not None else None for m in METRICS}))
        if u['fold'] not in seen_folds:
            seen_folds.add(u['fold']);td=value['teacher_validation_diagnostic']
            val_completion.extend(dict(fold=u['fold'],role='source_validation_after_all_selections',**r) for r in td['completion'])
            for k in ('C_eigenvalues','C_trace','C_effective_rank','C_anisotropy','masked_C_anisotropy','C_trace_reduction_after_masking'):
                val_spectrum.append(dict(fold=u['fold'],statistic=k,**td[k]))
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_SEED',per_seed),('PER_DOMAIN',domain),('WINDOW_RESULTS',windows),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PAIRED_CELL_GAINS',contrasts),('NEAR_FAR_SAME_CELL',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('DOMAIN_REMOVAL_SENSITIVITY',removals),('COMPUTE_LEDGER',ledger),('COST',cost),
        ('FUSION_USAGE',diagnostics),('BRIDGE_GRADIENT_DIAGNOSTICS',gradients),
        ('STUDENT_CODE_PREDICTABILITY',predictability),('STUDENT_CODE_SUPPORT_STRATA',strata),
        ('FUSION_INTERVENTION',fusion),('TEACHER_VALIDATION_MASKED_COMPLETION',val_completion),('TEACHER_VALIDATION_SUPPORT_SPECTRUM',val_spectrum)]:csv_write(name,rows)
    c.write(c.PUBLIC/'PRIMARY_COMPARISON.json',dict(primary='SUB_VS_ISO_MAPE',intervals=intervals,
        only_first_MAPE_contrast_primary=True,secondary_intervals_exploratory=True))
    write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger,predictability)
    replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=40,main_prediction_archives=80,
        independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+replays),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+replays),
        source_validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in replays),
        source_restore_maximum_encoded_difference=max((r['source_prediction_difference'] or {}).get('maximum_encoded_difference',0.) for r in replays),optimizer_updates=0))
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=24,reused_units=16,evaluation_units=40,
        new_successful_updates=sum(r['new_successful_updates'] for r in ledger),failed_training=0,unstarted_training=0,
        reconstruction_AdamW_materializations=sum(r['recovery_materializations'] for r in ledger if not r['reused']),
        debug_optimizer_updates=0,diagnostic_optimizer_updates=0,target_used_for_selection=False,teacher_statistical_fits=8,teacher_em_passes=800)
    assert status['new_successful_updates']<=96000
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]+[c.REPORT/'FINAL_RESEARCH_ANSWER.md']
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,source_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('FSD_8_TEACHERS_24_STUDENTS_40_EVALUATIONS_COMPLETE_VERIFIED',flush=True)
    return intervals


def write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger,predictability):
    rows={a:next(r for r in primary if (r['group'],r['arm'],r['role'])==('MATCHED_TWO',a,'target')) for a in ARMS}
    main=intervals['SUB_VS_ISO'];pm=intervals['SUB_VS_PM16'];cap=intervals['SUB_VS_CAP']
    seeds={s:next(r for r in per_seed if (r['arm'],r['role'],r['seed'],r['window'])==('FSD-ISO','target',s,'full'))['MAPE']-
        next(r for r in per_seed if (r['arm'],r['role'],r['seed'],r['window'])==('FSD-SUB','target',s,'full'))['MAPE'] for s in SEEDS}
    domains=[r for r in contrasts if (r['comparison'],r['group'],r['role'],r['window'])==('SUB_VS_ISO','MATCHED_TWO','target','full')]
    pm_domains=[r for r in contrasts if (r['comparison'],r['group'],r['role'],r['window'])==('SUB_VS_PM16','MATCHED_TWO','target','full')]
    check=dict(relative_PM16_MAPE_improvement=(rows['PM16']['MAPE']-rows['FSD-SUB']['MAPE'])/rows['PM16']['MAPE'],
        native_MAE_improvement=rows['PM16']['MAE']-rows['FSD-SUB']['MAE'],
        primary_seed_gains={str(k):v for k,v in seeds.items()},primary_domains_positive=sum(r['MAPE_gain']>0 for r in domains),
        PM16_domains_positive=sum(r['MAPE_gain']>0 for r in pm_domains),domain_reference_comparison='SUB_vs_PM16;primary_ISO_domain_count_also_reported',
        comparison='investment_reference_not_acceptance_or_cancellation_standard',fixed_at_preregistration=True)
    check['reference_all_satisfied']=(check['relative_PM16_MAPE_improvement']>=.02 and check['native_MAE_improvement']>=.0005 and
        all(v>0 for v in seeds.values()) and check['PM16_domains_positive']>=3)
    check['SUB_over_CAP_MAPE_gain']=intervals['SUB_VS_CAP']['MAPE']['estimate']
    check['SUB_over_CAP_MAE_gain']=intervals['SUB_VS_CAP']['MAE']['estimate']
    check['SUB_over_ISO_MAE_gain']=intervals['SUB_VS_ISO']['MAE']['estimate']
    check['mechanism_candidate_evidence_sufficient']=(check['reference_all_satisfied'] and check['SUB_over_CAP_MAPE_gain']>0
        and check['SUB_over_CAP_MAE_gain']>0 and check['SUB_over_ISO_MAE_gain']>0)
    c.write(c.PUBLIC/'PREREGISTERED_INVESTMENT_REFERENCE.json',check)
    lines=['**8次统计教师拟合、24次新增学生训练、16个selected复用和40个评价单元已完成。**','',
        '主要比较是R(FSD-ISO)−R(FSD-SUB)，正值支持方向性信息监督。先对同一电池两种子风险取均值，再域内电池等权、四域等权；不进行预测集成。','',
        '|模型|target宏MAPE %|native MAE|native RMSE|电池等权MAPE %|source宏MAPE %|','|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        t=rows[a];s=next(r for r in primary if (r['group'],r['arm'],r['role'])==('MATCHED_TWO',a,'source'))
        lines.append(f"|{a}|{t['MAPE']:.6f}|{t['MAE']:.9f}|{t['RMSE']:.9f}|{t['battery_equal_MAPE']:.6f}|{s['MAPE']:.6f}|")
    lines+=['','|比较：control−candidate|MAPE差 pp|条件95%区间|MAE差|RMSE差|','|---|---:|---|---:|---:|']
    for name,v in intervals.items():
        x=v['MAPE'];lines.append(f"|{name}|{x['estimate']:+.6f}|[{x['lower']:+.6f},{x['upper']:+.6f}]|{v['MAE']['estimate']:+.9f}|{v['RMSE']['estimate']:+.9f}|")
    lines+=['','固定域内配对电池bootstrap10000次、seed20261106、五臂共享抽样。同电池两种子先平均，不把种子当独立电池。区间条件于已经拟合的两个种子和反复曝光的四个域；不覆盖训练随机性、历史搜索或新域。主比较仅SUB对ISO的MAPE，其余区间为探索性。','',
        '|角色|seed|PM16|A-Q|FSD-CAP|FSD-ISO|FSD-SUB|','|---|---:|---:|---:|---:|---:|---:|']
    for role,seed in product(('source','target'),SEEDS):
        values=[next(r for r in per_seed if (r['arm'],r['role'],r['seed'],r['window'])==(a,role,seed,'full')) for a in ARMS]
        lines.append('|'+role+'|'+str(seed)+'|'+'|'.join(f"{r['MAPE']:.6f}" for r in values)+'|')
    lines+=['','|比较|域|电池|MAPE差 pp|MAE差|改善电池比例|','|---|---|---:|---:|---:|---:|']
    for r in contrasts:
        if (r['group'],r['role'],r['window'])==('MATCHED_TWO','target','full'):
            lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['MAPE_gain']:+.6f}|{r['MAE_gain']:+.9f}|{r['MAPE_improved_cells']}/{r['cells']}|")
    lines+=['','|比较|域|近远共同电池|近端MAE差|远端MAE差|近好远差|近差远好|','|---|---|---:|---:|---:|---:|---:|']
    for r in joint:
        if r['group']=='MATCHED_TWO':lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['near_MAE_gain']:+.9f}|{r['far_MAE_gain']:+.9f}|{r['near_good_far_bad']}|{r['near_bad_far_good']}|")
    lines+=['','**教师支持机制。** C=I−(I+B_OᵀB_O/σ²)⁻¹在工作模型中精确反映单位先验的方差减少。数学测试已验证半正定、零空间、正交规范、增加观测的协方差单调性。其实际作用量见TEACHER_SUPPORT_SPECTRUM及遮点诊断，不能将这个代数事实当学生机制增益或真实电池置信度。',
        '**未来代码的早期可预测性。** STUDENT_CODE_PREDICTABILITY逐cutoff、种子、折和源域比较学生代码与教师posterior以及零代码控制。教师使用合法source未来标签；学生仅用前缀VIQ。重建好不意味着能够从早期预测；加权回归目标也不必等于未加权条件均值。','',
        '|臂|K|source context单元|ISO误差均值|零代码ISO误差|SUB误差均值|零代码SUB误差|','|---|---:|---:|---:|---:|---:|---:|']
    for a,k in product(c.NEW_ARMS,(40,60,80,100)):
        selected=[r for r in predictability if (r['arm'],r['cutoff'],r['source_domain'])==(a,k,'ALL')]
        lines.append(f"|{a}|{k}|{len(selected)}|{shared.mean([r['ISO_student_error'] for r in selected]):.6f}|{shared.mean([r['ISO_prior_zero_error'] for r in selected]):.6f}|{shared.mean([r['SUB_student_error'] for r in selected]):.6f}|{shared.mean([r['SUB_prior_zero_error'] for r in selected]):.6f}|")
    lines+=['','上述均值是源验证context描述；同电池可能在不同LODO源context出现，不视作额外独立电池。','',
        '**代码进入预测路径。** 融合范数与真实首两步/每100步梯度保存在FUSION_USAGE和BRIDGE_GRADIENT_DIAGNOSTICS。零初始化时CAP上游主任务梯度为0是预期；ISO/SUB首步可由蒸馏得到代码梯度。非零融合与冻结fusion-zero敏感性需要一起看。固定selected关闭融合不是重新训练CAP，也不能用它证明物理因果。',
        '**剩余代价。** 保留337块电池主队列、288块同电池近远交集、所有六窗口、每域每种子、水平/去均值残余分量、逐电池比例、四次描述性删域；DOMAIN_WINDOW_RISKS单列同电池近远超过5%的代价，不改变主队列或路由。',
        '**研究决定。** '+('投入参考及同容量机制控制均提供正向证据，当前配置可作为进一步研究候选，仍需审查来源与时距代价及近邻方法。' if check['mechanism_candidate_evidence_sufficient'] else '投入参考或同容量机制证据未全部满足，当前配置不直接替换PM16或自动扩展训练。真实正负效应保留，不能把未过幅度门槛的正向变化归零。'),
        f"SUB对ISO主均值{main['MAPE']['estimate']:+.6f} pp，SUB对CAP {cap['MAPE']['estimate']:+.6f} pp，SUB对PM16 {pm['MAPE']['estimate']:+.6f} pp；两个种子的主增益分别{seeds[3407]:+.6f}和{seeds[2024]:+.6f} pp。",'',
        '**解释边界。** 三臂精确同容量与初值，均为105941参数；对PM16多5416参数，不能把SUB对PM16差值全部归于蒸馏。ISO/SUB trace相同不等于梯度范数或轨迹相同。教师只是重组既有128 query标签，无新数据、无未来VIQ、无teacher forcing；C不覆盖字典估计、不随机缺失或跨域偏移。8维代码不是8种退化机理；provided records不冒称物理循环，mask继续继承静态容量阈值的加工限制。',
        '已有蒸馏、特权信息和masked线性因子模型均有近邻，不能写首次、物理状态辨识或Mamba不可替代。固定权重敏感性、统计教师重建和训练对照分别解释。','',
        f"计算账目：8次统计拟合、800个EM迭代；新增学生成功AdamW更新{sum(r['new_successful_updates'] for r in ledger)}，上限96000；恢复物化{sum(r['recovery_materializations'] for r in ledger if not r['reused'])}；调试和诊断优化器更新0。未增加秩、权重、第三种子、第四骨干或联合微调。",
        '私有保留教师参数/每电池code和C、完整selected/resume/optimizer/RNG、训练日志、scaler身份与逐电池预测/标签/mask。公开仅代码、配置、合成测试、聚合结果和脱敏记录。本轮结束，不自动启动下一轮。']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
