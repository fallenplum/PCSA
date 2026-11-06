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
CONTRASTS={'EVID_VS_SUB':('FSD-EVID','FSD-SUB'),'EVID_VS_CAP':('FSD-EVID','FSD-CAP'),
    'EVID_VS_PM16':('FSD-EVID','PM16'),'EVID_VS_ISO':('FSD-EVID','FSD-ISO'),'EVID_VS_AQ':('FSD-EVID','PA16-QUERY')}


def csv_write(name,rows):
    assert rows
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


class Tables:
    def __init__(self,units):
        self.units={(u['arm'],u['seed'],u['fold']):u for u in units}
        assert set(self.units)==set(product(ARMS,SEEDS,c.FOLDS)) and len(self.units)==48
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
                coverage=.95,replicates=10000,bootstrap_seed=20261106,all_six_arms_share_draws=True,
                primary=name=='EVID_VS_SUB' and metric=='MAPE',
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
    assert sum(len(v) for v in table.cells('FSD-EVID',SEEDS).values())==337
    intervals=matched_intervals(table)
    diagnostics=[];gradients=[]
    for u in units:
        if u['action']!='new_train':continue
        v=c.read(c.PUBLIC/'evidence_usage'/(u['name']+'.json'));common=dict(unit=u['name'],arm=u['arm'],fold=u['fold'],seed=u['seed'])
        diagnostics.append(dict(common,source_cells=v['source_cells'],fusion_ratio_median=v['usage']['fusion_global_ratio']['p50']))
        fit=c.read(c.PUBLIC/'fits'/(u['name']+'.json'));gradients.extend(dict(common,**r) for r in fit['bridge_gradient_diagnostics'])
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_SEED',per_seed),('PER_DOMAIN',domain),('WINDOW_RESULTS',windows),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PAIRED_CELL_GAINS',contrasts),('NEAR_FAR_SAME_CELL',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('DOMAIN_REMOVAL_SENSITIVITY',removals),('COMPUTE_LEDGER',ledger),('COST',cost),
        ('FUSION_USAGE',diagnostics),('BASE_EVIDENCE_GRADIENT_DIAGNOSTICS',gradients)]:csv_write(name,rows)
    c.write(c.PUBLIC/'FIT_LEDGER.json',dict(new_fits=[r for r in ledger if not r['reused']],reused=[r for r in ledger if r['reused']],
        new_teacher_fits=0,new_EM_iterations=0,new_student_fits=8,reused_selected=40))
    c.write(c.PUBLIC/'PRIMARY_COMPARISON.json',dict(primary='EVID_VS_SUB_MAPE',intervals=intervals,other_intervals_exploratory=True))
    write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger)
    replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=48,main_prediction_archives=96,
        independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+replays),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+replays),
        source_validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in replays),
        source_restore_maximum_encoded_difference=max((r['source_prediction_difference'] or {}).get('maximum_encoded_difference',0.) for r in replays),optimizer_updates=0))
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=8,reused_units=40,evaluation_units=48,
        new_successful_updates=sum(r['new_successful_updates'] for r in ledger),failed_training=0,unstarted_training=0,
        reconstruction_AdamW_materializations=sum(r['recovery_materializations'] for r in ledger if not r['reused']),
        debug_optimizer_updates=0,diagnostic_optimizer_updates=0,target_used_for_selection=False,new_teacher_fits=0,new_EM_iterations=0)
    assert status['new_successful_updates']<=32000
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]+[c.REPORT/'FINAL_RESEARCH_ANSWER.md']
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,source_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('EVID_8_FITS_48_EVALUATIONS_COMPLETE_VERIFIED',flush=True)
    return intervals


def write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger):
    lines=['**FSD-EVID八次训练、40个旧selected复用、48个评价单元完整完成。新增教师拟合0、EM迭代0。**','',
        '本轮是新目标函数检验；旧SUB实现忠实于旧任务，旧负结果保留，不称修复已证实根因。唯一主比较R(SUB)−R(EVID)，正值支持EVID。先同电池平均两种子风险，再域内电池和四域等权。','',
        '|模型|target宏MAPE %|native MAE|native RMSE|全部电池等权MAPE %|source宏MAPE %|','|---|---:|---:|---:|---:|---:|']
    risks={}
    for a in ARMS:
        r=next(x for x in primary if (x['group'],x['arm'],x['role'])==('MATCHED_TWO',a,'target'));risks[a]=r
        s=next(x for x in primary if (x['group'],x['arm'],x['role'])==('MATCHED_TWO',a,'source'))
        lines.append(f"|{a}|{r['MAPE']:.6f}|{r['MAE']:.9f}|{r['RMSE']:.9f}|{r['battery_equal_MAPE']:.6f}|{s['MAPE']:.6f}|")
    lines+=['','|比较：control−EVID|MAPE差 pp|条件95%区间|MAE差|RMSE差|','|---|---:|---|---:|---:|']
    for name,v in intervals.items():
        x=v['MAPE'];lines.append(f"|{name}|{x['estimate']:+.6f}|[{x['lower']:+.6f},{x['upper']:+.6f}]|{v['MAE']['estimate']:+.9f}|{v['RMSE']['estimate']:+.9f}|")
    lines+=['','固定域内配对电池bootstrap10000次，seed20261106，六臂共用抽样，先平均同电池两种子风险。仅EVID对SUB的MAPE区间是主比较；其余探索性。区间条件于已拟合实例和已曝光四域，不覆盖训练随机性、研发历史搜索或新来源泛化。','',
        '|角色|seed|PM16|A-Q|CAP|ISO|SUB|EVID|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for role,seed in product(('source','target'),SEEDS):
        values=[next(r for r in per_seed if (r['arm'],r['role'],r['seed'],r['window'])==(a,role,seed,'full')) for a in ARMS]
        lines.append('|'+role+'|'+str(seed)+'|'+'|'.join(f"{r['MAPE']:.6f}" for r in values)+'|')
    lines+=['','|比较|域|主电池|MAPE差 pp|MAE差|MAPE改善电池|','|---|---|---:|---:|---:|---:|']
    for r in contrasts:
        if (r['group'],r['role'],r['window'])==('MATCHED_TWO','target','full'):
            lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['MAPE_gain']:+.6f}|{r['MAE_gain']:+.9f}|{r['MAPE_improved_cells']}/{r['cells']}|")
    lines+=['','|比较|域|近远同电池|近端MAE差|远端MAE差|近好远差|近差远好|','|---|---|---:|---:|---:|---:|---:|']
    for r in joint:
        if r['group']=='MATCHED_TWO':lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['near_MAE_gain']:+.9f}|{r['far_MAE_gain']:+.9f}|{r['near_good_far_bad']}|{r['near_bad_far_good']}|")
    lines+=['','保留337块主队列和288块近远共同支持。近端101–200、远端501–1000是provided record坐标，不是经过认证的物理循环。全部六窗口、水平/残余MSE、逐域逐种子及四次描述性删域见聚合表，不建立新主队列或删风险域。','',
        '**机制诊断。** TEACHER_EVIDENCE_AUDIT记录source-train上d=(I−C)mu与自然参数恒等式。SOURCE_EVIDENCE_AND_FUSION_DIAGNOSTICS用相同冻结教师、相同source-val标签与旧固定hidden20支持比较工作Gaussian NLL、Bu+m重建风险、可观测梯度残差、零代码和训练posterior代码常数均值。它们是非部署预测诊断，不能把EVID对旧posterior mean的更大误差说成更差。没有计算target教师代码。',
        'CAP没有教师坐标监督，其code/fusion有互补坐标自由度；在固定教师坐标下的NLL仅是描述，不证明CAP缺少未来信息。工作条件协方差I8固定，不是估计或校准的电池未来不确定性；NLL更好也不等于真实Flow风险更好。',
        '代码坐标Hessian同为2C/8，但线性项不同，网络Hessian、梯度范数和训练轨迹不相等。BASE_EVIDENCE_GRADIENT_DIAGNOSTICS记录实际完整effective batch的base与加权evidence独立梯度；两次只读VJP复用原forward图，不增加优化更新或随机前向。',
        '证据项可负，删除了label-only常数；未clamp、abs、加可学offset、求C逆或剪小特征值。不得用不同常数约定的训练总loss比较优劣，checkpoint始终依据原source K100点MAPE。关闭融合是固定模型敏感性，不是重新训练CAP或PM16。','',
        '**研究解释。**']
    main=intervals['EVID_VS_SUB']['MAPE'];cap=intervals['EVID_VS_CAP']['MAPE'];pm=intervals['EVID_VS_PM16']['MAPE']
    if main['estimate']>0 and cap['estimate']>0 and pm['estimate']>0:
        lines.append('三个关键平均差为正，但仍须检查两种子、来源和时距反例后才讨论候选价值，不由总体均值直接晋级。')
    elif main['estimate']>0:
        lines.append('存在相对SUB的平均改善，但未同时超过同容量CAP与工作基座PM16；不升级为替换基座的模型。代码目标的相对改善不证明旧失败根因为先验收缩。')
    else:lines.append('主要比较未显示平均收益，当前目标函数未证实必要性。保留原PM16及全部旧FSD结果，结束这一固定教师家族，不自动调rank/noise/gamma或补种子。')
    lines+=['','单一正向点估计不等于稳定收益；条件区间跨0不证明等效。完整源码、身份和保存数组支持固定协议结论；未知来源和真实物理机理的解释仍缺独立证据。',
        '优势：只更换一个可精确验证的监督项，参数/初值/数据/教师相同，语义与部署信息边界明确。风险：工作字典错配、非随机未来支持、不收缩代码的方差增加、代码与原Flow读出不匹配、跨来源变化；本轮不预设哪一项是根因。',
        '条件高斯边际似然、Woodbury自然参数与PPCA为经典方法，不称论文级新理论、首次蒸馏、去偏保证、LLI/LAM恢复、Mamba专有性或未知工况保证。',
        f"账目：新学生8、旧selected40、总评价48，成功AdamW更新{sum(r['new_successful_updates'] for r in ledger)}，上限32000。真实/合成调试优化更新0，新教师拟合0，新EM0；纯合成测试没有拟合统计教师。",
        '教师/每电池mu和C、checkpoint、optimizer/RNG、scaler、逐电池预测/标签/mask及诊断数组留私有；公开仅实现、配置、测试、聚合表和脱敏执行记录。本轮完成即停止，不自动继续下一轮。']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
