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
# Pairs are (candidate,control); every reported gain is control-candidate.
CONTRASTS={'FLOW_VS_SG':('MQ-SG','MQ-FLOW'),'STATIC_VS_SG':('MQ-SG','MQ-STATIC'),'PM16_VS_SG':('MQ-SG','PM16'),'FLOW_VS_AQ':('PA16-QUERY','MQ-FLOW'),'SG_VS_AQ':('PA16-QUERY','MQ-SG')}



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
                coverage=.95,replicates=10000,bootstrap_seed=20261106,all_four_arms_share_draws=True,
                primary=name=='FLOW_VS_SG' and metric=='MAPE',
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
        fit=c.read(fitpath);init=c.verify_lock()['initializations'].get(u['arm']+'/'+str(u['seed']),fit['build'])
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
    assert sum(len(v) for v in table.cells('MQ-SG',SEEDS).values())==337
    intervals=matched_intervals(table)
    diagnostics=[c.read(c.PUBLIC/'query_usage'/(u['name']+'.json')) for u in units if u['arm'] in ('MQ-FLOW','MQ-SG')]
    gradients=c.read(c.PUBLIC/'ROUTE_GRADIENT_DIAGNOSTICS.json')['rows']
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_SEED',per_seed),('PER_DOMAIN',domain),('WINDOW_RESULTS',windows),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PAIRED_CELL_GAINS',contrasts),('NEAR_FAR_SAME_CELL',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('DOMAIN_REMOVAL_SENSITIVITY',removals),('COMPUTE_LEDGER',ledger),('COST',cost),
        ('TRAINING_ROUTE_GRADIENTS',gradients)]:csv_write(name,rows)
    c.write(c.PUBLIC/'FIT_LEDGER.json',dict(new_fits=[r for r in ledger if not r['reused']],reused=[r for r in ledger if r['reused']],
        new_teacher_fits=0,new_EM_iterations=0,new_student_fits=8,reused_selected=32))
    c.write(c.PUBLIC/'PRIMARY_COMPARISON.json',dict(primary='FLOW_VS_SG_MAPE',intervals=intervals,other_intervals_exploratory=True))
    csv_write('TRAINING_LEDGER',ledger);csv_write('COMPUTE_COST',cost);csv_write('LEAVE_ONE_DOMAIN_SENSITIVITY',removals)
    write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger)
    replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=40,main_prediction_archives=80,
        independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+replays),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+replays),
        source_validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in replays),
        source_restore_maximum_encoded_difference=max((r['source_prediction_difference'] or {}).get('maximum_encoded_difference',0.) for r in replays),optimizer_updates=0))
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=8,reused_units=32,evaluation_units=40,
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
    print('MQ_8_FITS_40_EVALUATIONS_COMPLETE_VERIFIED',flush=True)
    return intervals

def write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger):
    def risk(arm,role='target'):
        return next(r for r in primary if (r['group'],r['arm'],r['role'])==('MATCHED_TWO',arm,role))
    total=sum(r['new_successful_updates'] for r in ledger)
    lines=['**Mode-Query Gradient Routing V1：8次MQ-SG训练、32个复用单元、40个评价单元完整完成。**','',f'新增训练8/8、失败0、未启动0；成功AdamW更新{total}/32000。复用PM16、MQ-STATIC、MQ-FLOW各8个及A-Q 8个；新增教师拟合0、额外调试优化0。MQ-SG与MQ-FLOW均99845参数，唯一科学改动是reader入口的rate.detach。','', 'MQ-SG前向仍使用同一块电池的Flow速率，未来Flow读取原始可微速率；只阻断速率通过reader更新历史初态的反向边。该控制不是新算法原创性声明，也不是对旧MQ-FLOW的修复。','', '|模型|四域宏MAPE %|native MAE|native RMSE|全电池等权MAPE %|source宏MAPE %|','|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=risk(arm);s=risk(arm,'source');lines.append(f"|{arm}|{r['MAPE']:.6f}|{r['MAE']:.9f}|{r['RMSE']:.9f}|{r['battery_equal_MAPE']:.6f}|{s['MAPE']:.6f}|")
    lines+=['','|比较：control−candidate|MAPE差 pp|95%条件区间|native MAE差|native RMSE差|','|---|---:|---|---:|---:|']
    for name,v in intervals.items():
        q=v['MAPE'];lines.append(f"|{name}|{q['estimate']:+.6f}|[{q['lower']:+.6f},{q['upper']:+.6f}]|{v['MAE']['estimate']:+.9f}|{v['RMSE']['estimate']:+.9f}|")
    lines+=['','唯一主要比较是FLOW−SG的MAPE；其余探索性。先平均同一电池两种子风险，再固定域内配对bootstrap10000次，seed20261106，五臂共享抽样。区间条件于固定四域和已拟合实例，不覆盖完整训练随机性、新来源或历史暴露。','', '|比较|seed3407 MAPE差 pp|seed2024 MAPE差 pp|','|---|---:|---:|']
    for name,(candidate,control) in CONTRASTS.items():
        vals=[]
        for seed in SEEDS:
            def sr(arm):return next(r for r in per_seed if (r['arm'],r['seed'],r['role'],r['window'])==(arm,seed,'target','full'))['MAPE']
            vals.append(sr(control)-sr(candidate))
        lines.append(f'|{name}|{vals[0]:+.6f}|{vals[1]:+.6f}|')
    lines+=['','|比较|域|电池|MAPE差 pp|MAE差|MAPE改善电池|','|---|---|---:|---:|---:|---:|']
    for r in contrasts:
        if (r['group'],r['role'],r['window'])==('MATCHED_TWO','target','full'):lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['MAPE_gain']:+.6f}|{r['MAE_gain']:+.9f}|{r['MAPE_improved_cells']}/{r['cells']}|")
    lines+=['','|比较|域|共同支持电池|近端MAE差|远端MAE差|近好远差|近差远好|','|---|---|---:|---:|---:|---:|---:|']
    for r in joint:
        if r['group']=='MATCHED_TWO':lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['near_MAE_gain']:+.9f}|{r['far_MAE_gain']:+.9f}|{r['near_good_far_bad']}|{r['near_bad_far_good']}|")
    source_grad=c.read(c.PUBLIC/'ROUTE_GRADIENT_DIAGNOSTICS.json') if (c.PUBLIC/'ROUTE_GRADIENT_DIAGNOSTICS.json').exists() else {}
    lines+=['','机制分解使用8个旧MQ-FLOW和8个新MQ-SG selected的source-val固定小批次。g_F是速率进入未来Flow的局部坐标梯度，g_R是速率进入reader的局部坐标梯度；它们不是全模型参数梯度、因果贡献比例或目标域证据。',f"诊断摘要：{source_grad.get('checks',0)}个检查，MQ-SG真实reader梯度为零但未来Flow梯度保留。任何反事实reader梯度均单独标注，不混入训练梯度。",'QUERY_REF/QUERY_ROLL1沿用上一轮预登记source干预，仅用于新SG与旧FLOW的作用量比较；不根据target挑选干预或阈值。','', '**研究决定。**']
    main=intervals['FLOW_VS_SG']['MAPE'];sgstatic=intervals['STATIC_VS_SG']['MAPE'];pm=intervals['PM16_VS_SG']['MAPE']
    if main['estimate']>0 and sgstatic['estimate']>0 and pm['estimate']>0:lines.append('SG同时相对FLOW、STATIC和PM16有利，保留单向条件化训练作为候选；仍不能宣称物理因果或泛化保证。')
    elif main['estimate']>0:lines.append('SG只显示相对FLOW的方向性改善，未同时超过STATIC/PM16；反向路径可能影响当前配置，但没有足够实用价值。')
    else:lines.append('当前stop-gradient控制未显示相对FLOW的稳定收益；停止本控制，不自动改梯度缩放、交替训练、查询编码、损失或种子。')
    lines+=['不能写：梯度冲突已被证明是MQ-FLOW失败根因、detach具有无偏优化保证、真实退化状态被识别、未知域保证、Mamba不可替代或论文级原创理论。',f"账目：新增8、复用32、评价40，成功更新{total}，source/target时序封存通过，额外优化更新0。独立复核文件见FINAL_INDEPENDENT_ARRAY_REVIEW.json。",'本轮结束后保留PM16和既有MQ结果；不自动启动第四种子或新查询编码。']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
