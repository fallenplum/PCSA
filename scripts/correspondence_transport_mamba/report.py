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
CONTRASTS={'FULL_VS_FEAT':('CT-FULL','CT-FEAT'),'FULL_VS_NODISP':('CT-FULL','CT-NODISP'),
    'FULL_VS_PM16':('CT-FULL','PM16'),'FULL_VS_AQ':('CT-FULL','PA16-QUERY')}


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
                primary=name=='FULL_VS_FEAT' and metric=='MAPE',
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
    assert sum(len(v) for v in table.cells('CT-FULL',SEEDS).values())==337
    intervals=matched_intervals(table)
    diagnostics=[];gradients=[]
    for u in units:
        if u['action']!='new_train':continue
        value=c.read(c.PUBLIC/'correspondence_usage'/(u['name']+'.json'))
        common=dict(unit=u['name'],arm=u['arm'],fold=u['fold'],seed=u['seed'])
        for p in value['prefix_correspondence']:
            diagnostics.append(dict(common,cutoff=p['cutoff'],pairs=p['pairs'],valid_patch_rows=p['valid_patch_rows'],
                displacement_mean=p['displacement']['mean'],displacement_absolute_mean=p['displacement']['mean_absolute'],
                displacement_p05=p['displacement']['p05'],displacement_p95=p['displacement']['p95'],
                entropy_mean=p['entropy']['mean'],fallback_record_phases=p['fallback_record_phases'],
                rows_differing_from_fixed_index=p['rows_differing_from_fixed_index'],
                supported_rows_without_same_index_previous_patch=p['supported_rows_without_same_index_previous_patch'],
                offdiagonal_weight_mass=p['offdiagonal_weight_mass'],
                observed_record_phases=p['observed_record_phases'],fusion_global_ratio_mean=value['usage']['fusion_global_ratio']['mean'],
                fusion_global_ratio_median=value['usage']['fusion_global_ratio']['p50']))
        fit=c.read(c.PUBLIC/'fits'/(u['name']+'.json'))
        gradients.extend(dict(common,**r) for r in fit['regional_gradient_diagnostics'])
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_SEED',per_seed),('PER_DOMAIN',domain),('WINDOW_RESULTS',windows),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PAIRED_CELL_GAINS',contrasts),('SAME_CELL_NEAR_FAR',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('DOMAIN_REMOVAL_SENSITIVITY',removals),('TRAINING_LEDGER',ledger),('COST',cost),
        ('CORRESPONDENCE_AND_STATE_DIAGNOSTICS',diagnostics),('REGIONAL_GRADIENT_DIAGNOSTICS',gradients)]:csv_write(name,rows)
    c.write(c.PUBLIC/'PRIMARY_COMPARISON.json',dict(primary='FULL_VS_FEAT_MAPE',intervals=intervals,
        only_first_MAPE_contrast_primary=True,secondary_intervals_exploratory=True))
    write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger)
    replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=40,main_prediction_archives=80,
        independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+replays),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+replays),
        source_validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in replays),
        source_restore_maximum_encoded_difference=max((r['source_prediction_difference'] or {}).get('maximum_encoded_difference',0.) for r in replays),optimizer_updates=0))
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=24,reused_units=16,evaluation_units=40,
        new_successful_updates=sum(r['new_successful_updates'] for r in ledger),failed_training=0,unstarted_training=0,
        reconstruction_AdamW_materializations=sum(r['recovery_materializations'] for r in ledger if not r['reused']),
        debug_optimizer_updates=0,diagnostic_optimizer_updates=0,target_used_for_selection=False)
    assert status['new_successful_updates']<=96000
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]+[c.REPORT/'FINAL_RESEARCH_ANSWER.md']
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,source_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('CT_24_FITS_40_EVALUATIONS_COMPLETE_VERIFIED',flush=True)
    return intervals


def write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger):
    lines=['**24次新增训练、16个旧selected复用和40个评价单元完整完成。**','',
        '主比较固定为R(CT-FEAT)−R(CT-FULL)，正数支持记忆搬运。四域内电池等权，先平均同电池seed风险，再平均域；不做预测集成。','',
        '|模型|target宏MAPE %|native MAE|native RMSE|电池等权MAPE %|source宏MAPE %|',
        '|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        t=next(r for r in primary if (r['group'],r['arm'],r['role'])==('MATCHED_TWO',a,'target'))
        s=next(r for r in primary if (r['group'],r['arm'],r['role'])==('MATCHED_TWO',a,'source'))
        lines.append(f"|{a}|{t['MAPE']:.6f}|{t['MAE']:.9f}|{t['RMSE']:.9f}|{t['battery_equal_MAPE']:.6f}|{s['MAPE']:.6f}|")
    lines+=['','|比较，control减FULL|MAPE差 pp|条件95%区间|MAE差|RMSE差|','|---|---:|---|---:|---:|']
    for name,values in intervals.items():
        v=values['MAPE'];lines.append(f"|{name}|{v['estimate']:+.6f}|[{v['lower']:+.6f},{v['upper']:+.6f}]|{values['MAE']['estimate']:+.9f}|{values['RMSE']['estimate']:+.9f}|")
    lines+=['','域内按同电池配对bootstrap10000次，固定seed20261106；五臂共用重采样。区间条件于固定已拟合种子与已曝光开发域，不覆盖训练随机性、全部历史模型搜索或未知新域；次比较是探索性区间。','',
        '|角色|seed|PM16|A-Q|CT-NODISP|CT-FEAT|CT-FULL|','|---|---:|---:|---:|---:|---:|---:|']
    for role,seed in product(('source','target'),SEEDS):
        rows=[next(r for r in per_seed if (r['arm'],r['role'],r['seed'],r['window'])==(a,role,seed,'full')) for a in ARMS]
        lines.append('|'+role+'|'+str(seed)+'|'+'|'.join(f"{r['MAPE']:.6f}" for r in rows)+'|')
    lines+=['','|比较|域|电池|MAPE差 pp|MAE差|改善电池比例|','|---|---|---:|---:|---:|---:|']
    for row in contrasts:
        if (row['group'],row['role'],row['window'])!=('MATCHED_TWO','target','full'):continue
        lines.append(f"|{row['comparison']}|{row['fold']}|{row['cells']}|{row['MAPE_gain']:+.6f}|{row['MAE_gain']:+.9f}|{row['MAPE_improved_cells']}/{row['cells']}|")
    lines+=['','|比较|域|共同电池|近端MAE差|远端MAE差|近好远差|近差远好|','|---|---|---:|---:|---:|---:|---:|']
    for r in joint:
        if r['group']!='MATCHED_TWO':continue
        lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['near_MAE_gain']:+.9f}|{r['far_MAE_gain']:+.9f}|{r['near_good_far_bad']}|{r['near_bad_far_good']}|")
    main=intervals['FULL_VS_FEAT']['MAPE'];nodisp=intervals['FULL_VS_NODISP']['MAPE'];pm=intervals['FULL_VS_PM16']['MAPE']
    lines+=['','**按预登记问题解释。**',
        '记忆搬运主均值'+('有利。' if main['estimate']>0 else '不利或无正增量。')+'单一均值不能替代每seed、来源和时距的方向。',
        '显式位移通道相对NODISP的均值'+('有利。' if nodisp['estimate']>0 else '未证明有正增量。')+'NODISP仍通过W及原token保留间接位移信息。',
        'FULL相对PM16的均值'+('有利。' if pm['estimate']>0 else '没有改善。')+'仅超过PM16不能排除新增区域分支与配准特征的解释。',
        'FULL固定权重STATE_IDENTITY与ZERO_DISPLACEMENT的source敏感性完整保存在correspondence_usage；它们不是重新训练对照，不能作为物理因果证据。',
        '新分支零融合起步，第一步上游零梯度是预期；REGIONAL_GRADIENT_DIAGNOSTICS保存前两步及每100步的真实联合梯度，源验证summary范数表用于检验分支是否实际生效。',
        '不同来源/种子改善与反例、形状/水平分量、全部六窗口、逐电池改善比例和四次固定删域均完整保存；任何域未被删除，未路由分支。','',
        '**边界。** 提供记录坐标不是认证的物理循环；patch区间不是SOC。对齐仅为固定输入的工程对应，不是电化学配准。继承上游静态容量阈值对mask的限制；共享处理风险不自动抵消。未知域泛化及物理机制解释仍需独立证据。','',
        f"原轨迹新增成功更新{sum(r['new_successful_updates'] for r in ledger)}，恢复物化{sum(r['recovery_materializations'] for r in ledger if not r['reused'])}；每单元最多4000、总上限96000。调试与诊断真实优化更新均为0。",
        '所有selected、resume/optimizer/RNG、逐电池预测/标签/mask、匹配缓存保存在私有工件，公开仅可分享代码、配置、测试与脱敏聚合。没有追加seed42、第四网络或其他超参。']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
