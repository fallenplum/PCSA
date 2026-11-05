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
CONTRASTS={'DOM_VS_MIX':('PM16-META-DOM','PM16-META-MIX'),'DOM_VS_PM16':('PM16-META-DOM','PM16'),
    'DOM_VS_AQ':('PM16-META-DOM','PA16-QUERY'),'MIX_VS_PM16':('PM16-META-MIX','PM16')}


def csv_write(name,rows):
    assert rows
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


class Tables:
    def __init__(self,units):
        self.units={(u['arm'],u['seed'],u['fold']):u for u in units}
        assert set(self.units)==set(product(ARMS,SEEDS,c.FOLDS)) and len(self.units)==32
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
                primary=name=='DOM_VS_MIX' and metric=='MAPE',
                sampling_unit='provided_battery_within_fixed_domain_after_seed_risk_average',
                full_training_randomness_or_new_domain_coverage=False)
    return result


def label_cost_from_saved_steps(unit,fit):
    rows=[c.read(p) for p in (c.PRIVATE/'fits'/unit['name']/'steps').glob('*.json')]
    assert len(rows)==fit['attempts']==fit['successful_updates']
    used=[r for r in rows if not r['meta']['skipped']]
    assert len(used)==fit['meta_virtual_steps']
    future=4*sum(r['query_denominator'] for r in used)
    anchors=2*sum(r['anchor_denominator']+r['auxiliary_anchor_denominator'] for r in used)
    assert future>=fit['meta_future_label_presentations'] and anchors>=fit['meta_anchor_label_presentations']
    return dict(meta_gradient_risk_future_label_presentations=fit['meta_future_label_presentations'],
        meta_gradient_risk_anchor_label_presentations=fit['meta_anchor_label_presentations'],
        diagnostic_A_full_future_label_presentations=future-fit['meta_future_label_presentations'],
        diagnostic_A_full_anchor_label_presentations=anchors-fit['meta_anchor_label_presentations'],
        all_meta_risk_future_label_presentations=future,all_meta_risk_anchor_label_presentations=anchors,
        label_visit_definition='legal_points_in_risk_evaluations;not_hardware_memory_reads')


def mechanism_tables():
    episodes=[];diagnostics=[]
    for unit in c.units():
        if unit['action']!='new_train':continue
        fit=c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
        common=dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'])
        assert fit['meta_virtual_steps']+fit['meta_skipped_steps']==fit['successful_updates']
        assert fit['physical_virtual_dispatches']>=fit['meta_virtual_steps']
        assert fit['DOM_source_overlap_events']==0
        for domain,counts in fit['source_episode_counts'].items():
            episodes.append(dict(common,source_domain=domain,**counts,
                total_updates=fit['successful_updates'],virtual_steps=fit['meta_virtual_steps'],
                skipped_updates=fit['meta_skipped_steps'],skip_rate=fit['meta_skipped_steps']/fit['successful_updates'],
                DOM_overlap_rate=fit['DOM_source_overlap_events']/fit['successful_updates'],
                MIX_overlap_rate=fit['MIX_source_overlap_events']/fit['successful_updates']))
        for row in fit['meta_diagnostics']:
            item=dict(common,**{k:v for k,v in row.items() if not isinstance(v,(dict,list))})
            for mode,parts in row['partition_supports'].items():
                item.update({mode+'_'+key+'_future_support':value for key,value in parts.items()})
            for mode in ('DOM','MIX'):
                item[mode+'_overlapping_sources']=len(row[mode+'_source_overlap'])
                item[mode+'_overlap_names']='|'.join(row[mode+'_source_overlap'])
            diagnostics.append(item)
    assert len(episodes)==144 and diagnostics
    csv_write('SOURCE_EPISODE_COUNTS',episodes);csv_write('META_EFFECT_DIAGNOSTICS',diagnostics)
    return episodes,diagnostics


def resource_references(primary,per_seed,domains):
    risks={r['arm']:r for r in primary if (r['group'],r['role'])==('MATCHED_TWO','target')}
    g=risks['PM16-META-DOM'];b=risks['PM16']
    comparisons={name:risks[control]['MAPE']-risks[candidate]['MAPE'] for name,(candidate,control) in CONTRASTS.items()}
    seed_gains={}
    for name,(candidate,control) in CONTRASTS.items():
        seed_gains[name]={}
        for seed in SEEDS:
            lookup=lambda arm:next(r for r in per_seed if (r['arm'],r['seed'],r['role'],r['window'])==(arm,seed,'target','full'))
            x,y=lookup(candidate),lookup(control)
            seed_gains[name][str(seed)]={m:y[m]-x[m] for m in ('MAPE','MAE','RMSE')}
    positive={name:sum(row['gain_MAPE']>0 for row in domains if row['comparison']==name and (row['group'],row['role'],row['window'])==('MATCHED_TWO','target','full')) for name in CONTRASTS}
    checks=dict(DOM_beats_MIX=comparisons['DOM_VS_MIX']>0,DOM_beats_PM16=comparisons['DOM_VS_PM16']>0,
        PM16_relative_MAPE_reduction_at_least_2pct=(b['MAPE']-g['MAPE'])/b['MAPE']>=.02,
        PM16_native_MAE_reduction_at_least_00005=b['MAE']-g['MAE']>=.0005,
        both_seed_macro_MAPE_MAE_improvement_vs_PM16=all(r['MAPE']>0 and r['MAE']>0 for r in seed_gains['DOM_VS_PM16'].values()),
        at_least_three_PM16_domains_improved=positive['DOM_VS_PM16']>=3)
    return dict(checks=checks,all_references_met=all(checks.values()),per_seed_gains=seed_gains,
        positive_domain_counts=positive,PM16_relative_MAPE_reduction=(b['MAPE']-g['MAPE'])/b['MAPE'],
        PM16_native_MAE_reduction=b['MAE']-g['MAE'],not_a_paper_acceptance_rule=True,
        directions_capacity_and_practical_utility_reported_separately=True,does_not_cancel_any_registered_fit=True)


def generate():
    lock=c.verify_lock();verify_analysis_lock();verify_source_replay_seal()
    units=c.units();table=Tables(units);ledger=[];cost=[];domain=[];source_details=[]
    bindings=c.read(c.PRIVATE/'REUSE_BINDINGS.json');receipts={}
    for unit in units:
        name=unit['name'];r=c.read(c.PUBLIC/'evaluation_receipts'/(name+'.json'));receipts[name]=r
        assert r['status']=='COMPLETE' and r['unit']==unit and not r['target_used_for_selection']
        fit_path=c.PUBLIC/'fits'/(name+'.json') if unit['action']=='new_train' else bindings[name]['fit_receipt_path']
        fit=c.read(fit_path);init=lock['initializations'][unit['arm']+'/'+str(unit['seed'])]
        assert fit['build']['initial_state_sha256']==init['initial_state_sha256']
        common=dict(unit=name,arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],reused=unit['action']=='reuse')
        ledger.append(dict(common,new_successful_updates=fit['successful_updates'] if unit['action']=='new_train' else 0,
            original_successful_updates=fit['successful_updates'],selected_update=fit['selected_update'],attempts=fit['attempts'],
            amp_skips=fit['amp_skips'],recovery_materializations=fit['recovery']['materialized'],parameters=fit['build']['parameters'],
            initial_state_sha256=init['initial_state_sha256'],fit_receipt_sha256=c.sha(fit_path),source_selected_point_MAPE=fit['source_validation']['full']['point_MAPE'],
            virtual_inner_steps=fit.get('meta_virtual_steps',0) if unit['action']=='new_train' else 0,
            physical_virtual_dispatches=fit.get('physical_virtual_dispatches',0) if unit['action']=='new_train' else 0,
            uncertain_virtual_dispatches=fit.get('uncertain_virtual_dispatches',0) if unit['action']=='new_train' else 0,
            skipped_meta_steps=fit.get('meta_skipped_steps',0) if unit['action']=='new_train' else 0))
        row=dict(common,parameters=fit['build']['parameters'],successful_updates=fit['successful_updates'],selected_update=fit['selected_update'],
            attempts=fit['attempts'],amp_skips=fit['amp_skips'],recovery_materializations=fit['recovery']['materialized'],
            training_seconds=fit['training_seconds'],validation_seconds=fit['validation_seconds'],
            shared_training_seconds_per_update=fit['training_seconds']/fit['successful_updates'],
            cuda_event_seconds=fit.get('cuda_event_seconds'),cuda_event_scope=fit.get('cuda_event_scope'),
            peak_gpu_allocated_bytes=fit.get('peak_gpu_allocated_bytes'),peak_gpu_reserved_bytes=fit.get('peak_gpu_reserved_bytes'),
            exclusive_speed_or_equal_FLOPs_claim=False)
        if unit['action']=='new_train':
            row.update({k:fit[k] for k in ('meta_virtual_steps','physical_virtual_dispatches','uncertain_virtual_dispatches','meta_skipped_steps','functional_head_calls','encoder_forward_cuda_ms','base_head_forward_cuda_ms','base_backward_cuda_ms','meta_head_forward_backward_cuda_ms','timing_scope','training_main_forward_microbatches','training_auxiliary_forward_microbatches','main_future_label_presentations','main_anchor_label_presentations','auxiliary_future_label_presentations','auxiliary_anchor_label_presentations','meta_future_label_presentations','meta_anchor_label_presentations')})
            row.update(label_cost_from_saved_steps(unit,fit))
            events=c.read(c.PRIVATE/'WORKER_EVENTS_source.json')
            starts={r['pid']:r for r in events if r['event']=='START' and r['unit']==name}
            exits=[r for r in events if r['event']=='EXIT' and r['unit']==name]
            assert set(starts)=={r['pid'] for r in exits}
            row.update(source_worker_dispatches=len(starts),failed_source_dispatches=sum(not r['receipt_COMPLETE'] for r in exits),
                source_dispatch_wall_seconds=sum(r['unix']-starts[r['pid']]['unix'] for r in exits),
                timing_excludes_uncheckpointed_failure_work_from_fit_training_seconds=True)
        cost.append(row)
        for role,block in r['outputs'].items():
            assert c.sha(c.PRIVATE/'evaluations'/name/(role+'.npz'))==block['archive_sha256']
            for window,score in block['scoring'].items():
                domain.append(dict(arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],role=role,window=window,cells=score['cells'],points=score['points'],point_MAPE=score['point_MAPE'],**{m:score[m] for m in METRICS}))
                if role=='source':source_details.extend(dict(arm=unit['arm'],context=unit['fold'],seed=unit['seed'],window=window,source_domain=d,**v) for d,v in score['sources'].items())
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
                    contrasts.append(dict(comparison=name,group=group,role=role,window=window,**row,
                        gain_MAPE=row['MAPE_gain'],gain_MAE=row['MAE_gain'],gain_RMSE=row['RMSE_gain']))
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
    assert sum(len(v) for v in table.cells('PM16-META-DOM',SEEDS).values())==337
    source=table.cells('PM16-META-DOM',SEEDS,'source')
    assert sum(len(v) for v in source.values())==191 and len({n for v in source.values() for n in v})==56
    intervals=matched_intervals(table);episodes,diagnostics=mechanism_tables();resource=resource_references(primary,per_seed,contrasts)
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_SEED',per_seed),('PER_DOMAIN',domain),('WINDOW_RESULTS',windows),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PAIRED_CELL_GAINS',contrasts),('NEAR_FAR_SAME_CELL',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('DOMAIN_REMOVAL_SENSITIVITY',removals),('TRAINING_LEDGER',ledger),('COST',cost)]:csv_write(name,rows)
    c.write(c.PUBLIC/'PRIMARY_COMPARISON.json',dict(primary='DOM_VS_MIX_MAPE',intervals=intervals,resource_references=resource,
        only_first_MAPE_contrast_primary=True,secondary_intervals_exploratory=True))
    _write_report(primary,per_seed,intervals,resource,episodes,diagnostics,joint,warnings,contrasts)
    replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=32,main_prediction_archives=64,
        independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+replays),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+replays),
        source_validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in replays),
        source_restore_maximum_encoded_difference=max((r['source_prediction_difference'] or {}).get('maximum_encoded_difference',0.) for r in replays),optimizer_updates=0))
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=16,reused_units=16,evaluation_units=32,
        new_successful_updates=sum(r['new_successful_updates'] for r in ledger),
        virtual_inner_steps=sum(r['virtual_inner_steps'] for r in ledger),
        physical_virtual_dispatches=sum(r['physical_virtual_dispatches'] for r in ledger),
        uncertain_virtual_dispatches=sum(r['uncertain_virtual_dispatches'] for r in ledger),
        skipped_meta_steps=sum(r['skipped_meta_steps'] for r in ledger),failed_training=0,unstarted_training=0,
        reconstruction_AdamW_materializations=sum(r['recovery_materializations'] for r in ledger if not r['reused']),
        retained_failed_source_dispatches=c.read(c.REPORT/'METADATA_REPAIR_RESUME_PREFLIGHT.json')['failed_original_dispatches'],
        debug_optimizer_updates=0,diagnostic_optimizer_updates=0,target_used_for_selection=False)
    assert status['new_successful_updates']<=64000 and status['physical_virtual_dispatches']<=64000;c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]+[c.REPORT/'FINAL_RESEARCH_ANSWER.md']
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,source_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),
        metadata_execution_repair_sha256=c.sha(c.REPORT/'EXECUTION_METADATA_LOCK_REPAIR.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('SOURCE_TRANSFER_META_COMPLETE_VERIFIED',flush=True)
    return intervals


def _write_report(primary,per_seed,intervals,resource,episodes,diagnostics,joint,warnings,contrasts):
    target={r['arm']:r for r in primary if (r['group'],r['role'])==('MATCHED_TWO','target')}
    source={r['arm']:r for r in primary if (r['group'],r['role'])==('MATCHED_TWO','source')}
    main=intervals['DOM_VS_MIX']['MAPE'];practical=intervals['DOM_VS_PM16']['MAPE']
    lines=['**16次正式训练与32个评价单元完整完成。** 本轮未增加部署参数，复用PM16、A-Q各8个selected。PG-Flow旧NO-GO保留。','',
        '|模型|四域宏MAPE %|native MAE|native RMSE|电池等权MAPE %|source宏MAPE %|',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=target[arm];lines.append(f"|{c.MATRIX_LABEL[arm]}|{r['MAPE']:.6f}|{r['MAE']:.9f}|{r['RMSE']:.9f}|{r['battery_equal_MAPE']:.6f}|{source[arm]['MAPE']:.6f}|")
    lines+=['','**逐项研究答复。**',
        f"1. DOM对同计算路径MIX的宏MAPE差（MIX−DOM）为{main['estimate']:+.6f} pp，95%条件区间[{main['lower']:+.6f}, {main['upper']:+.6f}]。"+('区间正向，支持此固定比较的来源划分增量。' if main['lower']>0 else '区间负向，不利于DOM。' if main['upper']<0 else '区间跨零，没有确立DOM优势，也不作等价性结论。'),
        f"2. DOM对PM16的宏MAPE差为{practical['estimate']:+.6f} pp，native MAE差为{intervals['DOM_VS_PM16']['MAE']['estimate']:+.9f}。"+('均值优于PM16。' if practical['estimate']>0 else '均值未超过PM16。'),
        '3. source、两个seed、四域和同电池近远端的方向全部保留如下，不以一项总标签替代风险。',
        '4. DOM与MIX检验的是按来源决定B成员的作用。MIX不按来源选成员，但继承DOM的B大小和两分组联合skip，不能称为完全不使用source身份的控制。它也包含同样的虚拟二阶头部元目标，不能称为单纯增加真实SGD步；真实训练预算没有增加。若DOM没有独立超过MIX，不能将共同收益归为来源互斥分组作用，也不能单独识别普通头部重复训练的贡献。',
        '5. 本轮是MLDG启发的受控训练方法验证，没有新增Mamba网络结构，也没有据此确认论文级原创性。后续具体机制必须由主比较、PM16实用差值及风险范围共同支撑；不自动启动后继训练。','',
        '|比较（控制−候选）|MAPE差 pp|95%条件区间|native MAE差|native RMSE差|',
        '|---|---:|---|---:|---:|']
    for name,block in intervals.items():
        r=block['MAPE'];lines.append(f"|{name}|{r['estimate']:+.6f}|[{r['lower']:+.6f}, {r['upper']:+.6f}]|{block['MAE']['estimate']:+.9f}|{block['RMSE']['estimate']:+.9f}|")
    lines+=['','唯一主比较为DOM_VS_MIX的target四域宏MAPE；其他比较及指标为探索性，不作同时覆盖声明。按提供电池先平均两个seed风险，再在固定域内配对bootstrap10000次，seed20261106，四臂共用抽样。不是模型预测集成，也不把seed当独立电池。区间不覆盖完整训练随机性、历史选择或未知来源。','',
        '|评价角色|seed|PM16|A-Q|META-DOM|META-MIX|','|---|---:|---:|---:|---:|---:|']
    for role,seed in product(('source','target'),SEEDS):
        values=[next(r for r in per_seed if (r['arm'],r['seed'],r['role'],r['window'])==(a,seed,role,'full'))['MAPE'] for a in ARMS]
        lines.append('|'+role+'|'+str(seed)+'|'+'|'.join(f'{x:.6f}' for x in values)+'|')
    lines+=['','|域|比较|电池|控制MAPE|候选MAPE|MAPE差 pp|改善电池|','|---|---|---:|---:|---:|---:|---:|']
    for row in contrasts:
        if (row['group'],row['role'],row['window'])==('MATCHED_TWO','target','full'):
            lines.append(f"|{row['fold']}|{row['comparison']}|{row['cells']}|{row['control_MAPE']:.6f}|{row['candidate_MAPE']:.6f}|{row['MAPE_gain']:+.6f}|{row['MAPE_improved_cells']}|")
    lines+=['','|比较|域|共同电池|近端MAE收益|远端MAE收益|均好|均坏|近好远坏|近坏远好|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in joint:
        if row['group']=='MATCHED_TWO':lines.append(f"|{row['comparison']}|{row['fold']}|{row['cells']}|{row['near_MAE_gain']:+.9f}|{row['far_MAE_gain']:+.9f}|{row['both_improved']}|{row['both_worse']}|{row['near_good_far_bad']}|{row['near_bad_far_good']}|")
    lines+=['','主队列337块；source191次context出现来自56个提供ID，不当作191块独立电池。近101–200、远501–1000仅在同电池交集上配对，实际支持保存在NEAR_FAR_SAME_CELL；不替换主队列。所有六窗口、各seed/域、超过5%恶化警示、四次固定删域敏感性、电池等权风险均并列保存。','',
        '**元机制与成本。** SOURCE_EPISODE_COUNTS包含16×9来源的出现、A/B支持和skip；META_EFFECT_DIAGNOSTICS只记录每100次更新的登记训练batch。记录g_A/g_B内积、cosine、B更新前后风险、虚拟步范数及meta/base头梯度比。不增目标梯度，不为得到正内积重选batch或重新抽分组。',
        '原batch与microbatch中main→aux独立随机顺序保持；虚拟头仅读取detached summaries，编码器只有原base梯度。旧B头梯度没有detach，以full-effective-batch分母实现风险替换；A-inner使用A自身合法支持。头部条件精确二阶梯度不是全网络MLDG，内层不写回参数或Adam状态。',
        'DOM来源互斥，MIX只匹配B数量，真实来源可能重叠或偶然互斥；两种分组的未来监督有任一不支持时，两臂同样base-only，不重抽样。分组来源ID从不进入模型forward。',
        '原轨迹成功更新、恢复AdamW状态物化、逻辑虚拟步、物理虚拟保守预约、跳过与不确定预约在EXECUTION_STATUS及TRAINING_LEDGER分别记录。恢复物化重建的是原梯度轨迹，不是新初始化或新采样训练；其物理执行成本另列。中断未确认预约按消耗上限处理；虚拟不调用optimizer.step不等于零计算。COST区分编码前向、base头前向、联合base反向和meta头前反向，补充A_full诊断的标签出现次数，并记录包含失败尝试的worker墙时。fit.training_seconds不包含未落盘失败批次的全部耗时；共享卡CUDA事件包含host排队间隙，不声称同FLOPs或独占速度。','',
        '**资源参考逐项。** 仅供下一轮讨论，未用于取消16次训练，也不是论文录用标准。']
    for key,value in resource['checks'].items():lines.append(f'- {key} = {value}')
    lines+=['',f"DOM对PM16相对MAPE变化的改善量为{100*resource['PM16_relative_MAPE_reduction']:+.4f}%，native MAE改善为{resource['PM16_native_MAE_reduction']:+.9f}。",'',
        '**文献、优势与局限。** 优势是保持部署网络、输入和初始化不变，用同计算路径MIX明确控制分组作用；风险是来源任务冲突、来源数量/支持不均、head局部元目标失配，以及source验证不能保证target。两臂优化路径的改变是实验内容，不是单一物理因果因素。',
        'MLDG原方法以source虚拟train/test风险评价梯度方向，本轮只在缓存特征条件下对预测头二阶求导。[MLDG原论文](https://arxiv.org/html/1710.03463)',
        'MAGNet已将元学习DG用于电池轨迹，其容量/能量输入、任务驱动辅助、完整模型和工况划分均未在此复制。本轮不称MAGNet完整复现或原创电池Mamba。[MAGNet官方代码](https://github.com/Ruifeng-Tan/MAGNet)',
        '输入仍为单电池前100条provided records VIQ与继承point_mask；没有真实SOH100、温度、材料、协议、来源ID或未来长度作为forward输入。上游静态容量阈值影响mask的历史限制、原四域开发曝光均保留。源SOH仅监督，B是本步虚拟留出而非整个训练史未见来源。',
        '数值验收、完整selected/resume/optimizer/RNG、scaler绑定、初始化和逐电池预测/标签/mask留授权私有工件；GitHub仅共享代码、配置、测试、聚合报告及脱敏身份。完成本轮后停止，不自动追加第三种子、步长网格、其他骨干或Group DRO。','']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')


if __name__=='__main__':generate()
