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
CONTRASTS={'RATE_VS_COND':('NC-COND','NC-RATE'),'GLOBAL_VS_COND':('NC-COND','NC-GLOBAL'),'PM16_VS_COND':('NC-COND','PM16'),'AQ_VS_COND':('NC-COND','PA16-QUERY')}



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
    rng=np.random.default_rng(20261107);means=[];replicates=[]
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
                coverage=.95,replicates=10000,bootstrap_seed=20261107,all_five_arms_share_draws=True,
                primary=name=='RATE_VS_COND' and metric=='MAPE',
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
    assert sum(len(v) for v in table.cells('NC-COND',SEEDS).values())==337
    intervals=matched_intervals(table)
    diagnostics=[c.read(c.PUBLIC/'clock_usage'/(u['name']+'.json')) for u in units if u['action']=='new_train']
    gradients=[dict(unit=u['name'],arm=u['arm'],fold=u['fold'],seed=u['seed'],**r) for u in units if u['action']=='new_train' for r in c.read(c.PUBLIC/'fits'/(u['name']+'.json'))['clock_gradient_diagnostics']]
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_SEED',per_seed),('PER_DOMAIN',domain),('WINDOW_RESULTS',windows),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PAIRED_CELL_GAINS',contrasts),('NEAR_FAR_SAME_CELL',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('DOMAIN_REMOVAL_SENSITIVITY',removals),('COMPUTE_LEDGER',ledger),('COST',cost),
        ('TRAINING_ROUTE_GRADIENTS',gradients)]:csv_write(name,rows)
    c.write(c.PUBLIC/'FIT_LEDGER.json',dict(new_fits=[r for r in ledger if not r['reused']],reused=[r for r in ledger if r['reused']],
        new_teacher_fits=0,new_EM_iterations=0,new_student_fits=24,reused_selected=16))
    c.write(c.PUBLIC/'PRIMARY_COMPARISON.json',dict(primary='RATE_VS_COND_MAPE',intervals=intervals,other_intervals_exploratory=True))
    csv_write('TRAINING_LEDGER',ledger);csv_write('COMPUTE_COST',cost);csv_write('LEAVE_ONE_DOMAIN_SENSITIVITY',removals)
    write_clock_tables(diagnostics)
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
        debug_optimizer_updates=0,diagnostic_optimizer_updates=0,target_used_for_selection=False,new_teacher_fits=0,new_EM_iterations=0)
    for phase in ('source','source_replay','evaluate'):
        events=c.read(c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'))
        status[phase+'_failed_dispatch_attempts']=sum(r['event']=='EXIT' and not r['receipt_COMPLETE'] for r in events)
    status['physical_AdamW_operations_including_reconstruction']=status['new_successful_updates']+status['reconstruction_AdamW_materializations']
    assert status['new_successful_updates']<=96000
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]+[c.REPORT/'FINAL_RESEARCH_ANSWER.md']
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,source_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('NC_24_FITS_40_EVALUATIONS_COMPLETE_VERIFIED',flush=True)
    return intervals

def write_clock_tables(diagnostics):
    activation=[];risk=[]
    for value in diagnostics:
        u=value['unit'];a=value['activation'];base=dict(unit=u['name'],arm=u['arm'],fold=u['fold'],seed=u['seed'],source_cell_appearances=value['source_cells'])
        row=dict(base,encoder_forward_calls=value['encoder_forward_calls'],additional_encoder_calls=value['additional_diagnostic_encoder_calls'],
            gamma_mean=a['gamma']['mean'] if a['gamma'] else None,onset_mean=a['onset']['mean'] if a['onset'] else None,width_mean=a['width']['mean'] if a['width'] else None,
            nonaffinity_mean=a['fixed_grid_nonaffinity']['mean'],nonaffinity_median=a['fixed_grid_nonaffinity']['median'],affine_k_mean=a['fixed_grid_affine_k']['mean'],
            fixed_speed_min=a['fixed_grid_speed']['min'],fixed_speed_max=a['fixed_grid_speed']['max'],legal_speed_min=a['legal_speed']['min'],legal_speed_max=a['legal_speed']['max'],
            legal_nonaffine_fraction=a['legal_nonaffine_fraction']['mean'],onset_within_legal_span_cells=a['onset_within_legal_span_cells'],
            legal_transition_band_fraction=a['legal_transition_band_fraction']['mean'] if a['legal_transition_band_fraction'] else None,
            multiplier_min=a['rate_multipliers']['min'],multiplier_max=a['rate_multipliers']['max'])
        activation.append(row)
        for mode,item in value['interventions'].items():
            for window,scores in item['scoring'].items():
                original=value['interventions']['ORIGINAL']['scoring'][window]
                risk.append(dict(base,mode=mode,window=window,**{m:scores[m] for m in METRICS},cells=scores['cells'],points=scores['points'],
                    MAPE_change_from_original=scores['MAPE']-original['MAPE'] if scores['MAPE'] is not None else None,
                    MAE_change_from_original=scores['MAE']-original['MAE'] if scores['MAE'] is not None else None,
                    all_fixed_query_encoded_MAE=item['all_fixed_query_encoded_MAE'],legal_native_output_MAE=item['legal_native_output_MAE']))
    csv_write('SOURCE_CLOCK_ACTIVATION',activation);csv_write('SOURCE_FROZEN_READOUT_RISKS',risk)

def write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger):
    def risk(arm,role='target'):
        return next(r for r in primary if (r['group'],r['arm'],r['role'])==('MATCHED_TWO',arm,role))
    total=sum(r['new_successful_updates'] for r in ledger)
    lines=['**归一化非自治时钟 Flow V1：24次新训练、16个冻结基线、40个评价单元完整完成。**','',
        f'成功更新{total}/96000；新增教师、EM、内循环、超参搜索和调试优化更新均为0。24次source选模先封存，source缓存读出诊断后再统一target评分。四个目标域已有历史开发曝光。','',
        '保持原VIQ-only、provided-record坐标、PM16历史Mamba、mean/last池化、r16初态映射、BOTH监督与原点锚定。只比较未来非线性推进、同容量恒定模式速率修正和全局时钟。没有恢复观察SOH或metadata，也没有插入MQ reader。','',
        '|模型|参数|source MAPE %|target MAPE %|native MAE|native RMSE|电池等权MAPE %|','|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=risk(arm);s=risk(arm,'source');n=next(x['parameters'] for x in ledger if x['arm']==arm)
        lines.append(f"|{arm}|{n}|{s['MAPE']:.6f}|{r['MAPE']:.6f}|{r['MAE']:.9f}|{r['RMSE']:.9f}|{r['battery_equal_MAPE']:.6f}|")
    lines+=['','|比较：control−COND|MAPE差 pp|95%条件区间|native MAE差|native RMSE差|','|---|---:|---|---:|---:|']
    for name,v in intervals.items():
        r=v['MAPE'];lines.append(f"|{name}|{r['estimate']:+.6f}|[{r['lower']:+.6f},{r['upper']:+.6f}]|{v['MAE']['estimate']:+.9f}|{v['RMSE']['estimate']:+.9f}|")
    lines+=['','唯一主比较为RATE−COND；GLOBAL、PM16和A-Q比较为探索性。每电池先平均两个已拟合种子的风险，固定域内配对bootstrap10000次，seed20261107，五臂共享抽样。337块不扩为674个独立样本；区间不覆盖完整训练随机性、历史搜索或新域。','',
        '|比较|seed3407 MAPE差|seed2024 MAPE差|','|---|---:|---:|']
    seed_results={}
    for name,(candidate,control) in CONTRASTS.items():
        values=[]
        for seed in SEEDS:
            find=lambda arm:next(r for r in per_seed if (r['arm'],r['seed'],r['role'],r['window'])==(arm,seed,'target','full'))
            a,b=find(candidate),find(control);values.append(dict(seed=seed,MAPE_gain=b['MAPE']-a['MAPE'],MAE_gain=b['MAE']-a['MAE']))
        seed_results[name]=values;lines.append(f"|{name}|{values[0]['MAPE_gain']:+.6f}|{values[1]['MAPE_gain']:+.6f}|")
    lines+=['','|比较|域|电池|MAPE差 pp|native MAE差|MAPE改善电池|','|---|---|---:|---:|---:|---:|']
    for r in contrasts:
        if (r['group'],r['role'],r['window'])==('MATCHED_TWO','target','full'):
            lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['MAPE_gain']:+.6f}|{r['MAE_gain']:+.9f}|{r['MAPE_improved_cells']}/{r['cells']}|")
    lines+=['','|比较|域|近远共同支持|近端MAE差|远端MAE差|近好远差|近差远好|','|---|---|---:|---:|---:|---:|---:|']
    for r in joint:
        if r['group']=='MATCHED_TWO':lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['near_MAE_gain']:+.9f}|{r['far_MAE_gain']:+.9f}|{r['near_good_far_bad']}|{r['near_bad_far_good']}|")
    assert all(sum(r['cells'] for r in joint if r['comparison']==name and r['group']=='MATCHED_TWO')==288 for name in CONTRASTS)
    lines+=['','六窗口、MAPE/MAE/RMSE、水平MSE与去均值残余MSE，以及四次完整描述性删域均保留在聚合表中；不以较好窗口、删域或电池等权敏感性替换四域主指标。','',
        '|source作用量|8个selected的平均nonaffinity|平均gamma|平均过渡中心tau|平均宽度tau|','|---|---:|---:|---:|---:|']
    operation={}
    for arm in c.NEW_ARMS:
        use=[d['activation'] for d in diagnostics if d['unit']['arm']==arm];assert len(use)==8
        nonaffinity=float(np.mean([v['fixed_grid_nonaffinity']['mean'] for v in use]));operation[arm]=dict(mean_nonaffinity=nonaffinity,
            mean_legal_nonaffine_fraction=float(np.mean([v['legal_nonaffine_fraction']['mean'] for v in use])),
            min_speed=min(v['fixed_grid_speed']['min'] for v in use),max_speed=max(v['fixed_grid_speed']['max'] for v in use))
        if arm=='NC-RATE':lines.append(f'|{arm}|{nonaffinity:.7g}|NA（恒定模式速率）|NA|NA|')
        else:
            g,o,w=[float(np.mean([v[key]['mean'] for v in use])) for key in ('gamma','onset','width')]
            lines.append(f'|{arm}|{nonaffinity:.7g}|{g:+.7g}|{o:.7g}|{w:.7g}|')
    lines+=['','上述均值是8个拟合实例的描述，source上下文含重复电池，不作为独立样本CI。所有时钟性质与作用量只在source诊断。k仅由同一固定128查询网格上的模型T拟合，未使用标签、未来长度或有效支持。nonaffinity为连续量；另报告原网格与合法支持的速度、T/tau和非仿射数值偏离比例。','',
        'SOURCE_FROZEN_READOUT_RISKS给出原推进、identity、固定网格affine替代及RATE倍率恢复1的风险；全部复用同一次前缀编码的s、mu、lambda、anchor和raw参数。实际评分仍是原128查询插值后的合法dense支持。无标签位置的输出变化与误差分开列出；冻结干预不能替代重新训练的组间比较。','',
        '**三层研究判断。**']
    rate=intervals['RATE_VS_COND']['MAPE'];glob=intervals['GLOBAL_VS_COND']['MAPE'];pm=intervals['PM16_VS_COND']['MAPE'];aq=intervals['AQ_VS_COND']['MAPE']
    lines.append(f"1. 运算是否发生：COND平均nonaffinity={operation['NC-COND']['mean_nonaffinity']:.7g}，需结合支持内作用量与冻结affine读出一起判断，不能把gamma非零直接写成有效形状创新。")
    if rate['estimate']>0:
        mechanism='COND相对同容量RATE有主指标方向性增量。'
        if glob['estimate']<=0:mechanism+='GLOBAL相近或更好，尚不支持个体条件化必要。'
        else:mechanism+='COND均值也优于GLOBAL；GLOBAL参数更少，不能称严格等容量消融。'
    else:mechanism='COND未超过同容量RATE，当前结果不支持将收益归于非线性时钟推进。'
    lines.append('2. 机制相对增量：'+mechanism)
    if pm['estimate']>0 and aq['estimate']>0:
        practical='COND同时优于PM16和A-Q的主指标均值；证据强弱还须结合双种子方向、条件区间、逐域和近远端代价。仅保留候选，不自动追加训练。'
    elif pm['estimate']>0:practical='COND优于PM16均值，但未超过A-Q；当前工作模型优势有竞争基线边界，不宣布全面胜出。'
    else:practical='COND未超过PM16主指标均值，不替换基座；若仅超过较弱控制，保留有限机制线索。'
    lines.append('3. 工作模型改善：'+practical)
    lines+=['','数学测试支持T(0)=0、T初速为1、正速度和潜在凸组合边界；两时间组合必须用T(t2)−T(t1)，不能重启为T(t2−t1)。这些性质不保证SOH单调或精度；原非线性decoder本来能产生曲率和回升，也不能由source斜率描述断言PM16无法表达knee。',
        '此时钟只是VIQ条件下的预测坐标，不是已识别的电化学损伤、真实寿命或未来工况。保持上游phase mask静态容量阈值的既有披露，共享风险不自动抵消。','',
        '文献边界和实际核验范围见LITERATURE_BOUNDARIES.md：解析Flow、非自治解映射、输入条件时间变换及经验sigmoid退化建模均有先例，本轮不预设论文原创性。','',
        '执行身份和保存数组复算的置信度依据见独立复核；跨未知来源与物理机制的外推证据有限。source形态描述、诊断和最终报告不触发新网络、阈值、时钟边界、宽度、第四seed、额外训练或路由。']
    attempts={phase:sum(r['event']=='EXIT' and not r['receipt_COMPLETE'] for r in c.read(c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'))) for phase in ('source','source_replay','evaluate')}
    lines+=['',f"工程账本：正式拟合完成24/24，逻辑未完成0；source训练失败派发{attempts['source']}次，source回放失败派发{attempts['source_replay']}次，评价失败派发{attempts['evaluate']}次。恢复物化{sum(r['recovery_materializations'] for r in ledger if not r['reused'])}次，另行记录，不用最终任务成功掩盖尝试错误。",'未提供外部参考代码包，因此不声称复跑作者的原23项测试；本仓库独立实现的23项数学测试、分析边界测试与实际GPU接口验收分别登记。']
    c.write(c.PUBLIC/'RESEARCH_DECISION.json',dict(status='THREE_LEVEL_EVIDENCE_REVIEW',operation=operation,mechanism=mechanism,practical=practical,seed_directions=seed_results,intervals=intervals,
        source_shapes_do_not_prove_baseline_incapacity=True,physical_clock_identification_claim=False,full_training_randomness_covered=False,additional_training_dispatched=False))
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
