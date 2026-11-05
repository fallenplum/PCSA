"""Four-arm cross-record backbone by future-head attribution."""
import csv
from itertools import product
import numpy as np
from . import common as c
from .evaluate import verify_source_replay_seal,verify_analysis_lock
from scripts.common_flow_state_encoder_factorial import report as shared

ARMS=c.ARMS
SEEDS=(3407,2024)
GROUPS={'MATCHED_TWO':SEEDS,'SEED3407':(3407,),'SEED2024':(2024,)}
WINDOWS=shared.WINDOWS
METRICS=shared.METRICS


def csv_write(name,rows):
    assert rows
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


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
                unit=self.units[(arm,seed,fold)]
                key=(unit['name'],role)
                if key not in self.cache:
                    self.cache[key]=c.read(c.PRIVATE/'evaluations'/unit['name']/(role+'_cells.json'))
                selected=[r for r in self.cache[key] if r['window']==window]
                run={r['battery_id']:r for r in selected}
                assert len(run)==len(selected)
                runs.append(run)
            assert all(set(run)==set(runs[0]) for run in runs)
            result[fold]={}
            for name in sorted(runs[0]):
                assert len({run[name]['points'] for run in runs})==1
                assert len({run[name]['domain'] for run in runs})==1
                result[fold][name]=dict(points=runs[0][name]['points'],domain=runs[0][name]['domain'],
                    **{metric:shared.mean([run[name][metric] for run in runs]) for metric in METRICS})
        return result



CONTRASTS={'G_M':('PM16','PM16-QUERY'),'G_A':('PA16','PA16-QUERY'),'BACKBONE_FLOW':('PM16','PA16'),'BACKBONE_QUERY':('PM16-QUERY','PA16-QUERY')}


def matched_intervals(table):
    target={arm:table.cells(arm,SEEDS) for arm in ARMS}
    for arm in ARMS:shared.assert_matched(target[ARMS[0]],target[arm])
    rng=np.random.default_rng(20261105);means=[];replicates=[]
    for fold in c.FOLDS:
        names=sorted(target[ARMS[0]][fold]);n=len(names)
        values=np.array([[[target[arm][fold][name][metric] for metric in ('MAPE','MAE','RMSE')] for arm in ARMS] for name in names])
        indices=rng.integers(n,size=(10000,n));sample=np.empty((10000,4,3))
        for column in range(4):
            for metric in range(3):sample[:,column,metric]=values[:,column,metric][indices].mean(1)
        means.append(values.mean(0));replicates.append(sample)
    absolute=np.mean(means,axis=0);draws=np.mean(replicates,axis=0)
    position={arm:i for i,arm in enumerate(ARMS)}
    distributions={};estimates={}
    for name,(candidate,control) in CONTRASTS.items():
        distributions[name]=draws[:,position[control]]-draws[:,position[candidate]]
        estimates[name]=absolute[position[control]]-absolute[position[candidate]]
    distributions['I']=distributions['G_M']-distributions['G_A']
    estimates['I']=estimates['G_M']-estimates['G_A']
    result={}
    for name in distributions:
        result[name]={}
        for column,metric in enumerate(('MAPE','MAE','RMSE')):
            coverage=.975 if metric=='MAPE' and name in ('G_A','I') else .95
            alpha=(1-coverage)/2
            result[name][metric]=dict(status='COMPLETE',estimate=float(estimates[name][column]),lower=float(np.quantile(distributions[name][:,column],alpha)),upper=float(np.quantile(distributions[name][:,column],1-alpha)),coverage=coverage,replicates=10000,bootstrap_seed=20261105,all_four_arms_share_draws=True,sampling_unit='provided_battery_within_fixed_domain_after_same_cell_seed_risk_averaging',unknown_domain_or_full_training_randomness_coverage=False)
    return result


def interactions(table,seeds,role='target',window='full'):
    cells={a:table.cells(a,seeds,role,window) for a in ARMS}
    for arm in ARMS:shared.assert_matched(cells[ARMS[0]],cells[arm])
    rows=[]
    for fold in c.FOLDS:
        names=sorted(cells[ARMS[0]][fold]);row=dict(fold=fold,cells=len(names),points=sum(cells[ARMS[0]][fold][name]['points'] for name in names))
        for metric in ('MAPE','MAE','RMSE'):
            for arm in ARMS:row[c.MATRIX_LABEL[arm]+'_'+metric]=shared.mean([cells[arm][fold][name][metric] for name in names])
            gm=[cells['PM16-QUERY'][fold][n][metric]-cells['PM16'][fold][n][metric] for n in names]
            ga=[cells['PA16-QUERY'][fold][n][metric]-cells['PA16'][fold][n][metric] for n in names]
            row['G_M_'+metric]=shared.mean(gm);row['G_A_'+metric]=shared.mean(ga)
            row['I_'+metric]=shared.mean([x-y for x,y in zip(gm,ga)])
            row['positive_I_'+metric+'_cells']=sum(x>y for x,y in zip(gm,ga))
        rows.append(row)
    return rows


def flatten(prefix,value,row):
    if isinstance(value,dict):
        for key,item in value.items():flatten(prefix+'_'+key if prefix else key,item,row)
    else:row[prefix]=value


def diagnostic_report():
    from .diagnostic import verify_seal
    seal=verify_seal();units=[u for u in c.units() if u['arm'] in ('PM16','PA16')]
    receipts={u['name']:c.read(c.PUBLIC/'source_flow_timescales'/(u['name']+'.json')) for u in units};rows=[]
    for unit in units:
        value=receipts[unit['name']]
        if value['status']=='NA':
            rows.append(dict(unit=unit['name'],matrix_arm=c.MATRIX_LABEL[unit['arm']],fold=unit['fold'],seed=unit['seed'],window='NA',status='NA',reason=value['reason']))
            continue
        aggregate=value['aggregates']
        for window,stats in aggregate['windows'].items():
            row=dict(unit=unit['name'],matrix_arm=c.MATRIX_LABEL[unit['arm']],fold=unit['fold'],seed=unit['seed'],window=window,status='COMPLETE',source_cells=value['source_cells'])
            flatten('lambda',aggregate['lambda_distribution'],row);flatten('record_scale',aggregate['characteristic_record_scale_1000_over_lambda'],row);flatten('',stats,row);rows.append(row)
    csv_write('SOURCE_FLOW_TIMESCALES',rows)
    c.write(c.PUBLIC/'SOURCE_FLOW_TIMESCALES.json',dict(status='SEALED_SOURCE_ONLY',seal_sha256=c.sha(c.PUBLIC/'SOURCE_FLOW_DIAGNOSTICS_SEALED.json'),units=receipts,optimization_updates=0,new_target_arrays_used=0,physical_identification=False))
    return receipts


def generate():
    lock=c.verify_lock();verify_analysis_lock();verify_source_replay_seal()
    units=c.units();assert len(units)==32
    table=Tables(units);receipts={u['name']:c.read(c.PUBLIC/'evaluation_receipts'/(u['name']+'.json')) for u in units}
    bindings=c.read(c.PRIVATE/'REUSE_BINDINGS.json');ledger=[];per_domain=[];source_details=[];cost=[]
    for unit in units:
        receipt=receipts[unit['name']];assert receipt['status']=='COMPLETE' and receipt['unit']==unit and not receipt['target_used_for_selection']
        assert receipt['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        fit_path=c.PUBLIC/'fits'/(unit['name']+'.json') if unit['action']=='new_train' else bindings[unit['name']]['fit_receipt_path']
        fit=c.read(fit_path);init=lock['initializations'][unit['arm']+'/'+str(unit['seed'])]
        assert fit['build']['initial_state_sha256']==init['initial_state_sha256']
        ledger.append(dict(unit=unit['name'],arm=unit['arm'],matrix_arm=c.MATRIX_LABEL[unit['arm']],fold=unit['fold'],seed=unit['seed'],reused=unit['action']=='reuse',new_successful_updates=fit['successful_updates'] if unit['action']=='new_train' else 0,original_successful_updates=fit['successful_updates'],selected_update=fit['selected_update'],attempts=fit['attempts'],amp_skips=fit.get('amp_skips'),recovery_materializations=fit['recovery']['materialized'],parameters=fit['build']['parameters'],active_parameters=fit['build']['active_parameters'],initial_state_sha256=init['initial_state_sha256'],fit_receipt_sha256=c.sha(fit_path),source_selected_point_MAPE=fit['source_validation']['full']['point_MAPE']))
        cost.append(dict(unit=unit['name'],matrix_arm=c.MATRIX_LABEL[unit['arm']],fold=unit['fold'],seed=unit['seed'],reused=unit['action']=='reuse',parameters=fit['build']['parameters'],decoder_parameters=1144 if unit['arm'].endswith('-QUERY') else 1152,active_parameters=fit['build']['active_parameters'],successful_updates=fit['successful_updates'],selected_update=fit['selected_update'],attempts=fit['attempts'],amp_skips=fit.get('amp_skips'),recovery_materializations=fit['recovery']['materialized'],training_seconds=fit['training_seconds'],validation_seconds=fit['validation_seconds'],shared_training_seconds_per_update=fit['training_seconds']/fit['successful_updates'],cuda_event_seconds=fit.get('cuda_event_seconds'),cuda_event_scope=fit.get('cuda_event_scope'),peak_gpu_allocated_bytes=fit.get('peak_gpu_allocated_bytes'),peak_gpu_reserved_bytes=fit.get('peak_gpu_reserved_bytes'),main_forward_microbatches=fit.get('training_main_forward_microbatches'),auxiliary_forward_microbatches=fit.get('training_auxiliary_forward_microbatches'),main_future_label_presentations=fit.get('main_future_label_presentations'),auxiliary_future_label_presentations=fit.get('auxiliary_future_label_presentations'),exclusive_algorithm_speed_claim=False))
        for role,block in receipt['outputs'].items():
            assert c.sha(c.PRIVATE/'evaluations'/unit['name']/(role+'.npz'))==block['archive_sha256']
            for window,score in block['scoring'].items():
                per_domain.append(dict(arm=unit['arm'],matrix_arm=c.MATRIX_LABEL[unit['arm']],fold=unit['fold'],seed=unit['seed'],role=role,window=window,cells=score['cells'],points=score['points'],point_MAPE=score['point_MAPE'],**{metric:score[metric] for metric in METRICS}))
                if role=='source':source_details.extend(dict(arm=unit['arm'],matrix_arm=c.MATRIX_LABEL[unit['arm']],context=unit['fold'],seed=unit['seed'],window=window,source_domain=domain,**value) for domain,value in score['sources'].items())
    per_seed=[]
    for arm,seed,role,window in product(ARMS,SEEDS,('source','target'),WINDOWS):
        rows=[r for r in per_domain if (r['arm'],r['seed'],r['role'],r['window'])==(arm,seed,role,window)];assert len(rows)==4
        per_seed.append(dict(arm=arm,matrix_arm=c.MATRIX_LABEL[arm],seed=seed,role=role,window=window,**{m:shared.mean([r[m] for r in rows]) for m in METRICS}))
    primary=[];windows=[]
    for group,seeds in GROUPS.items():
        for arm,role,window in product(ARMS,('source','target'),WINDOWS):
            risks=[r for r in per_seed if r['arm']==arm and r['seed'] in seeds and r['role']==role and r['window']==window]
            cells=table.cells(arm,seeds,role,window)
            row=dict(group=group,arm=arm,matrix_arm=c.MATRIX_LABEL[arm],role=role,window=window,cell_appearances=sum(len(d) for d in cells.values()),**{m:shared.mean([r[m] for r in risks]) for m in METRICS},**{'battery_equal_'+m:shared.mean([r[m] for d in cells.values() for r in d.values()]) for m in ('MAPE','MAE','RMSE')})
            windows.append(row)
            if window=='full':primary.append(row)
    domain_i=[];contrast_rows=[];removals=[];joint=[];warnings=[]
    for group,seeds in GROUPS.items():
        for role,window in product(('source','target'),WINDOWS):
            domain_i.extend(dict(group=group,role=role,window=window,**row) for row in interactions(table,seeds,role,window))
        for name,(candidate,control) in CONTRASTS.items():
            for role in ('source','target'):
                contrast_rows.extend(dict(comparison=name,group=group,role=role,**r) for r in shared.differences(table,candidate,control,seeds,role=role))
            for row in shared.joint_windows(table,candidate,control,seeds):
                joint.append(dict(comparison=name,group=group,**row))
                for window,metric in product(('near','far1000'),('MAPE','MAE','RMSE')):
                    warnings.append(dict(comparison=name,group=group,fold=row['fold'],window=window,metric=metric,cells=row['cells'],points=row[window+'_points'],control=row[window+'_control_'+metric],candidate=row[window+'_candidate_'+metric],absolute_increase=row[window+'_'+metric+'_absolute_increase'],relative_degradation=row[window+'_'+metric+'_relative_degradation'],over5pct_warning=row[window+'_'+metric+'_over5pct_warning']))
        rows=[r for r in domain_i if r['group']==group and r['role']=='target' and r['window']=='full']
        for omitted in c.FOLDS:
            remaining=[r for r in rows if r['fold']!=omitted]
            removals.append(dict(group=group,descriptively_omitted_domain=omitted,**{name+'_'+metric:shared.mean([r[name+'_'+metric] for r in remaining]) for name in ('G_M','G_A','I') for metric in ('MAPE','MAE','RMSE')}))
    intervals=matched_intervals(table)
    historical=c.read(c.HISTORY_PUBLIC/'HEAD_EFFECT.json')
    for field in ('estimate','lower','upper'):
        assert abs(intervals['G_M']['MAPE'][field]-historical['intervals']['MAPE'][field])<1e-10
    assert sum(len(d) for d in table.cells('PM16',SEEDS).values())==337
    source=table.cells('PM16',SEEDS,'source');assert sum(len(d) for d in source.values())==191 and len({n for d in source.values() for n in d})==56
    for name,rows in [('PRIMARY_RESULTS',primary),('WINDOW_RESULTS',windows),('PER_SEED',per_seed),('PER_DOMAIN',per_domain),('SOURCE_DOMAIN_DETAILS',source_details),('TRAINING_LEDGER',ledger),('COMPUTE_COST',cost),('PER_DOMAIN_INTERACTION',domain_i),('PAIRED_CELL_GAINS',contrast_rows),('DOMAIN_REMOVAL_SENSITIVITY',removals),('NEAR_FAR_SAME_CELL',joint),('DOMAIN_WINDOW_RISKS',warnings)]:csv_write(name,rows)
    c.write(c.PUBLIC/'PAIRED_INTERVALS.json',dict(new_primary_MAPE=['G_A','I'],primary_coverage_each=.975,nominal_family_coverage_for_these_two_fixed_comparisons=.95,historical_GM_coverage=.95,all_four_arms_share_resampling=True,bootstrap_seed=20261105,intervals=intervals,source_bootstrap_performed=False))
    c.write(c.PUBLIC/'M_HEAD_EFFECT_HISTORICAL.json',dict(status='RECOMPUTED_MATCHES_KNOWN_EVIDENCE',original_effect_sha256=c.sha(c.HISTORY_PUBLIC/'HEAD_EFFECT.json'),not_new_independent_evidence=True,intervals=intervals['G_M']))
    for name,contrast in [('PA_HEAD_EFFECT','G_A'),('INTERACTION','I')]:
        c.write(c.PUBLIC/(name+'.json'),dict(comparison=contrast,intervals=intervals[contrast],per_domain=[r for r in domain_i if r['group']=='MATCHED_TWO' and r['role']=='target' and r['window']=='full'],seed_and_source_directions=[r for r in domain_i if r['group']!='MATCHED_TWO' and r['window']=='full'],positive_interaction_alone_is_insufficient=True))
    diagnostics=diagnostic_report()
    _write_report(primary,per_seed,domain_i,intervals,joint,warnings,cost,diagnostics,removals)
    replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=32,main_prediction_archives=64,independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+replays),maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+replays),source_restore_maximum_encoded_difference=max(r['source_prediction_difference']['maximum_encoded_difference'] for r in replays),source_validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in replays),diagnostic_units=len(diagnostics),optimizer_updates=0))
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=8,reused_units=24,evaluation_units=32,new_successful_updates=sum(r['new_successful_updates'] for r in ledger),failed_training=0,unstarted_training=0,debug_optimizer_updates=0,target_used_for_selection=False)
    assert status['new_successful_updates']<=32000;c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]+[c.REPORT/'FINAL_RESEARCH_ANSWER.md']
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,source_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),source_diagnostic_seal_sha256=c.sha(c.PUBLIC/'SOURCE_FLOW_DIAGNOSTICS_SEALED.json'),outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('BACKBONE_FLOW_FACTORIAL_CLOSURE_COMPLETE_VERIFIED',flush=True)
    return intervals

def _write_report(primary,per_seed,domain_i,intervals,joint,warnings,cost,diagnostics,removals):
    target={r['arm']:r for r in primary if r['group']=='MATCHED_TWO' and r['role']=='target'}
    source={r['arm']:r for r in primary if r['group']=='MATCHED_TWO' and r['role']=='source'}
    interaction=intervals['I']['MAPE'];ga=intervals['G_A']['MAPE'];gm=intervals['G_M']['MAPE']
    if interaction['upper']<0:
        decision='Attention下的Flow增量更大。保留绝对风险与两个骨干的实际收益，当前交互方向不支持Mamba特有协同。'
    elif interaction['lower']>0:
        decision='Mamba下的Flow增量更大。该条件依赖线索还需结合绝对风险、source、种子及来源集中度解释。'
    else:
        decision='交互区间跨零，当前证据没有清晰区分两个跨记录骨干的Flow增量。区间跨零未证明无交互或严格等价。'
    if gm['estimate']>0 and ga['estimate']>0:
        decision+=' 两骨干均有正的总体Flow点估计。'
    lines=['**跨记录骨干×未来预测头四格闭合报告**','',decision,'',
        '新增A-Q8次，固定复用M-F/M-Q/A-F共24个selected，统一核心评价32单元。M-F与A-F分别为原Linux PM16与PA16，M-Q为已完成PM16-QUERY，A-Q为本轮PA16-QUERY。四臂全部保留共同循环内局部Mamba前端，骨干比较范围是跨记录条件编码器。','',
        '部署输入仍为前100条provided records的VIQ与point_mask。原四目标、其余九来源的source、合法future/anchor支持、train-only scaler、128个101–5000整数query及dense插值保持认证身份。源SOH用于监督，起点为模型学习anchor。',
        '训练保持原点权encoded MSE与BOTH多前缀组合，K100主前向加独立K40/60/80辅助前向，辅助系数0.25。标签索引不移动，tau=(实际query−K)/1000。原source K100完整轨迹native点MAPE选择与早停规则继续执行。','',
        '|矩阵格|目标四域MAPE %|native MAE|native RMSE|电池等权MAPE %|source宏MAPE %|',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=target[arm];lines.append(f"|{c.MATRIX_LABEL[arm]}|{r['MAPE']:.6f}|{r['MAE']:.9f}|{r['RMSE']:.9f}|{r['battery_equal_MAPE']:.6f}|{source[arm]['MAPE']:.6f}|")
    lines+=['','G_M=R(M-Q)−R(M-F)，G_A=R(A-Q)−R(A-F)，I=G_M−G_A。G_M/G_A正值有利于对应Flow，I正值表示Mamba的Flow增量更大。','',
        '|比较|MAPE差 pp|条件区间|native MAE差|native RMSE差|','|---|---:|---|---:|---:|']
    for name in ('G_M','G_A','I','BACKBONE_FLOW','BACKBONE_QUERY'):
        item=intervals[name]['MAPE'];lines.append(f"|{name}|{item['estimate']:+.6f}|{100*item['coverage']:.1f}% [{item['lower']:+.6f}, {item['upper']:+.6f}]|{intervals[name]['MAE']['estimate']:+.9f}|{intervals[name]['RMSE']['estimate']:+.9f}|")
    lines+=['','新增主MAPE比较为G_A和I，各用97.5%条件区间。固定四域内按提供电池配对bootstrap10000次，seed20261105，先平均同电池两个种子的风险，同一抽样用于全部四臂。两项比较的名义95%家族控制仅限这一固定队列和预登记比较，未补偿历史研发搜索。',
        'G_M的原95%结果作为已知历史证据单列，并在本矩阵中复算核对。MAE/RMSE、两个骨干效应及窗口为探索性。骨干效应正值表示跨记录Mamba风险较低。四目标已有开发曝光，区间未覆盖完整训练随机性或新来源。','',
        '|目标域|电池数|M-F MAPE|M-Q MAPE|A-F MAPE|A-Q MAPE|G_M pp|G_A pp|I pp|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in domain_i:
        if (row['group'],row['role'],row['window'])==('MATCHED_TWO','target','full'):
            lines.append(f"|{row['fold']}|{row['cells']}|{row['M-F_MAPE']:.6f}|{row['M-Q_MAPE']:.6f}|{row['A-F_MAPE']:.6f}|{row['A-Q_MAPE']:.6f}|{row['G_M_MAPE']:+.6f}|{row['G_A_MAPE']:+.6f}|{row['I_MAPE']:+.6f}|")
    lines+=['','|种子/队列|G_M MAPE差|G_A MAPE差|I MAPE差|I native MAE差|','|---|---:|---:|---:|---:|']
    for group in ('SEED3407','SEED2024'):
        for role in ('source','target'):
            rows=[r for r in domain_i if (r['group'],r['role'],r['window'])==(group,role,'full')]
            lines.append(f"|{group}/{role}|{shared.mean([r['G_M_MAPE'] for r in rows]):+.6f}|{shared.mean([r['G_A_MAPE'] for r in rows]):+.6f}|{shared.mean([r['I_MAPE'] for r in rows]):+.6f}|{shared.mean([r['I_MAE'] for r in rows]):+.9f}|")
    lines+=['','正交互需要同时看绝对四风险，较弱Query控制也会扩大交互。新训练与既有模型均联合优化编码器和预测头，公共初值相同没有固定训练后的编码表示。',
        '主队列337块。source191次context出现来自56个提供ID，未作191次独立电池bootstrap。每域每seed绝对风险、胜负数量、四次完整删一域敏感性均在附表保存。各臂最差目标域为'+'，'.join(c.MATRIX_LABEL[a]+' '+max([r for r in domain_i if (r['group'],r['role'],r['window'])==('MATCHED_TWO','target','full')],key=lambda r:r[c.MATRIX_LABEL[a]+'_MAPE'])['fold'] for a in ARMS)+'。','',
        '近101–200与远501–1000沿原同电池交集比较。下面两个Flow增量均给出near/far MAE差及支持，正值有利于Flow。','',
        '|比较|域|共同电池|近端MAE差|远端MAE差|均好|均坏|近好远坏|近坏远好|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in joint:
        if row['group']=='MATCHED_TWO' and row['comparison'] in ('G_M','G_A'):
            lines.append(f"|{row['comparison']}|{row['fold']}|{row['cells']}|{row['near_MAE_gain']:+.9f}|{row['far_MAE_gain']:+.9f}|{row['both_improved']}|{row['both_worse']}|{row['near_good_far_bad']}|{row['near_bad_far_good']}|")
    lines+=['','逐域超过5%的Flow窗口恶化与native基数一起保留。窗口为provided record坐标。','',
        '|比较/组|域|窗口|共同电池|Query MAE|Flow MAE|绝对增加|相对恶化|','|---|---|---|---:|---:|---:|---:|---:|']
    for row in warnings:
        if row['comparison'] in ('G_M','G_A') and row['metric']=='MAE' and row['over5pct_warning']:
            rel=f"{100*row['relative_degradation']:.2f}%" if row['relative_degradation'] is not None else 'N/A'
            lines.append(f"|{row['comparison']}/{row['group']}|{row['fold']}|{row['window']}|{row['cells']}|{row['control']:.9f}|{row['candidate']:.9f}|{row['absolute_increase']:+.9f}|{rel}|")
    lines+=['','**固定source时间尺度诊断。** 每个M-F/A-F selected与source恢复预测共用一次microbatch8有界遍历，K100、原128query。只对局部decoder输入求导，s、mu、anchor保持固定，没有优化器更新。query分布使用原source-validation loss_mask在固定query上的合法支持，dense误差与变化率使用原score_mask及既有native评分下限。',
        'lambda是tau坐标的逆尺度，1000/lambda的单位是provided records，r16是潜在坐标数。局部lambda偏导为−tau·exp(−lambda·tau)·(s−mu)·grad D，native偏导乘0.2。native预测变化率还按每record除1000。它们各自有明确计算图含义。','',
        '|Flow格|完成单元|lambda中位数范围|特征记录尺度中位数范围|远段衰减<0.01比例范围|远段native局部lambda偏导绝对均值范围|','|---|---:|---|---|---|---|']
    for arm in ('PM16','PA16'):
        rows=[r for r in diagnostics.values() if r['unit']['arm']==arm and r['status']=='COMPLETE']
        def span(values):return f"[{min(values):.7g}, {max(values):.7g}]" if values else 'N/A'
        rates=[r['aggregates']['lambda_distribution']['p50'] for r in rows]
        scales=[r['aggregates']['characteristic_record_scale_1000_over_lambda']['p50'] for r in rows]
        far=[r['aggregates']['windows']['far'] for r in rows]
        decay=[r['decay_fraction_below_001'] for r in far if r['decay_fraction_below_001'] is not None]
        sensitivity=[r['partial_lambda_sensitivity_native']['mean_absolute'] for r in far if r['partial_lambda_sensitivity_native']['count']]
        lines.append(f"|{c.MATRIX_LABEL[arm]}|{len(rows)}|{span(rates)}|{span(scales)}|{span(decay)}|{span(sensitivity)}|")
    lines+=['','表中的范围是各单元统计量的范围。完整lambda/记录尺度/衰减/局部偏导分位数、近中远尾段analytic变化率、dense相邻有效点变化率和误差支持均在SOURCE_FLOW_TIMESCALES保存。缺失checkpoint单元记录NA。',
        '固定lambda>0意味着状态在无限时间趋向mu，但有限501–1000窗口是否已接近极限，需要结合实际慢分量与decoder敏感度。衰减分量比例、读出敏感度与误差是不同观测量，较平滑输出没有自动成为更准确预测。非线性D仍可改变曲线形状。该source诊断没有从目标MATR错误反推饱和原因。','',
        '|矩阵格|参数|头参数|平均训练秒/成功更新|平均Torch峰值分配MiB|','|---|---:|---:|---:|---:|']
    for arm in ARMS:
        rows=[r for r in cost if r['matrix_arm']==c.MATRIX_LABEL[arm]]
        allocated=[r['peak_gpu_allocated_bytes']/2**20 for r in rows if r['peak_gpu_allocated_bytes'] is not None]
        memory=f"{shared.mean(allocated):.3f}" if allocated else 'N/A'
        lines.append(f"|{c.MATRIX_LABEL[arm]}|{rows[0]['parameters']}|{rows[0]['decoder_parameters']}|{shared.mean([r['shared_training_seconds_per_update'] for r in rows]):.6f}|{memory}|")
    lines+=['','这些时间包含共享GPU争用、主机排队与持久化开销，CUDA事件区间也包含主机队列间隙。参数接近没有保证相同完整FLOPs，当前计时属于本次共享资源执行记录。','',
        '新增训练8/8、固定复用24/24、统一评价32/32。全部source selected封存后完成32个source恢复身份核验及16个Flow诊断，再封存并统一评价目标。新增成功更新账本完整保留，上限32000，调试与诊断优化器更新均为0。selected、必要resume/optimizer/RNG、scaler身份、预测/标签/mask与局部诊断数组保存在授权私有位置。','',
        '优势是补齐四格的最后一格，并将已知Mamba头部收益与新Attention头部收益放到同电池风险和同一bootstrap抽样中比较。共同循环内局部Mamba、池化r16接口、BOTH监督及原source选择保持受控身份。',
        '局限包括历史目标曝光、有限种子、source选择与目标宏风险不完全对齐、头部特征映射/宽度/初始化和端到端优化差异。上游静态额定容量阈值参与phase mask的限制继续披露。该矩阵没有辨识真实电化学状态或证明整网Mamba不可替代。',
        'Neural Flows已有直接学习ODE解映射的思想，当前实验用于结构贡献归因。[Neural Flows](https://proceedings.neurips.cc/paper/2021/hash/b21f9f98829dea9a48fd8aaddc1f159d-Abstract.html)',
        'SSD建立SSM与特定注意力形式的联系，该联系没有直接给出本任务的协同结论。[Mamba-2/SSD](https://proceedings.mlr.press/v235/dao24a.html)',
        '共享预测函数和结构化基展开已有成熟先例。[N-BEATS](https://arxiv.org/html/1905.10437v4)','',decision,
        '本轮在补齐32单元矩阵、固定source诊断及完整报告后结束。既有PM16正结果和全部负结果均予保留。','']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')


if __name__=='__main__':generate()
