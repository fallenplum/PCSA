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
CONTRASTS={'FLOW_VS_STATIC':('MQ-FLOW','MQ-STATIC'),'FLOW_VS_PM16':('MQ-FLOW','PM16'),
    'STATIC_VS_PM16':('MQ-STATIC','PM16'),'FLOW_VS_AQ':('MQ-FLOW','PA16-QUERY'),
    'STATIC_VS_AQ':('MQ-STATIC','PA16-QUERY')}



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
                primary=name=='FLOW_VS_STATIC' and metric=='MAPE',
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
    assert sum(len(v) for v in table.cells('MQ-FLOW',SEEDS).values())==337
    intervals=matched_intervals(table)
    diagnostics=[];gradients=[]
    for u in units:
        if u['action']!='new_train':continue
        v=c.read(c.PUBLIC/'query_usage'/(u['name']+'.json'))
        common=dict(unit=u['name'],arm=u['arm'],fold=u['fold'],seed=u['seed'])
        diagnostics.append(dict(common,source_cells=v['source_cells'],query_paths=v['gradient_checks']))
        fit=c.read(c.PUBLIC/'fits'/(u['name']+'.json'))
        gradients.extend(dict(common,optimizer_update=r['optimizer_update'],**r['norms']) for r in fit['query_gradient_diagnostics'])
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_SEED',per_seed),('PER_DOMAIN',domain),('WINDOW_RESULTS',windows),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PAIRED_CELL_GAINS',contrasts),('NEAR_FAR_SAME_CELL',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('DOMAIN_REMOVAL_SENSITIVITY',removals),('COMPUTE_LEDGER',ledger),('COST',cost),
        ('TRAINING_QUERY_GRADIENTS',gradients)]:csv_write(name,rows)
    c.write(c.PUBLIC/'FIT_LEDGER.json',dict(new_fits=[r for r in ledger if not r['reused']],reused=[r for r in ledger if r['reused']],
        new_teacher_fits=0,new_EM_iterations=0,new_student_fits=16,reused_selected=16))
    c.write(c.PUBLIC/'PRIMARY_COMPARISON.json',dict(primary='FLOW_VS_STATIC_MAPE',intervals=intervals,other_intervals_exploratory=True))
    csv_write('TRAINING_LEDGER',ledger);csv_write('COMPUTE_COST',cost);csv_write('LEAVE_ONE_DOMAIN_SENSITIVITY',removals)
    write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger)
    replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=32,main_prediction_archives=64,
        independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+replays),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+replays),
        source_validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in replays),
        source_restore_maximum_encoded_difference=max((r['source_prediction_difference'] or {}).get('maximum_encoded_difference',0.) for r in replays),optimizer_updates=0))
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=16,reused_units=16,evaluation_units=32,
        new_successful_updates=sum(r['new_successful_updates'] for r in ledger),failed_training=0,unstarted_training=0,
        reconstruction_AdamW_materializations=sum(r['recovery_materializations'] for r in ledger if not r['reused']),
        debug_optimizer_updates=0,diagnostic_optimizer_updates=0,target_used_for_selection=False,new_teacher_fits=0,new_EM_iterations=0)
    assert status['new_successful_updates']<=64000
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]+[c.REPORT/'FINAL_RESEARCH_ANSWER.md']
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,source_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('MQ_16_FITS_32_EVALUATIONS_COMPLETE_VERIFIED',flush=True)
    return intervals

def write_report(primary,per_seed,intervals,contrasts,joint,diagnostics,ledger):
    def risk(arm,role='target'):
        return next(r for r in primary if (r['group'],r['arm'],r['role'])==('MATCHED_TWO',arm,role))
    total=sum(r['new_successful_updates'] for r in ledger)
    lines=['**Mode-Query Flow V1：16次新训练及32个评价单元完整完成。**','',
        f'新增训练16/16、失败0、未启动0；成功AdamW更新{total}/64000。复用Linux PM16及A-Q各8个selected；教师拟合0、额外调试优化0。两新臂各99845参数，读取器5136，真正删除原5816参数的state_projection。','',
        '只替换初态构造：MQ-STATIC使用普通可学习模式查询；MQ-FLOW增加同索引预测速率的固定连续查询编码。共同PM16初值、VIQ、mask、划分、source验证选择、原BOTH损失和预算保持。共同模块端到端训练，训练后的数值anchor、速率和编码器并非固定。','',
        '|模型|四域宏MAPE %|native MAE|native RMSE|全电池等权MAPE %|source宏MAPE %|','|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=risk(arm);s=risk(arm,'source')
        lines.append(f"|{arm}|{r['MAPE']:.6f}|{r['MAE']:.9f}|{r['RMSE']:.9f}|{r['battery_equal_MAPE']:.6f}|{s['MAPE']:.6f}|")
    lines+=['','|比较：control−candidate|MAPE差 pp|95%条件区间|native MAE差|native RMSE差|','|---|---:|---|---:|---:|']
    for name,v in intervals.items():
        q=v['MAPE'];lines.append(f"|{name}|{q['estimate']:+.6f}|[{q['lower']:+.6f},{q['upper']:+.6f}]|{v['MAE']['estimate']:+.9f}|{v['RMSE']['estimate']:+.9f}|")
    lines+=['','唯一主要比较是STATIC−FLOW的MAPE。其余区间为探索性。按同一电池先平均两个已拟合种子的风险，再固定域内配对bootstrap10000次，seed20261106，四臂共用抽样、四域等权。337块电池不是674个独立样本；区间不覆盖完整训练随机性、研发历史或新来源。','',
        '|比较|seed3407 MAPE差 pp|seed2024 MAPE差 pp|','|---|---:|---:|']
    seed_effects={}
    for name,(candidate,control) in CONTRASTS.items():
        v=[]
        for seed in SEEDS:
            def s(arm):return next(r for r in per_seed if (r['arm'],r['seed'],r['role'],r['window'])==(arm,seed,'target','full'))['MAPE']
            v.append(s(control)-s(candidate))
        seed_effects[name]=v;lines.append(f'|{name}|{v[0]:+.6f}|{v[1]:+.6f}|')
    lines+=['','|比较|域|电池|MAPE差 pp|MAE差|MAPE改善电池|','|---|---|---:|---:|---:|---:|']
    for r in contrasts:
        if (r['group'],r['role'],r['window'])==('MATCHED_TWO','target','full'):
            lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['MAPE_gain']:+.6f}|{r['MAE_gain']:+.9f}|{r['MAPE_improved_cells']}/{r['cells']}|")
    lines+=['','|比较|域|共同支持电池|近端MAE差|远端MAE差|近好远差|近差远好|','|---|---|---:|---:|---:|---:|---:|']
    for r in joint:
        if r['group']=='MATCHED_TWO':lines.append(f"|{r['comparison']}|{r['fold']}|{r['cells']}|{r['near_MAE_gain']:+.9f}|{r['far_MAE_gain']:+.9f}|{r['near_good_far_bad']}|{r['near_bad_far_good']}|")
    lines+=['','近端101–200、远端501–1000，主队列337、近远共同支持288。坐标是provided records，未认证为物理循环。全部六窗口、两种子、每域风险、水平/去均值残余MSE和四次删一域敏感性均保留；删域仅作描述，不改变主比较。','',
        '**三个独立判断。**']
    for label,name in [('实用性：FLOW对PM16','FLOW_VS_PM16'),('实用性：STATIC对PM16','STATIC_VS_PM16'),('速率联动增量：FLOW对STATIC','FLOW_VS_STATIC')]:
        q=intervals[name]['MAPE'];v=seed_effects[name]
        domains=[r for r in contrasts if (r['comparison'],r['group'],r['role'],r['window'])==(name,'MATCHED_TWO','target','full')]
        improved=sum(r['MAPE_improved_cells'] for r in domains);n=sum(r['cells'] for r in domains)
        good=sum(r['MAPE_gain']>0 for r in domains)
        lines.append(f"{label}：平均差{q['estimate']:+.6f} pp，区间[{q['lower']:+.6f},{q['upper']:+.6f}]；两种子差{v[0]:+.6f}/{v[1]:+.6f}，{good}/4域有利，{improved}/{n}块电池改善。正平均不等于无域/时距代价，跨零不构成等效证明。")
    with (c.PUBLIC/'QUERY_INTERVENTIONS.csv').open(encoding='utf-8') as f:interventions=list(csv.DictReader(f))
    selected=[r for r in interventions if (r['arm'],r['cutoff'],r['window'],r['source_domain'])==('MQ-FLOW','100','full','ALL')]
    lines+=['','|source冻结干预|折×种子单元|预测RMS均值（encoded）|anchor RMS|future residual RMS|source MAPE变化 pp|','|---|---:|---:|---:|---:|---:|']
    for mode in ('QUERY_REF','QUERY_ROLL1'):
        rows=[r for r in selected if r['intervention']==mode];assert len(rows)==8
        v=[np.mean([float(r[k]) for r in rows]) for k in ('prediction_RMS','anchor_RMS','future_residual_RMS','changed_minus_original_MAPE')]
        lines.append('|'+mode+'|8|'+'|'.join(f'{z:.9f}' for z in v)+'|')
    query=c.read(c.PUBLIC/'QUERY_GRADIENT_PATHS.json')
    flow_checks=[q for r in query['units'] if r['unit']['arm']=='MQ-FLOW' for q in r['source_query_path_checks']]
    static_checks=[q for r in query['units'] if r['unit']['arm']=='MQ-STATIC' for q in r['source_query_path_checks']]
    positive=sum(q['query_path_exists'] and q['finite'] and q['gradient_norm']>0 for q in flow_checks)
    lines += ['',f"机制作用：固定source小批次冻结H/c与真实Flow直接输入后，FLOW查询路径{positive}/{len(flow_checks)}个检查有有限非零预测梯度；STATIC查询路径存在数{sum(q['query_path_exists'] for q in static_checks)}/{len(static_checks)}。这证明的是计算依赖，不是因果贡献比例或机制必要性。",f"source诊断共{query['source_context_appearances']}次模型context、{query['unique_provided_ids']}个提供ID；重复context不作独立电池。",'QUERY_ACTIVATION保留每折/种子/前缀/模式的速率、相对初值log-rate、调制/查询范数、attention熵/有效长度、跨模式余弦与JS、状态饱和、原预测/残差/anchor对各状态模式的解析局部导数。QUERY_GRADIENT_PATHS保留首2步及每100步训练分组梯度，以及独立的source查询叶节点敏感度。',
        'QUERY_REF只把reader速率替换成未训练reference；QUERY_ROLL1只循环移位reader速率。二者保持H/c、真实未来lambda/mu不变，按新state正常重算anchor。它们不是重新训练STATIC，不保证分布内，也不证明物理模式对应；干预后的source误差改善不自动构成新模型。','',
        '**允许的研究结论与局限。**']
    main=intervals['FLOW_VS_STATIC']['MAPE'];practical=intervals['FLOW_VS_PM16']['MAPE'];static=intervals['STATIC_VS_PM16']['MAPE']
    if main['estimate']>0 and practical['estimate']>0:
        lines.append('FLOW在两个关键比较的平均方向有利；是否值得继续必须结合两种子、域/时距代价和机制作用，不由一个均值或注意力图宣布创新成立。本轮16次即结束。')
    elif main['estimate']>0:
        lines.append('速率联动相对STATIC有平均方向性信号，但FLOW尚未超过PM16；整体方法没有据此替换PM16的价值。')
    elif static['estimate']>0:
        lines.append('普通模式查询对PM16有平均方向性信号，但速率联动未进一步改善；接受STATIC控制结果，不修改频率、幅度、维度或损失挽救FLOW。')
    else:lines.append('本轮没有形成超过基座并支持速率联动的组合证据；保留原PM16及全部反例，不自动扩宽查询、调频率或补种子。')
    lines+=['不能写：mean/last已证明是瓶颈、恢复16个可辨识物理退化模式、快慢模式有固定历史语义、未知工况保证、Mamba不可替代、首次历史cross-attention或论文级理论突破。PM16比较含初态函数类与初始化差异；FLOW/STATIC同参数同初值，仍不能区分普通样本条件化、优化耦合和具体窄编码函数。',
        '优势：单一结构替换、精确容量控制、合法部署接口和可复算工件。风险：条件路径仍由mean/last构造、固定正弦查询函数可能欠表达、源域到目标域变化、训练随机性及历史曝光；上游phase mask含静态容量阈值的旧限制继续存在，共同处理不使风险自动消失。',
        'CATS已使用未来位置查询历史，HiPPO已研究历史压缩，Laplace Neural Operator已有极点/留数建模。候选差别仅是预测速率条件化的潜在模式初态读取，不将既有组件名称当作新颖性。详见LITERATURE_AND_BOUNDARY.md。',
        '对固定已保存工件与协议结果的置信度高；对真实电化学状态解释和未知来源推广的置信度低。本轮不新增骨干、教师、loss、种子或联合后续阶段。',
        '完整checkpoint、优化器/RNG、scaler、逐电池预测/标签/mask、详细attention与日志保留私有；公开仅代码、配置、测试、聚合结果及脱敏执行身份。']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')

