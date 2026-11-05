"""Preregistered five-arm scoring and four paired GEOM contrasts."""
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
CONTRASTS={'GEOM_VS_ISO':('PG-GEOM','PG-ISO'),'GEOM_VS_RAW':('PG-GEOM','PG-RAW'),
    'GEOM_VS_PM16':('PG-GEOM','PM16'),'GEOM_VS_AQ':('PG-GEOM','PA16-QUERY')}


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
    rng=np.random.default_rng(20261105);means=[];replicates=[]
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
                coverage=.95,replicates=10000,bootstrap_seed=20261105,all_five_arms_share_draws=True,
                primary=name=='GEOM_VS_ISO' and metric=='MAPE',
                sampling_unit='provided_battery_within_fixed_domain_after_seed_risk_average',
                full_training_randomness_or_new_domain_coverage=False)
    return result


def geometry_tables():
    from .diagnostic import verify_seal
    verify_seal();receipts={};usage=[];finite=[]
    for unit in c.units():
        if unit['action']!='new_train':continue
        r=c.read(c.PUBLIC/'geometry_usage'/(unit['name']+'.json'));receipts[unit['name']]=r
        common=dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],source_cells=r['source_cells'])
        row=dict(common,**r['component_cost'])
        for key,value in r['usage'].items():
            if isinstance(value,dict) and 'count' in value:
                row.update({key+'_'+k:v for k,v in value.items()})
            elif not isinstance(value,dict):row[key]=value
        for mode,block in r['counterfactual_source_risks'].items():
            for metric in ('MAPE','MAE','RMSE'):row[mode+'_frozen_source_'+metric]=block['scoring']['full'][metric]
        usage.append(row)
        for mode,block in r['finite_change'].items():
            item=dict(common,intervention=mode,trained_instance=unit['arm'],all16_fixed_probes_without_label_support=True)
            for key,value in block.items():
                if isinstance(value,dict):item.update({key+'_'+k:v for k,v in value.items()})
                else:item[key]=value
            finite.append(item)
    assert len(usage)==24 and len(finite)==72
    csv_write('GEOMETRY_USAGE',usage);csv_write('FINITE_CHANGE_CHECK',finite)
    c.write(c.PUBLIC/'GEOMETRY_USAGE.json',dict(status='SOURCE_ONLY_COMPLETE',units=receipts,
        independently_retrained_counterfactuals=False,optimizer_updates=0,new_target_arrays_used=0))
    return receipts


def resource_references(primary,per_seed,domains):
    risks={r['arm']:r for r in primary if (r['group'],r['role'])==('MATCHED_TWO','target')}
    g=risks['PG-GEOM'];b=risks['PM16']
    comparisons={name:risks[control]['MAPE']-g['MAPE'] for name,(_,control) in CONTRASTS.items()}
    per_seed_directions={}
    for name,(_,control) in CONTRASTS.items():
        per_seed_directions[name]={str(seed):next(r['MAPE'] for r in per_seed if (r['arm'],r['seed'],r['role'],r['window'])==(control,seed,'target','full'))-next(r['MAPE'] for r in per_seed if (r['arm'],r['seed'],r['role'],r['window'])==('PG-GEOM',seed,'target','full')) for seed in SEEDS}
    nonworsening={name:sum(row['gain_MAPE']>=0 for row in domains if row['comparison']==name and (row['group'],row['role'],row['window'])==('MATCHED_TWO','target','full')) for name in CONTRASTS}
    checks=dict(GEOM_beats_ISO=comparisons['GEOM_VS_ISO']>0,GEOM_beats_RAW=comparisons['GEOM_VS_RAW']>0,
        PM16_relative_MAPE_reduction_at_least_2pct=(b['MAPE']-g['MAPE'])/b['MAPE']>=.02,
        PM16_native_MAE_reduction_at_least_00005=b['MAE']-g['MAE']>=.0005,
        both_seed_macro_improvement_vs_PM16=all(v>0 for v in per_seed_directions['GEOM_VS_PM16'].values()),
        at_least_three_PM16_domains_nonworsening=nonworsening['GEOM_VS_PM16']>=3)
    return dict(checks=checks,all_references_met=all(checks.values()),per_seed_MAPE_gains=per_seed_directions,
        nonworsening_domain_counts=nonworsening,PM16_relative_MAPE_reduction=(b['MAPE']-g['MAPE'])/b['MAPE'],
        PM16_native_MAE_reduction=b['MAE']-g['MAE'],not_a_paper_acceptance_rule=True,
        both_seed_reference_baseline='PM16; all_other_seed_contrasts_also_reported',does_not_cancel_any_registered_fit=True)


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
            initial_state_sha256=init['initial_state_sha256'],fit_receipt_sha256=c.sha(fit_path),source_selected_point_MAPE=fit['source_validation']['full']['point_MAPE']))
        row=dict(common,parameters=fit['build']['parameters'],successful_updates=fit['successful_updates'],selected_update=fit['selected_update'],
            attempts=fit['attempts'],amp_skips=fit['amp_skips'],recovery_materializations=fit['recovery']['materialized'],
            training_seconds=fit['training_seconds'],validation_seconds=fit['validation_seconds'],
            shared_training_seconds_per_update=fit['training_seconds']/fit['successful_updates'],
            cuda_event_seconds=fit.get('cuda_event_seconds'),cuda_event_scope=fit.get('cuda_event_scope'),
            peak_gpu_allocated_bytes=fit.get('peak_gpu_allocated_bytes'),peak_gpu_reserved_bytes=fit.get('peak_gpu_reserved_bytes'),
            exclusive_speed_or_equal_FLOPs_claim=False)
        if unit['action']=='new_train':row.update(c.read(c.PUBLIC/'geometry_usage'/(name+'.json'))['component_cost'])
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
    assert sum(len(v) for v in table.cells('PG-GEOM',SEEDS).values())==337
    source=table.cells('PG-GEOM',SEEDS,'source')
    assert sum(len(v) for v in source.values())==191 and len({n for v in source.values() for n in v})==56
    intervals=matched_intervals(table);usage=geometry_tables();resource=resource_references(primary,per_seed,contrasts)
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_SEED',per_seed),('PER_DOMAIN',domain),('WINDOW_RESULTS',windows),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PAIRED_CELL_GAINS',contrasts),('NEAR_FAR_SAME_CELL',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('DOMAIN_REMOVAL_SENSITIVITY',removals),('TRAINING_LEDGER',ledger),('COST',cost)]:csv_write(name,rows)
    c.write(c.PUBLIC/'PRIMARY_COMPARISON.json',dict(primary='GEOM_VS_ISO_MAPE',intervals=intervals,resource_references=resource,
        only_first_MAPE_contrast_primary=True,secondary_intervals_exploratory=True))
    _write_report(primary,per_seed,intervals,resource,usage,joint,warnings,contrasts)
    replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=40,main_prediction_archives=80,
        independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+replays),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+replays),
        diagnostic_units=24,source_validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in replays),
        source_restore_maximum_encoded_difference=max((r['source_prediction_difference'] or {}).get('maximum_encoded_difference',0.) for r in replays),optimizer_updates=0))
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=24,reused_units=16,evaluation_units=40,
        new_successful_updates=sum(r['new_successful_updates'] for r in ledger),failed_training=0,unstarted_training=0,
        debug_optimizer_updates=0,diagnostic_optimizer_updates=0,target_used_for_selection=False)
    assert status['new_successful_updates']<=96000;c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]+[c.REPORT/'FINAL_RESEARCH_ANSWER.md']
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,source_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),
        geometry_diagnostic_seal_sha256=c.sha(c.PUBLIC/'SOURCE_GEOMETRY_DIAGNOSTICS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('PREDICTIVE_GEOMETRY_FLOW_COMPLETE_VERIFIED',flush=True)
    return intervals


def _write_report(primary,per_seed,intervals,resource,usage,joint,warnings,contrasts):
    target={r['arm']:r for r in primary if (r['group'],r['role'])==('MATCHED_TWO','target')}
    source={r['arm']:r for r in primary if (r['group'],r['role'])==('MATCHED_TWO','source')}
    gains={name:intervals[name]['MAPE']['estimate'] for name in intervals}
    lines=['**PG-Flow完整研究结果。** 三个新模型各完成8次训练，共24次。固定复用PM16和A-Q各8个selected，统一评价40个单元。',
        f"PG-GEOM对ISO的MAPE差为{gains['GEOM_VS_ISO']:+.6f} pp，对RAW为{gains['GEOM_VS_RAW']:+.6f} pp，对PM16为{gains['GEOM_VS_PM16']:+.6f} pp。正值表示GEOM较好。",'',
        '|模型|目标四域宏MAPE %|native MAE|native RMSE|电池等权MAPE %|source宏MAPE %|',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=target[arm];lines.append(f"|{c.MATRIX_LABEL[arm]}|{r['MAPE']:.6f}|{r['MAE']:.9f}|{r['RMSE']:.9f}|{r['battery_equal_MAPE']:.6f}|{source[arm]['MAPE']:.6f}|")
    lines+=['','|比较|MAPE差 pp|95%条件区间|native MAE差|native RMSE差|','|---|---:|---|---:|---:|']
    for name,block in intervals.items():
        r=block['MAPE'];lines.append(f"|{name}|{r['estimate']:+.6f}|[{r['lower']:+.6f}, {r['upper']:+.6f}]|{block['MAE']['estimate']:+.9f}|{block['RMSE']['estimate']:+.9f}|")
    lines+=['','唯一主要机制比较是GEOM对ISO的target四域宏MAPE。其余比较和指标为探索性，未作同时覆盖主张。先平均同电池两种子风险，再在固定四域内按提供电池配对bootstrap10000次，seed20261105，同一抽样用于全部五臂。区间条件于已拟合模型和已曝光开发域，不覆盖完整训练随机性、历史研发选择或未知来源。',
        '主队列337块。source191次context出现来自56个提供ID，没有按191块独立电池作bootstrap。source宏风险按每context来源等权后再平均context，与context内电池等权的对照表口径不同。','',
        '|目标种子|PM16|A-Q|PG-RAW|PG-ISO|PG-GEOM|','|---|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        row=[next(r for r in per_seed if (r['arm'],r['seed'],r['role'],r['window'])==(a,seed,'target','full'))['MAPE'] for a in ARMS]
        lines.append('|'+str(seed)+'|'+'|'.join(f'{x:.6f}' for x in row)+'|')
    lines+=['','|目标域|比较|电池|控制MAPE|GEOM MAPE|MAPE差 pp|改善电池|','|---|---|---:|---:|---:|---:|---:|']
    for row in contrasts:
        if (row['group'],row['role'],row['window'])==('MATCHED_TWO','target','full'):
            lines.append(f"|{row['fold']}|{row['comparison']}|{row['cells']}|{row['control_MAPE']:.6f}|{row['candidate_MAPE']:.6f}|{row['MAPE_gain']:+.6f}|{row['MAPE_improved_cells']}|")
    lines+=['','|比较|域|共同电池|近端MAE收益|远端MAE收益|均好|均坏|近好远坏|近坏远好|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in joint:
        if row['group']=='MATCHED_TWO':lines.append(f"|{row['comparison']}|{row['fold']}|{row['cells']}|{row['near_MAE_gain']:+.9f}|{row['far_MAE_gain']:+.9f}|{row['both_improved']}|{row['both_worse']}|{row['near_good_far_bad']}|{row['near_bad_far_good']}|")
    lines+=['','近101–200与远501–1000采用同电池交集，预计288块并按原mask核对，不替换337块主队列。完整所有种子/域/窗口、绝对风险、超过5%恶化警示及四次删一域敏感性均保存。坐标为provided records。','',
        '**资源继续投入参考。** '+'全部达到。' if resource['all_references_met'] else '**资源继续投入参考。** 未全部达到。']
    for key,value in resource['checks'].items():lines.append(f'- {key} = {value}')
    lines+=['',f"对PM16的相对MAPE改善为{100*resource['PM16_relative_MAPE_reduction']:.4f}%，native MAE下降为{resource['PM16_native_MAE_reduction']:+.9f}。该参考不是论文录用标准，没有用于取消本轮任何训练。",'',
        '**作用量与非线性检查。** 每个新selected仅一次source-validation全编码器有界遍历，保存同实例RAW/ISO/GEOM/BASE0读出。它们是冻结权重干预，BASE0不是重新训练的PM16。所有16个固定probe参与几何与有限变化计算，不按未来支持或标签筛选；source误差另外按原合法评分支持计算。','',
        '|已训练臂|proposal范数均值范围|实际修正范数均值范围|rho均值范围|','|---|---|---|---|']
    for arm in ('PG-RAW','PG-ISO','PG-GEOM'):
        rows=[r for r in usage.values() if r['unit']['arm']==arm]
        def span(key):
            values=[r['usage'][key]['mean'] for r in rows];return f'[{min(values):.7g}, {max(values):.7g}]'
        lines.append(f"|{arm}|{span('proposal_norm')}|{span('actual_correction_norm')}|{span('rho')}|")
    lines+=['','GEOMETRY_USAGE保留归一化J谱、修正各坐标块、同实例各读出source风险及计时/存储。FINITE_CHANGE_CHECK保留原J的一阶变化、实际非线性变化和Taylor余项，单位为native差除sqrt16后的L2范数。线性分母不超过1e-12时比值记为未定义并保留支持数。',
        '同一点、同一J和v下GEOM与ISO同范数，独立训练后不是逐样本同范数。压低模型自身局部响应没有证明更正确，也没有约束原生成器或完整输入Jacobian。原路径可能绕开新增修正。',
        '预登记正定系统的条件数不超过5。另可补充非严格性质：同J和同v时，GEOM线性输出变化不超过同范数ISO，可能相等。该代数性质没有给有限非线性变化、未知域误差或物理机制提供保证。','',
        '**协议、成本和限制。** 输入仍为单电池VIQ与point_mask，前100条记录；原四LODO、九来源训练、source-train scaler、V1.1合法支持、128query、dense插值与native评分均保持认证身份。上游静态额定容量阈值影响mask的限制继续披露。',
        '新模型均为106237参数，比PM16增加5712。三个新臂均计算相同的局部度量和候选几何量，实际训练反传和旧基线计算成本仍不同。COST保存每单元训练/验证墙时、CUDA事件、更新、峰值及source诊断组件时间。组件计时不含训练反传，J/Jbar/factor存储与source整遍峰值分开披露，共享卡计时不冒充独占速度或等FLOPs。',
        '度量每次按当前模型计算，并对反向stop-gradient；这是冻结局部度量的一阶近似训练规则。anchor由原s0,c产生，不由修正后s1重算，新增修正在n=K时不改变本次起点。不能由此推断联合训练后的anchor与旧模型相同。',
        '优化层已有成熟先例，当前仅使用小型正定二次层。[OptNet](https://proceedings.mlr.press/v70/amos17a.html)',
        '输出几何与阻尼并非首次提出，本层不是Fisher标定，也不是对模型权重执行自然梯度。[Martens](https://www.jmlr.org/papers/v21/17-678.html)',
        '若GEOM不超过同容量RAW/同范数ISO，不能把相对PM16的收益归为方向机制。若数学收缩成立而误差未降，应保留数学性质与任务无效结果，不追加beta、radius、probe或种子搜索。',
        '全部24个source selected封存后完成固定source诊断和统一目标评分。新增训练上限96000，调试/诊断优化器更新0。完整selected/resume/optimizer/RNG、初始化、scaler绑定、逐电池预测/标签/mask及诊断数组留在授权私有工件；远端只发布代码、测试及聚合证据。','']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')


if __name__=='__main__':generate()
