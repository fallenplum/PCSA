"""One preregistered risk-weighting comparison on the fixed scored cohort."""
import csv
from itertools import product
import numpy as np
from . import common as c
from .evaluate import verify_source_replay_seal,verify_analysis_lock
from scripts.common_flow_state_encoder_factorial import report as shared

ARMS=('PM16','PM16-BAL')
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
        assert set(self.units)==set(product(ARMS,SEEDS,c.FOLDS)) and len(self.units)==16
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


def paired_bootstrap(groups,coverage=.95):
    rng=np.random.default_rng(20261105)
    estimates=[];samples=[]
    for fold in c.FOLDS:
        values=np.asarray(groups[fold],np.float64)
        assert len(values)>0 and np.isfinite(values).all()
        estimates.append(float(values.mean()))
        samples.append(values[rng.integers(len(values),size=(10000,len(values)))].mean(1))
    distribution=np.mean(samples,axis=0)
    alpha=(1-coverage)/2
    return dict(status='COMPLETE',estimate=float(np.mean(estimates)),
        lower=float(np.quantile(distribution,alpha)),upper=float(np.quantile(distribution,1-alpha)),
        coverage=coverage,replicates=10000,bootstrap_seed=20261105,
        sampling_unit='provided_battery_within_fixed_domain_after_same_cell_seed_risk_averaging',
        unknown_domain_coverage_claim=False,includes_full_training_randomness=False)


def generate():
    lock=c.verify_lock();verify_analysis_lock();verify_source_replay_seal()
    assert lock['statistics']==c.read(c.SPEC)['statistics']
    assert lock['statistics']['bootstrap_seed']==20261105
    assert lock['statistics']['primary_confidence']==.95
    assert lock['statistics']['bootstrap_replications']==10000
    units=c.units();table=Tables(units)
    receipts={u['name']:c.read(c.PUBLIC/'evaluation_receipts'/(u['name']+'.json')) for u in units}
    ledger=[];per_domain=[];source_details=[]
    for unit in units:
        receipt=receipts[unit['name']]
        assert receipt['status']=='COMPLETE' and receipt['unit']==unit and not receipt['target_used_for_selection']
        assert receipt['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        if unit['action']=='new_train':
            fit=c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
        else:
            fit=c.read(c.read(c.PRIVATE/'REUSE_BINDINGS.json')[unit['name']]['fit_receipt_path'])
        assert fit['build']['initial_state_sha256']==lock['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256']
        ledger.append(dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],
            reused=unit['action']=='reuse',new_successful_updates=fit['successful_updates'] if unit['action']=='new_train' else 0,
            original_successful_updates=fit['successful_updates'],selected_update=fit['selected_update'],
            attempts=fit['attempts'],recovery_materializations=fit['recovery']['materialized'],
            parameters=fit['build']['parameters'],initial_state_sha256=fit['build']['initial_state_sha256'],
            source_selected_point_MAPE=fit['source_validation']['full']['point_MAPE'],
            training_seconds=fit['training_seconds'],validation_seconds=fit['validation_seconds'],
            main_future_label_presentations=fit['main_future_label_presentations'],
            main_anchor_label_presentations=fit['main_anchor_label_presentations'],
            auxiliary_future_label_presentations=fit['auxiliary_future_label_presentations'],
            auxiliary_anchor_label_presentations=fit['auxiliary_anchor_label_presentations']))
        for role,block in receipt['outputs'].items():
            assert c.sha(c.PRIVATE/'evaluations'/unit['name']/(role+'.npz'))==block['archive_sha256']
            for window,score in block['scoring'].items():
                per_domain.append(dict(arm=unit['arm'],seed=unit['seed'],fold=unit['fold'],role=role,
                    window=window,cells=score['cells'],points=score['points'],point_MAPE=score['point_MAPE'],
                    **{metric:score[metric] for metric in METRICS}))
                if role=='source':
                    source_details.extend(dict(arm=unit['arm'],seed=unit['seed'],context=unit['fold'],
                        source_domain=domain,window=window,**value) for domain,value in score['sources'].items())
    per_seed=[]
    for arm,seed,role,window in product(ARMS,SEEDS,('source','target'),WINDOWS):
        rows=[r for r in per_domain if (r['arm'],r['seed'],r['role'],r['window'])==(arm,seed,role,window)]
        assert len(rows)==4
        per_seed.append(dict(arm=arm,seed=seed,role=role,window=window,
            **{metric:shared.mean([r[metric] for r in rows]) for metric in METRICS}))
    primary=[];windows=[]
    for group,seeds in GROUPS.items():
        for arm,role,window in product(ARMS,('source','target'),WINDOWS):
            risks=[r for r in per_seed if r['arm']==arm and r['seed'] in seeds and r['role']==role and r['window']==window]
            cells=table.cells(arm,seeds,role,window)
            row=dict(group=group,seeds='/'.join(map(str,seeds)),arm=arm,role=role,window=window,
                cell_appearances=sum(len(d) for d in cells.values()),
                **{metric:shared.mean([r[metric] for r in risks]) for metric in METRICS},
                **{'battery_equal_'+metric:shared.mean([r[metric] for d in cells.values() for r in d.values()]) for metric in ('MAPE','MAE','RMSE')})
            windows.append(row)
            if window=='full':primary.append(row)
    pairs=[];removals=[];joint=[];warnings=[]
    for group,seeds in GROUPS.items():
        domains=shared.differences(table,'PM16-BAL','PM16',seeds)
        pairs.extend(dict(comparison='RISK_WEIGHTING',group=group,seeds='/'.join(map(str,seeds)),**r) for r in domains)
        for omitted in c.FOLDS:
            keep=[r for r in domains if r['fold']!=omitted]
            removals.append(dict(comparison='RISK_WEIGHTING',group=group,descriptively_omitted_domain=omitted,
                MAPE_gain=shared.mean([r['MAPE_gain'] for r in keep]),MAE_gain=shared.mean([r['MAE_gain'] for r in keep])))
        for row in shared.joint_windows(table,'PM16-BAL','PM16',seeds):
            joint.append(dict(comparison='RISK_WEIGHTING',group=group,**row))
            for window,metric in product(('near','far1000'),('MAPE','MAE','RMSE')):
                warnings.append(dict(comparison='RISK_WEIGHTING',group=group,fold=row['fold'],window=window,
                    metric=metric,cells=row['cells'],points=row[window+'_points'],
                    control=row[window+'_control_'+metric],candidate=row[window+'_candidate_'+metric],
                    absolute_increase=row[window+'_'+metric+'_absolute_increase'],
                    relative_degradation=row[window+'_'+metric+'_relative_degradation'],
                    over5pct_warning=row[window+'_'+metric+'_over5pct_warning']))
    candidate=table.cells('PM16-BAL',SEEDS);control=table.cells('PM16',SEEDS)
    shared.assert_matched(candidate,control)
    intervals={metric:paired_bootstrap({fold:[control[fold][name][metric]-candidate[fold][name][metric]
        for name in sorted(candidate[fold])] for fold in c.FOLDS}) for metric in ('MAPE','MAE','RMSE')}
    summary=shared.summary('RISK_WEIGHTING','PM16-BAL','PM16',True,primary,per_seed,table,intervals)
    source=table.cells('PM16',SEEDS,role='source')
    assert sum(len(d) for d in candidate.values())==337
    assert sum(len(d) for d in source.values())==191 and len({name for d in source.values() for name in d})==56
    for name,rows in [('PRIMARY_RESULTS',primary),('PER_DOMAIN',per_domain),('PER_SEED',per_seed),
        ('SOURCE_DOMAIN_DETAILS',source_details),('WINDOW_RESULTS',windows),('PAIRED_CELL_GAINS',pairs),
        ('DOMAIN_REMOVAL_SENSITIVITY',removals),('NEAR_FAR_SAME_CELL',joint),
        ('DOMAIN_WINDOW_RISKS',warnings),('TRAINING_LEDGER',ledger)]: csv_write(name,rows)
    c.write(c.PUBLIC/'PAIRED_INTERVALS.json',dict(primary_MAPE=intervals['MAPE'],
        exploratory_MAE=intervals['MAE'],exploratory_RMSE=intervals['RMSE'],
        familywise_coverage_across_all_comparisons_claim=False,source_bootstrap_performed=False))
    c.write(c.PUBLIC/'RISK_WEIGHTING_CONTRAST.json',summary)
    _write_report(primary,summary,warnings,ledger)
    source_replays=[c.read(c.PUBLIC/'source_replay_receipts'/(u['name']+'.json')) for u in units]
    replay=dict(status='PASS',evaluation_units=16,expected_private_main_prediction_archives=32,
        independent_checks=sum(r['independent_checks'] for r in list(receipts.values())+source_replays),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in list(receipts.values())+source_replays),
        source_selected_restore_max_encoded_difference=max(r['source_prediction_difference']['maximum_encoded_difference'] for r in source_replays),
        validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in source_replays),
        new_optimizer_updates=0)
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',replay)
    status=dict(status='COMPLETE_VERIFIED',new_training_completed=8,reused_units=8,core_evaluation_units=16,
        successful_updates=sum(r['new_successful_updates'] for r in ledger),target_used_for_selection=False,
        unstarted_authorized_training=0,failed_training=0)
    assert status['successful_updates']<=32000
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',status)
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]
    files.append(c.REPORT/'FINAL_RESEARCH_ANSWER.md')
    c.write(c.PUBLIC/'COMPLETE.json',dict(**status,lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_seal_sha256=c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('PM16_RISK_WEIGHTING_COMPLETE_VERIFIED',flush=True)
    return summary


def _write_report(primary,summary,warnings,ledger):
    text=['# 固定PM16的来源—电池风险权重对照','','**8次新增训练、8个固定控制、16个评价单元完成。**','',
        '## 主要结果','','|方法|队列|四域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|',
        '|---|---|---:|---:|---:|---:|']
    for row in primary:
        if row['group']=='MATCHED_TWO':
            text.append(f"|{row['arm']}|{row['role']}|{row['MAPE']:.6f}|{row['MAE']:.9f}|{row['RMSE']:.9f}|{row['battery_equal_MAPE']:.6f}|")
    m=summary['intervals']['MAPE'];a=summary['intervals']['MAE']
    text+=['','唯一主比较为R(PM16)−R(PM16-BAL)，正值表示固定加权有利。',
        f"MAPE增益{m['estimate']:+.6f}个百分点，95%配对区间[{m['lower']:+.6f}, {m['upper']:+.6f}]。native MAE增益{a['estimate']:+.9f}，探索性95%区间[{a['lower']:+.9f}, {a['upper']:+.9f}]。",
        'target两个种子的MAPE/MAE增益为'+'，'.join(f"{r['seed']} {r['MAPE_gain']:+.6f}/{r['MAE_gain']:+.9f}" for r in summary['seed_directions']['heldout'])+'。',
        'source两个种子的宏MAPE/MAE增益为'+'，'.join(f"{r['seed']} {r['MAPE_gain']:+.6f}/{r['MAE_gain']:+.9f}" for r in summary['seed_directions']['source'])+'。',
        f"四项投入参考全部满足为{summary['resource_standards_met']}。逐项为{summary['resource_standards']}。",'',
        '主MAPE区间按固定目标域内电池配对抽样10000次，seed20261105，先平均同电池的两个训练种子风险。MAE、RMSE区间为探索性95%，没有跨全部比较的家族覆盖保证。', '',
        '## 各域与逐电池方向','','|域|MAPE增益 pp|MAE增益|MAPE改善电池|','|---|---:|---:|---:|']
    for row in summary['per_domain']:
        text.append(f"|{row['fold']}|{row['MAPE_gain']:+.6f}|{row['MAE_gain']:+.9f}|{row['MAPE_improved_cells']}/{row['cells']}|")
    text+=['','主队列337块，近101–200/远501–1000同电池交集288块。时距沿provided record坐标。','',
        '## 同电池窗口代价','','|组别|域|窗口|电池数|原PM16 MAE|BAL MAE|绝对增加|相对恶化|',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for row in warnings:
        if row['metric']=='MAE' and row['over5pct_warning']:
            relative=f"{100*row['relative_degradation']:.2f}%" if row['relative_degradation'] is not None else 'control=0'
            text.append(f"|{row['group']}|{row['fold']}|{row['window']}|{row['cells']}|{row['control']:.9f}|{row['candidate']:.9f}|{row['absolute_increase']:+.9f}|{relative}|")
    text+=['','完整各域、种子、near/mid/far/tail、原far800窗口和四次描述性删域表均保留。窗口代价分别限制结论，主队列按原支持评分。','',
        '## source权重与学习目标','','SOURCE_WEIGHT_MASS报告各来源电池数、合法future电池数、每电池合法query范围与分位数、K40/60/80/100合法anchor数，以及旧完整点MSE与新总体风险的系数质量。',
        'FIRST_EPOCH_COEFFICIENT_MASS沿原确定性全体样本均匀排列，分两个seed计算首个完整epoch中的实际batch标量系数分配，包含末batch实际大小和主辅0.25系数。原batch future中电池质量为n_i/Σ_batch n_j，完整source点风险是另一项描述。',
        '这些标量系数不等于实际梯度范数，梯度还依赖误差与参数Jacobian。新batch估计在参数固定且batch为均匀子集时对定义总体风险无偏；逐步变化参数的整个训练轨迹不具有对应的全批轨迹结论。',
        '新训练使用各折source来源身份计算固定分组权重，属于训练loss端的信息使用。forward保持VIQ与point_mask，原train-only scaler、标签、mask、划分及128query保持对应身份。',
        '本轮训练仍为encoded query MSE和anchor MSE，评分为dense重建上的native MAPE/MAE。来源与电池层级权重的调整未使该训练目标成为目标MAPE的精确优化。source选模与早停继续使用K100全程point-weighted native MAPE。','',
        '## 优势、风险与解释边界','','优势是固定PM16完整图、初值、数据顺序、监督组合和source选择规则，仅更换事前冻结的风险权重。参数量为100525，新增模型参数0。',
        '来源等权可能放大小来源噪声与优化方差，也不保证代表未知目标分布。当前四域已有开发曝光，两种子没有增加新测试电池。source191次context出现只有56个提供ID，source没有独立191电池bootstrap。上游静态容量阈值影响phase mask的限制继续限定本加工合同。',
        '模型选择本身影响域泛化结论，本轮沿用原source选择规则。相关背景见[DomainBed](https://arxiv.org/html/2007.01434v1)。',
        '固定重要性加权与group DRO的min-max学习有不同目标，本轮实现固定加权经验风险。相关边界见[Sagawa等](https://arxiv.org/html/1911.08731v2)。','',
        '## 成本与研究决定','',
        f"新增成功更新{sum(r['new_successful_updates'] for r in ledger)}，上限32000，新增正式单元8/8。复用控制8/8，核心评价16/16，主source/target私有预测档案32份。完整恢复checkpoint、optimizer/RNG和必要履历均保存。",
        f"本轮全部投入参考满足为{summary['resource_standards_met']}，窗口代价及source方向作为独立范围报告。若出现正结果，支持当前固定风险再加权方案的范围收益；神经结构创新、物理状态辨识及未知域保证各自需要独立证据。",'',
        '历史PM16、多前缀BOTH及原结构和环境对照的全部正负结果均有原工件。本轮以该8次风险权重对照及完整报告交付为边界。','']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(text),encoding='utf-8',newline='\n')


if __name__=='__main__': generate()
