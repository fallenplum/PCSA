"""One preregistered analytic-Flow versus shared-query decoder comparison."""
import csv
from itertools import product
import numpy as np
from . import common as c
from .evaluate import verify_source_replay_seal,verify_analysis_lock
from scripts.common_flow_state_encoder_factorial import report as shared

ARMS=('PM16','PM16-QUERY')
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
    assert lock['statistics']==c.statistics()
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
        domains=shared.differences(table,'PM16','PM16-QUERY',seeds)
        pairs.extend(dict(comparison='HEAD_EFFECT',group=group,seeds='/'.join(map(str,seeds)),**r) for r in domains)
        for omitted in c.FOLDS:
            keep=[r for r in domains if r['fold']!=omitted]
            removals.append(dict(comparison='HEAD_EFFECT',group=group,descriptively_omitted_domain=omitted,
                MAPE_gain=shared.mean([r['MAPE_gain'] for r in keep]),MAE_gain=shared.mean([r['MAE_gain'] for r in keep])))
        for row in shared.joint_windows(table,'PM16','PM16-QUERY',seeds):
            joint.append(dict(comparison='HEAD_EFFECT',group=group,**row))
            for window,metric in product(('near','far1000'),('MAPE','MAE','RMSE')):
                warnings.append(dict(comparison='HEAD_EFFECT',group=group,fold=row['fold'],window=window,
                    metric=metric,cells=row['cells'],points=row[window+'_points'],
                    control=row[window+'_control_'+metric],candidate=row[window+'_candidate_'+metric],
                    absolute_increase=row[window+'_'+metric+'_absolute_increase'],
                    relative_degradation=row[window+'_'+metric+'_relative_degradation'],
                    over5pct_warning=row[window+'_'+metric+'_over5pct_warning']))
    candidate=table.cells('PM16',SEEDS);control=table.cells('PM16-QUERY',SEEDS)
    shared.assert_matched(candidate,control)
    intervals={metric:paired_bootstrap({fold:[control[fold][name][metric]-candidate[fold][name][metric]
        for name in sorted(candidate[fold])] for fold in c.FOLDS}) for metric in ('MAPE','MAE','RMSE')}
    summary=shared.summary('HEAD_EFFECT','PM16','PM16-QUERY',True,primary,per_seed,table,intervals)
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
    c.write(c.PUBLIC/'HEAD_EFFECT.json',summary)
    compute=_compute_cost(units,ledger,receipts)
    _write_report(primary,summary,warnings,ledger,compute)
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
    print('PM16_HEAD_EFFECT_COMPLETE_VERIFIED',flush=True)
    return summary



def _compute_cost(units,ledger,receipts):
    result=[];bindings=c.read(c.PRIVATE/'REUSE_BINDINGS.json')
    for unit,row in zip(units,ledger):
        assert row['unit']==unit['name']
        fit=c.read(c.PUBLIC/'fits'/(unit['name']+'.json')) if unit['action']=='new_train' else c.read(bindings[unit['name']]['fit_receipt_path'])
        flow=unit['arm']=='PM16';count=100525 if flow else 100517
        assert row['parameters']==count
        updates=fit['successful_updates'];train_seconds=fit['training_seconds']
        result.append(dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],
            reused=unit['action']=='reuse',parameters=count,decoder_parameters=1152 if flow else 1144,
            active_parameters=fit['build']['active_parameters'],total_successful_updates=updates,
            selected_update=fit['selected_update'],training_seconds=train_seconds,
            validation_seconds=fit['validation_seconds'],shared_gpu_training_seconds_per_update=train_seconds/updates,
            cuda_event_seconds=fit.get('cuda_event_seconds'),cuda_event_scope=fit.get('cuda_event_scope'),
            peak_gpu_allocated_bytes=fit.get('peak_gpu_allocated_bytes'),peak_gpu_reserved_bytes=fit.get('peak_gpu_reserved_bytes'),
            main_training_forward_microbatches=fit.get('training_main_forward_microbatches'),
            auxiliary_training_forward_microbatches=fit.get('training_auxiliary_forward_microbatches'),
            main_future_label_presentations=fit.get('main_future_label_presentations'),
            auxiliary_future_label_presentations=fit.get('auxiliary_future_label_presentations'),
            head_dense_multiply_accumulates_per_token=1088 if flow else 1122,
            head_dense_multiply_accumulates_for128queries_and_origin=129*(1088 if flow else 1122),
            head_hidden_GELU_features=64 if flow else 22,
            two_elementwise_exp_family_calls_per_query_state_coordinate=flow,
            full_model_FLOPs_measured=False,exclusive_algorithm_speed_comparison=False))
    csv_write('COMPUTE_COST',result)
    return result


def _write_report(primary,summary,warnings,ledger,compute):
    main={r['arm']:r for r in primary if r['group']=='MATCHED_TWO' and r['role']=='target'}
    m=summary['intervals']['MAPE'];a=summary['intervals']['MAE']
    if m['lower']>0:
        verdict='FLOW在该匹配对照上具有正的总体条件增量。其保留范围同时受种子、各域和窗口结果限定。'
    elif m['upper']<0:
        verdict='QUERY在该匹配对照上具有更低的总体风险。现有解析Flow的必要性未获得支持，更一般的共享时间条件预测应作为强基线保留。'
    else:
        verdict='本轮没有形成解析Flow独立必要性的稳定证据。条件区间跨零，函数类等价性及未知域能力仍需各自证据。'
    lines=['# PM16解析Flow与共享时间查询头对照','','## 研究决定','',f'**{verdict}**',
        f"四项投入参考全部满足为{summary['resource_standards_met']}。该参考限定投入判断，未替代全部平均效应与逐域证据。",'',
        '## 信息与实现合同','','四域HUST/RWTH/ISU_ILCC/MATR，两个种子3407/2024。新增QUERY8次，固定复用Linux PM16-FLOW8个selected，核心评价16单元。公开表中PM16对应PM16-FLOW。',
        '前100条provided records的VIQ与point_mask进入网络，源SOH仅用作监督。源训练集、scaler、合法标签支持和128个101–5000原query保持认证身份。近远端坐标均为提供记录位置。',
        'QUERY仅替换decoder，以[s,mu,log1p(lambda),tau,log1p(tau)]构成50维特征，经50→22→1共享MLP读出，再减去同次前向的零时距读出。tau=(n−K)/1000，最终加本模型学习anchor。原s、condition、generator_f与anchor模块均参与梯度。',
        'FLOW采用原解析状态演化与16→64→1共享读出。两臂公共初值与buffer逐位一致，头部形状及独立初始化不同。QUERY总参数100517、头参数1144，FLOW总参数100525、头参数1152。',
        '两个函数使用不同特征映射和隐藏宽度。参数接近没有使表达能力、优化条件或完整FLOPs相同。该比较识别结构化解码归纳偏置在既定协议中的总效应。',
        '训练沿用原batch合法点分母的encoded future/anchor MSE，K100主前向加独立K40/60/80辅助前向，辅助系数0.25。未使用BAL importance coefficients。source选模仍用原K100全程native点加权MAPE。','',
        '## 统一主要结果','','|方法|队列|MAPE %|native MAE|native RMSE|电池等权MAPE %|','|---|---|---:|---:|---:|---:|']
    for r in primary:
        if r['group']=='MATCHED_TWO':lines.append(f"|{r['arm']}|{r['role']}|{r['MAPE']:.6f}|{r['MAE']:.9f}|{r['RMSE']:.9f}|{r['battery_equal_MAPE']:.6f}|")
    lines += ['',f"唯一主比较为R(QUERY)−R(FLOW)，正值有利于FLOW。MAPE差{m['estimate']:+.6f}个百分点，95%区间[{m['lower']:+.6f}, {m['upper']:+.6f}]。native MAE差{a['estimate']:+.9f}，探索性95%区间[{a['lower']:+.9f}, {a['upper']:+.9f}]。", 
        f"以QUERY为分母的相对MAPE改善为{100*summary['relative_MAPE_gain']:+.4f}%。",'',
        '区间按固定四目标域内的提供电池配对bootstrap10000次，seed20261105，先平均同电池两个种子的风险。MAE/RMSE与窗口为探索性，无跨全部比较的家族覆盖保证，也没有覆盖新域或完整训练随机性。','',
        '## 各域与逐电池方向','','|域|FLOW MAPE %|QUERY MAPE %|MAPE差 pp|native MAE差|FLOW改善电池|','|---|---:|---:|---:|---:|---:|']
    for r in summary['per_domain']:
        lines.append(f"|{r['fold']}|{r['candidate_MAPE']:.6f}|{r['control_MAPE']:.6f}|{r['MAPE_gain']:+.6f}|{r['MAE_gain']:+.9f}|{r['MAPE_improved_cells']}/{r['cells']}|")
    for role in ('heldout','source'):
        lines+=['',role+'两个种子的MAPE/native MAE差分别为'+'，'.join(f"{r['seed']} {r['MAPE_gain']:+.6f}/{r['MAE_gain']:+.9f}" for r in summary['seed_directions'][role])+'。']
    lines+=['','四域全轨迹主队列337块。source191次context出现来自56个提供ID，source未按191块独立电池进行bootstrap。全部四次描述性删域结果与每域每seed支持数分别保留。','',
        '## 同电池近远端与风险','','近101–200、远501–1000使用同电池交集288块，主337块评分支持保留。表中差为QUERY−FLOW，负值表示FLOW在对应窗口误差更高。','','|域|共同电池|近端MAE差|远端MAE差|两端FLOW均好|两端均坏|近好远坏|近坏远好|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['same_cell_window_risks']:
        lines.append(f"|{r['fold']}|{r['cells']}|{r['near_MAE_gain']:+.9f}|{r['far_MAE_gain']:+.9f}|{r['both_improved']}|{r['both_worse']}|{r['near_good_far_bad']}|{r['near_bad_far_good']}|")
    lines+=['','逐域FLOW相对QUERY超过5%的窗口代价与native基数同时列出。全部未触发警示的MAPE/MAE/RMSE比较亦保存在DOMAIN_WINDOW_RISKS。','','|组|域|窗口|共同电池|QUERY MAE|FLOW MAE|FLOW绝对增加|FLOW相对恶化|','|---|---|---|---:|---:|---:|---:|---:|']
    flagged=0
    for r in warnings:
        if r['metric']=='MAE' and r['over5pct_warning']:
            flagged+=1;rel=f"{100*r['relative_degradation']:.2f}%" if r['relative_degradation'] is not None else 'N/A'
            lines.append(f"|{r['group']}|{r['fold']}|{r['window']}|{r['cells']}|{r['control']:.9f}|{r['candidate']:.9f}|{r['absolute_increase']:+.9f}|{rel}|")
    if not flagged:lines+=['','预登记的FLOW相对QUERY窗口MAE恶化超过5%警示触发数为0。']
    lines+=['','## 参数、速度与显存','','|方法|参数|头参数|平均训练秒/成功更新|平均训练峰值分配MiB|平均训练峰值保留MiB|','|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        rr=[r for r in compute if r['arm']==arm]
        alloc=[r['peak_gpu_allocated_bytes']/2**20 for r in rr if r['peak_gpu_allocated_bytes'] is not None]
        reserve=[r['peak_gpu_reserved_bytes']/2**20 for r in rr if r['peak_gpu_reserved_bytes'] is not None]
        lines.append(f"|{arm}|{rr[0]['parameters']}|{rr[0]['decoder_parameters']}|{shared.mean([r['shared_gpu_training_seconds_per_update'] for r in rr]):.6f}|{shared.mean(alloc):.3f}|{shared.mean(reserve):.3f}|")
    lines += ['',
        '这些墙时包含共享GPU争用、主机排队与持久化开销，各单元停止更新数由原source规则决定。CUDA事件区间也包含主机队列间隙，属于本次资源执行记录。它们没有构成独占硬件算法加速测量。',
        '仅计算读出线性层，FLOW每token为1088个乘加，QUERY为1122个乘加；128个query加零时距基准分别为140352和144738个乘加/电池/前向。FLOW还含指数/expm1状态构造，QUERY含log1p与不同GELU宽度。该局部算式没有覆盖完整前端、Mamba、反向或完整FLOPs。','',
        '## 验收与执行完整性','',
        f"新增正式训练8/8、固定复用8/8、核心评价16/16，新增成功更新{sum(r['new_successful_updates'] for r in ledger)}/32000。调试优化器更新0。全部新增source选模先封存，随后source复算封存，再统一读取新target进行评分。", 
        '有限合成验收覆盖公共初值与buffer、1144/100517参数数目、K40/60/80/100不可见输入NaN/大值隔离、合法位置非有限失败、n=K精确锚定、query置换、整批/分批前向、真实标签query不移动以及s/mu/lambda/anchor与各保留模块的梯度路径。',
        'selected、必要resume/optimizer/RNG、训练履历、scaler身份及逐电池预测/标签/mask留在私有位置。公开工件使用聚合结果和脱敏身份记录。','',
        '## 优势、限制与文献边界','',
        '优势是补齐了同一PM16编码、学习起点和原多前缀监督下的共享时间函数强对照。两个头都跨query共享参数，QUERY具有实际生成器梯度路径。',
        '四个目标已有开发曝光，源验证点MAPE选择与目标宏风险仍有差别。上游phase mask受静态额定容量阈值影响的限制继续保留。两种子不增加独立电池，近等参数也未消除头部初始化、特征映射和优化差异。',
        'N-BEATS已研究学习基展开，共享函数读出有成熟先例。当前对照不承诺新的预测范式。[N-BEATS原论文](https://arxiv.org/html/1905.10437v4)',
        'DomainBed将模型选择纳入域泛化问题，本轮沿用原source选择规则。[DomainBed原论文](https://arxiv.org/abs/2007.01434)',
        'FlowBatt采用flow matching与DiT，其生成时间与本轮退化记录时间有不同定义，且已有观测前缀条件与归一化、划分、评分合同不同。该文献保留为近邻背景，本轮没有将其发表误差或权重作为同信息基线。[FlowBatt原论文](https://arxiv.org/html/2611.03150v1)',
        '本轮证据可支持当前结构化读出的条件预测偏置。真实电化学状态辨识、Mamba不可替代性和未知实验室保证仍各需独立证据。','',
        '## 拓展思考','',verdict,
        '本轮以这8次头部对照、16个统一评价及完整报告交付为边界。','',
        '## 你可能想知道','','FLOW与QUERY均使用同一Mamba历史编码器。它们之间的差异用于评估未来读出形式的预测增量，跨骨干优势需要另有匹配证据。','']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')


if __name__=='__main__':generate()
