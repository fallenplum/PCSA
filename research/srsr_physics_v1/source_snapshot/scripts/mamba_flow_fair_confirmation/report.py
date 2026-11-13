"""Fixed comparisons and descriptive sensitivity; no fitting or selection."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from . import common as c
from scripts.signal_only_4lodo_epo import metrics

ROLES=('SOURCE_VAL_PRIMARY','TARGET_TEST_HISTORICALLY_EXPOSED')
METRICS=('MAPE','MAE','RMSE','point_MAPE','signed_bias','level_MSE','centered_MSE')
CONTROLS=('CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR')
TOL=1e-12


def mean(values):
    values=[float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def equal_source(rows,key):
    groups=defaultdict(list)
    for row in rows:
        groups[row['domain']].append(row[key])
    return mean([mean(v) for v in groups.values()])


def collect():
    records,cells,identities,rows=[],{},[],[]
    for role in ROLES:
        for fold in c.FOLDS:
            reference=None
            for unit in [u for u in c.units() if u['fold']==fold]:
                name=unit['name']
                if role==ROLES[0]:
                    receipt=c.read(c.PUBLIC/'fits'/(name+'.json'))
                    path=c.PRIVATE/'fits'/name/'source_validation.npz'
                    digest=receipt['validation_archive_sha256']
                    expected=receipt['source_validation']
                else:
                    receipt=c.read(c.PUBLIC/'target_receipts'/(name+'.json'))
                    path=c.PRIVATE/'target'/(name+'.npz')
                    digest=receipt['archive_sha256']
                    expected=receipt['scores']
                c.require(c.sha(path)==digest,'REPORT_ARCHIVE_CHANGED')
                archive=c.load_npz(path)
                cohort={key:archive[key] for key in ('ids','domains','target_encoded','score_mask')}
                if reference is None:
                    reference=cohort
                else:
                    for key,value in cohort.items():
                        same=np.array_equal(value,reference[key],equal_nan=True) if value.dtype.kind in 'fc' else np.array_equal(value,reference[key])
                        c.require(same,'REPORT_METHOD_SCORING_SUPPORT_DIFFERS_'+key)
                c.require(np.array_equal(metrics.dense_from_queries(archive['queries']),archive['prediction']),
                    'REPORT_QUERY_INTERPOLATION_CHANGED')
                scored,per_cell=metrics.score(archive['prediction'],archive['target_encoded'],
                    archive['score_mask'],archive['domains'],archive['ids'])
                for window in metrics.WINDOWS:
                    for key in METRICS:
                        a,b=scored[window][key],expected[window][key]
                        c.require((a is None and b is None) or
                            (a is not None and b is not None and abs(a-b)<=1e-11*max(1,abs(b))),
                            'REPORT_METRIC_MISMATCH')
                    values=scored[window]
                    rows.append(dict(role=role,fold=fold,arm=unit['arm'],window=window,
                        domain='__EQUAL_SOURCE_MACRO__',cells=values['cells'],points=values['points'],
                        **{key:values[key] for key in METRICS}))
                    rows.extend(dict(role=role,fold=fold,arm=unit['arm'],window=window,
                        domain=domain,**value) for domain,value in values['sources'].items())
                records.append(dict(role=role,fold=fold,arm=unit['arm'],scores=scored))
                cells[(role,fold,unit['arm'])]=per_cell
                identities.append(dict(role=role,fold=fold,arm=unit['arm'],archive_sha256=digest))
    c.write(c.PRIVATE/'report/PER_CELL_METRICS.json',
        {'/'.join(key):value for key,value in cells.items()})
    return records,cells,identities,rows


def summaries(records,cells):
    rows=[]
    for role in ROLES:
        for arm in c.ARMS:
            entries=[r for r in records if r['role']==role and r['arm']==arm]
            for window in metrics.WINDOWS:
                values=[r['scores'][window] for r in entries]
                selected=[row for fold in c.FOLDS for row in cells[(role,fold,arm)]
                    if row['window']==window]
                row=dict(role=role,arm=arm,window=window,folds_in_scope=4,
                    evaluable_folds=sum(v['MAPE'] is not None for v in values),
                    cells_appearances=sum(v['cells'] for v in values),
                    points=sum(v['points'] for v in values),
                    distinct_ids_full_scope=56 if role==ROLES[0] else 337,
                    aggregation='cell_then_equal_source_then_equal_evaluable_folds',
                    **{key:mean([v[key] for v in values]) for key in METRICS})
                for key in ('MAPE','MAE','RMSE','signed_bias','level_MSE','centered_MSE'):
                    row['cell_equal_'+key]=mean([v[key] for v in selected])
                row['cell_equal_unit']='provided_battery' if role==ROLES[1] else 'overlapping_source_context_appearance'
                rows.append(row)
    return rows


def paired_tables(cells):
    pairs,joint=[],[]
    for role in ROLES:
        for fold in c.FOLDS:
            for control in CONTROLS:
                candidate=cells[(role,fold,'B0-FAIR')]
                baseline=cells[(role,fold,control)]
                for window in metrics.WINDOWS:
                    left={r['battery_id']:r for r in candidate if r['window']==window}
                    right={r['battery_id']:r for r in baseline if r['window']==window}
                    c.require(set(left)==set(right),'PAIR_SUPPORT_CHANGED')
                    domains=sorted({v['domain'] for v in left.values()})
                    for domain in (None,*domains):
                        names=sorted(n for n in left if domain is None or left[n]['domain']==domain)
                        rr,ll=[right[n] for n in names],[left[n] for n in names]
                        row=dict(role=role,fold=fold,candidate='B0-FAIR',control=control,
                            window=window,domain=domain or '__EQUAL_SOURCE_MACRO__',
                            paired_cells=len(names),points=sum(v['points'] for v in ll),tie_tolerance=TOL)
                        for key in ('MAPE','MAE','RMSE'):
                            delta=np.array([right[n][key]-left[n][key] for n in names])
                            row[key+'_improved_cells']=int((delta>TOL).sum())
                            row[key+'_worsened_cells']=int((delta<-TOL).sum())
                            row[key+'_tied_cells']=int((np.abs(delta)<=TOL).sum())
                            row[key+'_improved_fraction']=float((delta>TOL).mean()) if names else None
                            aa,bb=equal_source(ll,key),equal_source(rr,key)
                            row['candidate_'+key],row['control_'+key]=aa,bb
                            row['gain_'+key]=bb-aa if names else None
                        pairs.append(row)
                for distant in ('far800','far1000'):
                    cn={r['battery_id']:r for r in candidate if r['window']=='near'}
                    cf={r['battery_id']:r for r in candidate if r['window']==distant}
                    bn={r['battery_id']:r for r in baseline if r['window']=='near'}
                    bf={r['battery_id']:r for r in baseline if r['window']==distant}
                    c.require(set(cn)==set(bn) and set(cf)==set(bf),'NEAR_FAR_PAIR_SUPPORT_CHANGED')
                    names=sorted(set(cn)&set(cf))
                    for domain in (None,*sorted({cn[n]['domain'] for n in names})):
                        ids=[n for n in names if domain is None or cn[n]['domain']==domain]
                        near=np.array([bn[n]['MAE']-cn[n]['MAE'] for n in ids])
                        far=np.array([bf[n]['MAE']-cf[n]['MAE'] for n in ids])
                        joint.append(dict(role=role,fold=fold,candidate='B0-FAIR',control=control,
                            domain=domain or '__EQUAL_SOURCE_MACRO__',near_window='near',far_window=distant,
                            joint_cells=len(ids),near_points=sum(cn[n]['points'] for n in ids),
                            far_points=sum(cf[n]['points'] for n in ids),
                            both_MAE_improved=int(((near>TOL)&(far>TOL)).sum()),
                            near_improved_far_worse=int(((near>TOL)&(far<-TOL)).sum()),
                            near_worse_far_improved=int(((near<-TOL)&(far>TOL)).sum()),
                            both_MAE_worse=int(((near<-TOL)&(far<-TOL)).sum()),
                            ties_or_mixed_zero=int(((np.abs(near)<=TOL)|(np.abs(far)<=TOL)).sum()),
                            near_MAE_gain_same_cells=equal_source([bn[n] for n in ids],'MAE')-equal_source([cn[n] for n in ids],'MAE') if ids else None,
                            far_MAE_gain_same_cells=equal_source([bf[n] for n in ids],'MAE')-equal_source([cf[n] for n in ids],'MAE') if ids else None))
    return pairs,joint


def domain_removal(records):
    lookup={(r['fold'],r['arm']):r['scores']['full'] for r in records if r['role']==ROLES[1]}
    rows=[]
    for removed in c.FOLDS:
        retained=[f for f in c.FOLDS if f!=removed]
        for control in CONTROLS:
            row=dict(removed_domain=removed,candidate='B0-FAIR',control=control,
                retained_domains=','.join(retained),analysis='descriptive_scoring_sensitivity_not_new_split')
            for key in ('MAPE','MAE','RMSE'):
                aa=mean([lookup[(f,'B0-FAIR')][key] for f in retained])
                bb=mean([lookup[(f,control)][key] for f in retained])
                row['candidate_'+key],row['control_'+key],row['gain_'+key]=aa,bb,bb-aa
            rows.append(row)
    return rows


def ledger():
    rows=[]
    for unit in c.units():
        path=c.PUBLIC/'fits'/(unit['name']+'.json')
        r=c.read(path)
        c.require(r['status']=='COMPLETE','INCOMPLETE_FAIR_TRAINING')
        root=c.PRIVATE/'fits'/unit['name']
        for filename,key in (('selected.pt','selected_checkpoint_sha256'),
                ('source_validation.npz','validation_archive_sha256'),('history.json','history_sha256')):
            c.require(c.sha(root/filename)==r[key],'TRAINING_ARTIFACT_CHANGED')
        row=dict(unit=unit['name'],fold=unit['fold'],arm=unit['arm'],seed=42,status='COMPLETE',
            selected_update=r['selected_update'],optimizer_updates=r['optimizer_updates'],
            optimizer_attempts=r['optimizer_attempts'],amp_overflow_skipped_updates=r['amp_overflow_skipped_updates'],
            stop_reason=r['stop_reason'],updates_from_best_to_cap=4000-r['selected_update'],
            source_selected_point_MAPE=r['source_validation']['full']['point_MAPE'],
            receipt_sha256=c.sha(path),selected_checkpoint_sha256=r['selected_checkpoint_sha256'])
        for key in ('sample_presentations','successful_sample_presentations','seconds_this_invocation',
                'peak_gpu_allocated_bytes','peak_gpu_reserved_bytes','snapshot_seconds',
                'training_seconds','validation_seconds','journal_seconds','gradient_finite_attempts',
                'nonfinite_gradient_attempts','epochs_completed','batches_attempted'):
            if key in r:
                row[key]=r[key]
        row.update({key if key.startswith('recovery_') else 'recovery_'+key:value
            for key,value in r.get('recovery_accounting',{}).items()})
        cfg=r['config']
        row.update(effective_batch=cfg.get('batch_size',32),microbatch=cfg.get('microbatch',8),
            learning_rate=cfg['learning_rate'],weight_decay=cfg['weight_decay'],dropout=cfg['dropout'],
            precision=cfg.get('precision'),gradient_clip=cfg.get('gradient_clip'),
            parameters_registered=r['build']['parameters'])
        rows.append(row)
    c.require(len(rows)==12 and not list((c.PUBLIC/'failures').glob('*.json')),'TWELVE_COMPLETE_REQUIRED')
    return rows


def f(value):
    if value is None:
        return 'NA'
    return f'{value:.6f}' if isinstance(value,(float,np.floating)) else str(value)


def table(rows,columns):
    return '\n'.join(['| '+' | '.join(label for _,label in columns)+' |',
        '| '+' | '.join('---' for _ in columns)+' |',
        *['| '+' | '.join(f(row.get(key)) for key,_ in columns)+' |' for row in rows]])


def generate():
    from .driver import verify_lock
    verify_lock()
    proof=c.read(c.PUBLIC/'INDEPENDENT_REPLAY.json')
    c.require(proof['status']=='PASS','INDEPENDENT_REPLAY_REQUIRED')
    records,cells,identities,comparison=collect()
    summary=summaries(records,cells)
    paired,joint=paired_tables(cells)
    removal=domain_removal(records)
    training=ledger()
    for name,rows in (('COMPARE.csv',comparison),('FOUR_FOLD_SUMMARIES.csv',summary),
            ('PAIRED_CELL_GAINS.csv',paired),('SAME_CELL_NEAR_FAR.csv',joint),
            ('DOMAIN_REMOVAL_SENSITIVITY.csv',removal),('TRAINING_LEDGER.csv',training),
            ('MODEL_ARCHIVE_IDENTITIES.csv',identities)):
        c.csv_write(c.PUBLIC/name,rows)
    c.write(c.PUBLIC/'FOUR_FOLD_SUMMARIES.json',dict(rows=summary,target_historically_exposed=True,
        source_validation_appearances=191,source_validation_distinct_provided_ids=56,
        target_distinct_provided_ids=337,new_split=False,new_scaler=False))
    prior=c.read(c.ATTR_PUBLIC/'FOUR_FOLD_SUMMARIES.json')['legal_support']
    history=[dict(study='HISTORICAL_UNCORRECTED_PROTOCOL',**r) for r in prior
        if r['arm'] in ('B0','B1','CPTransformer-VIQ','BatteryMFormer-VIQ')]
    c.csv_write(c.PUBLIC/'HISTORICAL_REFERENCE.csv',history)
    lookup={(r['role'],r['arm']):r for r in summary if r['window']=='full'}
    comparisons=[]
    for control in CONTROLS:
        item=dict(control=control,candidate='B0-FAIR')
        for role,key in ((ROLES[0],'source'),(ROLES[1],'target')):
            for metric in ('MAPE','MAE'):
                item[key+'_gain_'+metric]=lookup[(role,control)][metric]-lookup[(role,'B0-FAIR')][metric]
        target_pairs=[p for p in paired if p['role']==ROLES[1] and p['control']==control
            and p['window']=='full' and p['domain']=='__EQUAL_SOURCE_MACRO__']
        item['target_domains_MAPE_improved']=sum(p['gain_MAPE']>TOL for p in target_pairs)
        item['target_domains_MAPE_worsened']=sum(p['gain_MAPE']<-TOL for p in target_pairs)
        item['target_domain_crossover']=item['target_domains_MAPE_improved']>0 and item['target_domains_MAPE_worsened']>0
        item['positive_after_every_single_domain_removal']=all(r['gain_MAPE']>TOL and r['gain_MAE']>TOL
            for r in removal if r['control']==control)
        comparisons.append(item)
    consistent=all(all(item[key]>TOL for key in ('source_gain_MAPE','source_gain_MAE','target_gain_MAPE','target_gain_MAE')) for item in comparisons)
    crossed=any(item['target_domain_crossover'] for item in comparisons)
    robust=all(item['positive_after_every_single_domain_removal'] for item in comparisons)
    category=('AVERAGE_ADVANTAGE_WITH_DOMAIN_RISK_TRADEOFF' if consistent and crossed else
        'SYSTEM_ADVANTAGE_CANDIDATE_REQUIRES_MULTISEED' if consistent and robust else
        'AVERAGE_COMPARISON_CHANGED_OR_NOT_CONSISTENT')
    decision=dict(status='FINITE_TASK_COMPLETE_STOP',research_category=category,
        consistent_source_and_target_MAPE_MAE_advantage=consistent,
        target_domain_crossovers_remain=crossed,not_single_domain_sign_dominated=robust,
        comparisons=comparisons,old_reports_retained=True,old_EPO_nonpromotion_preserved=True,
        neural_trajectories_completed=12,failed=0,unstarted=0,new_ridge_fits=0,
        head_and_backbone_causes_isolated=False,new_model_or_seed_launched=False,
        target_used_for_new_selection=False,all_target_domains_in_primary=True)
    c.write(c.PUBLIC/'RESEARCH_DECISION.json',decision)
    lines=['# Mamba–Flow 公平确认：本轮研究决定','',
        '**12/12 个新训练轨迹完成；旧结果保留，本轮没有恢复 EPO 或增加新模型。**','',
        '## 已修正什么，尚未隔离什么','',
        '三方法从各自原 seed42 初始化，统一有效 batch32、最多4000次成功更新、每100次成功更新完整源验证。future和anchor均为encoded MSE权重1，按各自有效支持分母计算。实际旧B0原本返回encoded值，直接沿用，不重复转换。1500次更新验证清空早停计数，之后10次连续验证不改善停止；第一次100-update验证起参与选模。','',
        '保留原VIQ、原四LODO、原scaler、原V1.1标签和容量支持；无SOH100或metadata输入，无输出裁剪、偏移校准或逐域选赢家。公共预算一致不等于相同FLOPs或收敛：原Direct/Flow头、参数量、学习率、dropout、BMF训练期辅助、FP32/FP16差异仍在。这是端到端系统确认，不是attention/SSM的因果消融。','',
        '## 实际训练与预算约束','',
        table(training,[('fold','context'),('arm','方法'),('optimizer_updates','成功更新'),
            ('optimizer_attempts','尝试'),('amp_overflow_skipped_updates','AMP跳过'),
            ('selected_update','选中update'),('stop_reason','停止原因'),
            ('source_selected_point_MAPE','选中源点MAPE%')]),'',
        '达到4000只表示预算用尽，不能称已收敛。每个单元选中点距离上限的实际差值、样本呈现量、恢复计数、耗时和显存记录见台账；恢复调用计时不冒充总墙钟。','',
        '## 统一主结果','']
    for role in ROLES:
        lines += ['### '+role,'',table([r for r in summary if r['role']==role and r['window']=='full'],
            [('arm','方法'),('MAPE','域/context等权MAPE%'),('MAE','native MAE'),('RMSE','电池宏RMSE'),
             ('cell_equal_MAPE','电池/出现等权MAPE%'),('cell_equal_MAE','电池/出现等权MAE')]),'']
    lines += ['源验证191次出现只来自56个不同提供ID，不能当191块独立电池。目标337块来自四个历史曝光困难来源，不能称十域平均或新盲测。主表域等权不被电池等权替换。','',
        '### 目标逐域与反向排序','',table([r for r in comparison if r['role']==ROLES[1] and r['window']=='full' and r['domain']!='__EQUAL_SOURCE_MACRO__'],
            [('fold','目标来源'),('arm','方法'),('cells','电池数'),('MAPE','MAPE%'),('MAE','MAE'),('RMSE','RMSE'),('signed_bias','有符号偏差')]),'',
        'HUST/RWTH与ISU/MATR是否仍反向，必须按上表全部域判断；不因某域难而删除它。旧B0/B1和旧适配结果单列HISTORICAL_REFERENCE.csv，不代替新runner下B0-FAIR。','']
    for role in ROLES:
        lines += ['### '+role+'：近远端与逐电池','',table([r for r in summary if r['role']==role and r['window'] in ('near','far1000')],
            [('arm','方法'),('window','窗口'),('cells_appearances','支持出现数'),('MAPE','MAPE%'),('MAE','MAE')]),'',
            table([r for r in paired if r['role']==role and r['window']=='full' and r['domain']=='__EQUAL_SOURCE_MACRO__'],
                [('fold','context'),('control','B0-FAIR对照'),('paired_cells','配对电池'),
                 ('MAPE_improved_cells','B0 MAPE改善'),('MAE_improved_cells','B0 MAE改善'),('gain_MAPE','MAPE减小百分点'),('gain_MAE','MAE减小')]),'',
            table([r for r in joint if r['role']==role and r['far_window']=='far1000' and r['domain']=='__EQUAL_SOURCE_MACRO__'],
                [('fold','context'),('control','B0-FAIR对照'),('joint_cells','共同支持'),
                 ('both_MAE_improved','两端改善'),('near_improved_far_worse','近好远差'),
                 ('near_worse_far_improved','近差远好'),('both_MAE_worse','两端恶化'),
                 ('near_MAE_gain_same_cells','近端MAE减小'),('far_MAE_gain_same_cells','远端MAE减小')]),'']
    lines += ['近端为提供记录101–200，远端501–1000，不称真实物理循环。不同窗口各自支持表不替代同电池交集，空窗口记NA。完整逐来源、far800及其他原窗口均在固定表保留。','',
        '## 四次逐域删除敏感性','',table(removal,[('removed_domain','仅描述删去的评分域'),('control','B0-FAIR对照'),
            ('gain_MAPE','剩余三域MAPE减小百分点'),('gain_MAE','剩余三域MAE减小')]),'',
        '这不是新划分或重新训练，不能依据它删除主表任何来源。','',
        '## 必须回答的研究结论','',
        table(comparisons,[('control','对照'),('source_gain_MAPE','源MAPE减小'),('source_gain_MAE','源MAE减小'),
            ('target_gain_MAPE','目标MAPE减小'),('target_gain_MAE','目标MAE减小'),
            ('target_domains_MAPE_improved','目标改善域数'),('target_domains_MAPE_worsened','目标恶化域数'),
            ('positive_after_every_single_domain_removal','删除任一单域后仍有同向优势')]),'',
        '**预登记解释类别：'+category+'。** 正数表示B0-FAIR风险较低。若优势缩小或消失，接受更正后的比较；若均值胜但交叉保留，则描述平均风险与域风险取舍；即便方向一致，也只列为有待多seed确认的整体系统优势。','',
        '哪些单元受4000上限约束、哪些按patience结束，以上逐行保留，不将预算受限结果写为全架构失败。此次同时修正batch/update与公共起点权重，不能分离二者各自贡献；也没有同前端、同头、同容量的2×2设计。因此优势仍不能全部归因于Mamba内部状态或SSM相对attention。','',
        '优势是修复已知优化量/目标尺度混杂，所有方法同一新runner确认且保存逐次验证证据。风险是单seed、历史目标曝光、剩余端到端差异、有限source长时距支持与原5000独立头监督稀疏；同成功更新不等于同计算或同最优。数值和执行事实可由保存预测核验，机制与未见来源普遍优势仍未建立，不承诺论文SOTA或CCF录用。','',
        '**本任务到此结束：不补种子、不续训、不改头、不启EPO。** 下一阶段若需要骨干/读出原因，须另立受控机制设计；这里没有提前完成或授权该实验。','',
        f"独立复算{proof.get('checks',proof.get('checks_passed'))}项通过；checkpoint、逐次验证/目标预测、标签、mask、scaler、梯度journal和RNG仅本地保存。远端仅共享代码、配置、测试、聚合报告。",'']
    decision_path=c.REPORT/'RESEARCH_DECISION.md'
    decision_path.write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    paths=[decision_path,*(c.PUBLIC/name for name in ('COMPARE.csv','FOUR_FOLD_SUMMARIES.csv',
        'FOUR_FOLD_SUMMARIES.json','PAIRED_CELL_GAINS.csv','SAME_CELL_NEAR_FAR.csv',
        'DOMAIN_REMOVAL_SENSITIVITY.csv','TRAINING_LEDGER.csv','MODEL_ARCHIVE_IDENTITIES.csv',
        'HISTORICAL_REFERENCE.csv','RESEARCH_DECISION.json'))]
    complete=dict(status='COMPLETE_VERIFIED',new_neural_trajectories=12,failed=0,unstarted=0,
        new_ridge_fits=0,new_real_debug_optimizer_updates=0,
        successful_optimizer_updates=sum(r['optimizer_updates'] for r in training),
        amp_overflow_skipped_updates=sum(r['amp_overflow_skipped_updates'] for r in training),
        lock_sha256=c.sha(c.LOCK),source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTION_SEAL.json'),
        independent_replay_sha256=c.sha(c.PUBLIC/'INDEPENDENT_REPLAY.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in paths],
        old_results_preserved=True,new_architecture_search_launched=False)
    c.write(c.PUBLIC/'COMPLETE.json',complete)
    return decision
