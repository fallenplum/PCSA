"""Chinese delivery from public aggregates and local execution receipts only."""
from __future__ import annotations
from collections import Counter
import csv,json
from pathlib import Path
from .readout import PRIMARY,MLPS,read,write,sha


def csv_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    identifiers={'split','model','seed','scope','subset','window','population','status','candidate','baseline','contrast','source_dataset','arm'}
    for r in rows:
        for k,v in r.items():
            if v=='':r[k]=None
            elif v in ('True','False'):r[k]=v=='True'
            elif v[:1] in ('[','{'):r[k]=json.loads(v)
            elif k not in identifiers:
                try:r[k]=float(v)
                except ValueError:pass
    return rows


def number(v):
    if v is None:return 'NA'
    if isinstance(v,bool):return '是' if v else '否'
    if isinstance(v,(int,float)):return str(int(v)) if float(v).is_integer() else f'{v:.9g}'
    return str(v).replace('|','\\|').replace('\n',' ')


def table(headers,rows):
    if not rows:return '未获得可核验记录；不视为完成。\n'
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+
        ['| '+' | '.join(number(v) for v in row)+' |' for row in rows])+'\n'


def records(value,key=None):
    if value is None:return []
    if isinstance(value,list):return [x for v in value for x in records(v,key)]
    if not isinstance(value,dict):return []
    if key and key in value:return records(value[key])
    for k in ('units','rows','plans','equivalence','families'):
        if k in value:return records(value[k],key)
    if 'status' in value or 'action' in value:return [value]
    return [x for v in value.values() for x in records(v,key)]


def generate(lock,readout_result,decision,training_receipts,ridge_receipts,*,public_dir=None,report_dir=None,
             equivalence=None,intervention_receipts=None,guard_summary=None):
    if public_dir is None or report_dir is None:
        from . import common as c
        public_dir=public_dir or c.PUBLIC;report_dir=report_dir or c.REPORT
    public_dir,report_dir=Path(public_dir),Path(report_dir);report_dir.mkdir(parents=True,exist_ok=True)
    units=csv_read(public_dir/'TEST_BY_SPLIT_SEED.csv');overall=csv_read(public_dir/'TEST_OVERALL.csv')
    contrasts=csv_read(public_dir/'PAIRED_CONTRASTS.csv');checks=csv_read(public_dir/'UNAFFECTED_OUTPUT_INVARIANCE.csv')
    primary=decision['primary'];full=primary.get('full') or {};near=primary.get('near') or {}
    eq=records(equivalence);neural=records(training_receipts);ridges=records(ridge_receipts,'families')
    # Actual new training is counted only from update-bearing receipts, never from reused pipelines.
    trained=[r for r in neural if r.get('action')=='REBUILD' or
        (r.get('action') is None and 'effective_successful_updates' in r)]
    successful=[r for r in trained if r.get('status') in ('COMPLETE','SELECTED')]
    plans=Counter(r.get('action','UNKNOWN') for r in eq)
    counts=dict(planned_new_neural_units=plans.get('REBUILD',0),planned_reused_neural_units=plans.get('REUSE',0),
        actual_new_training_units=len(trained),actual_successful_new_training_units=len(successful),
        actual_failed_new_training_units=sum(r.get('status') not in ('COMPLETE','SELECTED') for r in trained),
        actual_reused_neural_units=sum(r.get('action')=='REUSE' and r.get('status') in ('COMPLETE','REUSED') for r in neural),
        not_started_neural_units=max(0,plans.get('REBUILD',0)-len(trained)),
        actual_debug_updates=sum(int(r.get('debug_optimizer_updates',0)) for r in trained),
        reused_Ridge_coefficient_families=len(ridges),new_Ridge_fits=sum(int(r.get('new_Ridge_fits',0)) for r in ridges))
    costs={k:sum(int(r.get(k,0)) for r in trained) for k in ('effective_successful_updates','physical_successful_updates',
        'physical_step_attempts','physical_amp_skips','physical_uncertain_or_abandoned_updates','physical_charged_updates')}
    # The append-only global budget includes charged work in failed/abandoned units.
    global_charge=decision.get('execution_flags',{}).get('physical_charged_updates')
    if global_charge is not None:costs['physical_charged_updates']=int(global_charge)
    actual_status=Counter(r.get('status','UNKNOWN') for r in neural)
    cohorts=[r for r in units if r['model']==PRIMARY[0] and r['seed']=='42' and r['population']=='all' and r['window']=='full']
    fixed=[r for r in contrasts if r['candidate'].startswith('Intervention-') and r['window']=='full' and r['population']=='all']
    guard_records=([dict(v,split=k) for k,v in guard_summary.items()] if isinstance(guard_summary,dict)
        and all(isinstance(v,dict) and 'j0_count' in v for v in guard_summary.values()) else records(guard_summary))
    forwards=records(intervention_receipts)
    training=lock.get('training',{})
    effective_limit=training.get('effective_total',800*plans.get('REBUILD',8))
    physical_limit=training.get('physical_total_including_recovery',effective_limit+200)
    final=decision['main_followup_decision']
    main=['# 训练恒零输入列防护：数值修复与同信息强基线报告\n',
        '**主比较：'+decision['primary_contrast']+'；'+decision['primary_contrast_status']+'。**',
        '**主要后续研究决定：**'+final,
        '本轮明确区分工程防护、旧权重固定干预和正确防护选模后的学习结果。固定权重干预只能回答旧预测对输入防护的敏感性，不能称为重新选模的 Guard 模型。实际执行数量与状态以下表及封存 receipt 为准。',
        '## 固定范围与选择顺序\n',
        '基于固定版本 849f4df84ac233df5d8fc1703313fbf62b32c53c；保留 G1/G2、V1.1、既有特征/scaler/监督和旧报告。全 test 为 57 块电池、18 个 protocol pair，主表不删除异常电池；source 仅 ISU_ILCC，属于已暴露的回顾性开发评估，不能声称新的盲测或跨来源泛化。',
        'J0 只由各自旧 FULL FP64 训练输入严格恒零列拟合：all(X_train[:,j]==0)。部署复制后对 J0 赋零，其他值及列顺序保持；不是截断大输入、删除小方差列、重新标准化或输出 clipping。NM 在共同防护后，继续按旧定义将 RAW 数值 F360 槽置零。',
        '先完成旧权重固定干预预测；只看 train/val 的实际 FP32 输入等价性决定 REUSE/REBUILD；全部 guard 选模身份 seal 后统一 test 评分。不能按 test 收益选择重训、alpha 或模型。旧 16 组 VIQ 通道/时间 Ridge 消融本轮不重复，不以本轮新排名改写其结论。',
        '## 第一层：工程防护与输入等价性\n',
        table(('G','J0总列','S','F','M','只用train'),[(r.get('split'),r.get('j0_count'),r.get('j0_by_component',{}).get('S'),
            r.get('j0_by_component',{}).get('F'),r.get('j0_by_component',{}).get('M'),
            r.get('uses_validation_or_test_values_or_labels') is False or bool(eq) and all(v.get('guard_fit_uses_labels') is False for v in eq)) for r in guard_records]),
        table(('G','模型','seed','train FP32相同','val FP32相同','val实际改变cell','FULL val受影响','冻结动作'),
            [(r.get('split'),r.get('arm',r.get('model')),r.get('seed'),r.get('train_fp32_equal'),r.get('val_fp32_equal'),
              r.get('changed_actual_val_cells'),r.get('FULL_val_affected_cells'),r.get('action')) for r in eq]),
        '主 affected 子集固定为旧 FULL FP64 输入 any(X[:,J0]!=0)，同 G 的所有模型共用；其补集为 unaffected。NM 的实际 FP32 输入变化可少于 FULL affected，另外登记，不能替换主子集。子集只解释数值影响，全队列仍是主比较。',
        table(('G','子集','注册cell','窗口有效cell','pair','有效点'),[(r['split'],r['subset'],r['population_batteries'],r['batteries'],r['groups'],r['points']) for r in cohorts]),
        '## 正式执行与复用数量\n',
        table(('计划重建','计划复用旧轨迹','实际新增训练','成功新增','失败新增','真实调试更新','复用Ridge系数组','新增Ridge拟合'),
            [tuple(counts[k] for k in ('planned_new_neural_units','planned_reused_neural_units','actual_new_training_units',
                'actual_successful_new_training_units','actual_failed_new_training_units','actual_debug_updates','reused_Ridge_coefficient_families','new_Ridge_fits'))]),
        '神经 receipt 终态：'+json.dumps(dict(actual_status),ensure_ascii=False,sort_keys=True)+'。下列计费只统计本轮实际训练，不把复用旧轨迹或固定权重前向计为新增训练。',
        '实际成功复用旧轨迹='+str(counts['actual_reused_neural_units'])+'；未启动重建='+str(counts['not_started_neural_units'])+'。失败单元留在执行身份与评分缺失记录中，不删去后重新取平均。',
        table(('有效成功','物理成功','物理尝试','AMP跳步','未决/作废','计费','有效最多','含恢复硬上限'),
            [tuple(costs[k] for k in costs)+(effective_limit,physical_limit)]),
        table(('G','模型','seed','状态','有效更新','best step','完整遍历','停止原因','每次验证权重保存'),
            [(r.get('split'),r.get('arm',r.get('model')),r.get('seed'),r.get('status'),r.get('effective_successful_updates'),
              r.get('best_step'),r.get('completed_full_traversals',r.get('completed_epochs')),r.get('stop_reason'),r.get('validation_checkpoints_complete')) for r in neural]),
        '新训练保持原结构 882→64→64→128、GELU/dropout、零初始化输出、Query MSE 与原优化器；每 25 成功更新验证，minimum=200、patience=6、每单元最多 800 成功更新。源验证 full group-macro native MAE 选模；不引入新的 loss、scheduler、种子或架构。',
        table(('G','Ridge','状态','旧alpha','guard alpha','动作','J0系数全零','最大val query差','最大val风险差','新增拟合'),
            [(r.get('split'),r.get('family',r.get('model')),r.get('status'),r.get('old_selected_alpha'),r.get('selected_alpha'),
              r.get('selection_action'),r.get('mapped_coefficients_exactly_zero_all_nine_alphas'),
              max(r.get('max_val_query_difference_by_alpha') or [0]),max(map(abs,r.get('val_full_MAE_guard_minus_old_by_alpha') or [0])),r.get('new_Ridge_fits')) for r in ridges]),
        'Ridge 只复用原九 alpha 的系数/截距，检查 522/882 列映射与 J0 对应系数；必要时只按 guard val 重选既有候选，没有重拟合旧 16 个特征组。',
        '## 第二层：固定旧权重干预\n',
        table(('单元','角色','FULL受影响cell','实际arm FP32受影响cell','旧/guard query最大差','unaffected最大差','旧train/val MAE','guard train/val MAE'),
            [(r.get('unit_id'),r.get('role'),r.get('comparisons',{}).get('affected_full_fp64',{}).get('queries',{}).get('cells'),
              r.get('comparisons',{}).get('affected_effective_arm_fp32',{}).get('queries',{}).get('cells'),
              r.get('comparisons',{}).get('all',{}).get('queries',{}).get('max_abs_difference'),
              r.get('comparisons',{}).get('unaffected_full_fp64',{}).get('queries',{}).get('max_abs_difference'),
              r.get('source_metrics',{}).get('old',{}).get('full',{}).get('mae'),
              r.get('source_metrics',{}).get('guard',{}).get('full',{}).get('mae')) for r in forwards]),
        'gain_abs=旧 MAE−干预 MAE；正值表示防护后改善。以下同时保留未修复残余风险，不能把数值错误被排除解释为旧模型已具有强泛化。',
        table(('干预模型','子集','旧MAE','干预MAE','绝对收益','G1收益','G2收益','状态'),
            [(r['candidate'],r['subset'],r.get('baseline_mae'),r.get('candidate_mae'),r.get('gain_abs'),
              (r.get('by_split') or {}).get('G1',{}).get('gain_abs') if (r.get('by_split') or {}).get('G1') else None,
              (r.get('by_split') or {}).get('G2',{}).get('gain_abs') if (r.get('by_split') or {}).get('G2') else None,r['status']) for r in fixed]),
        table(('G','臂','seed','unaffected cell','query maxabs','dense maxabs','query逐位一致','dense逐位一致','状态'),
            [(r.get('split'),r.get('arm'),r.get('seed'),r.get('unaffected_batteries'),r.get('queries_max_absolute_difference'),
              r.get('prediction_max_absolute_difference'),r.get('queries_bitwise_equal'),r.get('prediction_bitwise_equal'),r.get('status')) for r in checks]),
        '未受影响旧/干预输出同时要求 atol=rtol=1e-6 的 allclose 与 maxabs≤1e-6；逐位一致另报。关闭防护不影响的数值输入应保持前向，不能用巨大预测下的相对容差掩盖差异。',
        '## 全队列与输入定义子集：完整及近远端\n',
        '误差使用原评分器 .2*(encoded prediction−target)，真实容量保持率单位；0.0005=0.05 个百分点。cell 内有效点→protocol pair→source→G→seed 风险等权，不 ensemble 预测。RMSE 先逐电池开方再按相同层级平均。τ/坐标是 provided 记录偏移，不称已认证物理循环间隔。',
        'all 与 B_joint 并列：B_joint 固定为同时有 near 和 far 支持的电池。near=101–200、mid=201–500、far=501–5000；各表保留实际 cell、pair、point。若 affected 某窗口/某 G 无支持，明确不可估，不补值或从主队列删电池。',
        table(('G','模型','seed','子集','队列','窗口','MAE','RMSE','bias','cell','pair','point','预测min','预测max'),
            [(r['split'],r['model'],r['seed'],r['subset'],r['population'],r['window'],r['mae'],r['rmse'],r['bias'],
              r['batteries'],r['groups'],r['points'],r['prediction_min_scored'],r['prediction_max_scored']) for r in units]),
        'TEST_BY_SPLIT_SEED.csv 同时保留有效评分位置和全部该窗口未来位置的 native 预测 min/max；范围是描述性核查，不做阈值筛选或 clipping。TEST_BY_SOURCE_SPLIT_SEED.csv 与匿名 TEST_BY_GROUP.csv 保存相同分层支持。',
        '## 第三层：正确防护选模后，MLP 是否超过同信息 Ridge\n',
        table(('模型','子集','队列','窗口','MAE','RMSE','bias','cell','pair','point','状态'),
            [(r['model'],r['subset'],r['population'],r['window'],r['mae'],r['rmse'],r['bias'],r['batteries'],r['groups'],r['points'],r.get('status'))
             for r in overall if r['seed']=='mean' and r['subset']=='all' and r['population']=='all']),
        table(('主比较','Ridge MAE','Guard MLP MAE','绝对收益','相对收益','near Ridge','near MLP','abs 95%CI'),
            [(decision['primary_contrast'],full.get('baseline_mae'),full.get('candidate_mae'),full.get('gain_abs'),full.get('gain_rel'),
              near.get('baseline_mae'),near.get('candidate_mae'),(primary.get('bootstrap') or {}).get('gain_abs_ci95'))]),
        table(('资源门槛','通过','证据'),[(k,v['pass_gate'],json.dumps({n:a for n,a in v.items() if n!='pass_gate'},ensure_ascii=False,sort_keys=True)) for k,v in primary.get('gates',{}).items()]),
        '资源规则只施于全队列 all/full 主比较：总体相对收益≥2%、绝对收益≥0.0005、两 G 方向正、两个 seed 总体方向正、near 总体恶化≤5%。2000 次 bootstrap(seed20261028) 在 source×G 内重采样配对 protocol group，先平均同组 seed 风险；CI 仅描述，不新增排除零或 60% 组改善门槛。Ridge 无训练 seed，与两个 MLP seed 配对不等于两个独立 Ridge 样本。',
        table(('对照','子集','队列','窗口','candidate MAE','baseline MAE','绝对收益','相对收益','配对cell','pair','point','状态'),
            [(r['contrast'],r['subset'],r['population'],r['window'],r.get('candidate_mae'),r.get('baseline_mae'),r.get('gain_abs'),r.get('gain_rel'),
              r.get('paired_batteries'),r.get('tested_groups'),r.get('points'),r['status']) for r in contrasts]),
        '## 可写与不可写的结论\n',final,
        '可写：本轮 frozen guard 的工程输入定义、既有权重对其敏感程度、正确选模后与同信息 Ridge 的分层风险、每 G/seed/近远端反例与支持数。若资源门槛不通过，直接保留负结果；干预变好不能替代重新选择的 guard pipeline。',
        '不可写：数值防护是新的电池机制；普通 MLP 是论文创新；给定 SOH 后的增量已被解释为电化学状态；已验证跨来源或真实部署；两 G 训练重叠及开发暴露已消除。此次未重新训练差分 D/H，不能从绝对摘要对照宣称差分更优或无效。',
        '优势：唯一工程变动、原训练输入严格保持、按输入等价性复用/重建、保留全队列异常贡献与同信息 Ridge、三层归因和本地复算身份。风险：单来源、两 seed、训练集重叠、历史 test 暴露、少量 protocol group、未观测温度/DoD/休息条件，以及固定训练结果的 bootstrap 不包含训练及选模不确定性。工程执行置信度由哈希/复算/不变性证据决定；外部迁移及物理解释置信度低。',
        'MATR 状态继承上一轮：72 个索引项、55 可解析、17 未知后缀、31b4 身份；本轮不重新下载、不恢复新数据、不改这套队列。旧通道/时间信息作用继承旧封存表，只修复其可能受数值问题影响的神经比较，原报告与主表不覆盖。',
        '## 交付与停止\n',
        '本地保留完整权重、各验证点 checkpoint、逐电池预测/标签/mask、训练历史、scaler 与哈希。远端只发布代码、配置、匿名聚合和研究报告；不发布权重、逐电池身份、原始数组或私人绝对路径。',
        '按任务书停止；不追加 seed、模型、超参数、输出校准、额外通道消融或 outer 评估。下一阶段仅依据修复后剩余的可观察局限重新立项。']
    short=['# 最终研究决定\n','**'+decision['primary_contrast']+'：'+decision['primary_contrast_status']+'。**',final,
        table(('层级','本轮回答'),[('工程防护','只控制各G训练严格恒零列；其他数据与标签保持，动作由train/val输入等价性冻结。'),
            ('固定权重干预','旧权重对防护的敏感性与残余误差见MAIN_REPORT；不当作新选模模型。'),
            ('正确guard选模','同信息MLP对Ridge的主资源门槛'+('通过' if primary['resource_pass'] else '未通过')+'；不以affected子集替代全队列。')]),
        table(('实际新增','成功新增','失败新增','计划复用','新Ridge拟合','调试更新'),[(counts['actual_new_training_units'],counts['actual_successful_new_training_units'],
            counts['actual_failed_new_training_units'],counts['planned_reused_neural_units'],counts['new_Ridge_fits'],counts['actual_debug_updates'])]),
        table(('Ridge MAE','Guard MLP MAE','绝对收益','相对收益','near Ridge','near MLP'),[(full.get('baseline_mae'),full.get('candidate_mae'),full.get('gain_abs'),full.get('gain_rel'),near.get('baseline_mae'),near.get('candidate_mae'))]),
        '所有负结果、跨G/seed、affected/unaffected 与同电池近远端代价、预测范围及容差核验见 MAIN_REPORT.md 和匿名结果表。没有新增独立盲测；不声称电化学因果、论文创新或 CCF 等级。',
        '本轮完成后停止；普通MLP不通过不能据此关闭全部电池研究，数值防护有效也不构成新增高级网络的依据。']
    files={'MAIN_REPORT.md':'\n\n'.join(main)+'\n','FINAL_RESEARCH_DECISION.md':'\n\n'.join(short)+'\n'}
    for name,text in files.items():(report_dir/name).write_text(text,encoding='utf-8',newline='\n')
    receipt=dict(status='COMPLETE',readout_status=readout_result.get('readout_status'),
        primary_contrast=decision['primary_contrast'],primary_contrast_status=decision['primary_contrast_status'],
        execution_counts=counts,training_cost_totals=costs,neural_receipt_status_counts=dict(actual_status),
        files={n:sha(report_dir/n) for n in files},report_generation_opened_private_targets_predictions_or_weights=False)
    write(report_dir/'REPORT_COMPLETE.json',receipt);return receipt
