"""Chinese scientific delivery from sealed public aggregates and run receipts."""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
from .readout import SEEDS,SPLITS,MLPS,VARIANTS,PRIMARY,MODEL_CONTRASTS,NEURAL,read,write,sha,mean


def csv_read(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    identifiers={"split","model","seed","scope","window","population","status","candidate","baseline","contrast","comparison_family"}
    for row in rows:
        for key,value in row.items():
            if value=="":row[key]=None
            elif value in ("True","False"):row[key]=value=="True"
            elif value[:1] in ("[","{"):row[key]=json.loads(value)
            elif key not in identifiers:
                try:row[key]=float(value)
                except ValueError:pass
    return rows

def number(v):
    if v is None:return "NA"
    if isinstance(v,bool):return "是" if v else "否"
    if isinstance(v,(int,float)):return str(int(v)) if float(v).is_integer() else f"{v:.8g}"
    return str(v).replace("|","\\|").replace("\n"," ")

def table(headers,rows):
    if not rows:return "不可估或没有可核验记录。\n"
    result=["| "+" | ".join(headers)+" |","| "+" | ".join("---" for h in headers)+" |"]
    result.extend("| "+" | ".join(number(v) for v in row)+" |" for row in rows)
    return "\n".join(result)+"\n"

def flat_receipts(values,*,ridge=False):
    if values is None:return []
    if isinstance(values,dict):values=[values] if "status" in values else list(values.values())
    result=[]
    for value in values:
        if ridge and "grids" in value:result.extend(value["grids"])
        else:result.append(value)
    return result

def model_means(units):
    buckets=defaultdict(list)
    for row in units:buckets[(row['split'],row['model'],row['population'],row['window'])].append(row)
    result=[]
    for key,values in sorted(buckets.items()):
        expected={str(v) for v in SEEDS} if key[1] in NEURAL else {None}
        found={None if r['seed'] in (None,'None') else str(r['seed']) for r in values}
        complete=expected==found and len(values)==len(expected)
        result.append(dict(zip(('split','model','population','window'),key),
            status='COMPLETE' if complete else 'EXECUTION_LIMITED',
            **{k:mean(r[k] for r in values) if complete and all(r[k] is not None for r in values) else None
               for k in ('mae','rmse','bias','cell_macro_mae')},
            **{k:values[0][k] if complete and len({r[k] for r in values})==1 else None for k in ('batteries','groups','points')}))
    return result

def overall_decomposition(rows):
    grouped=defaultdict(list)
    for row in rows:grouped[(row['model'],row['window'])].append(row)
    result=[]
    for (model,window),values in sorted(grouped.items()):
        seeds=SEEDS if model in NEURAL else (None,)
        byseed=[]
        for seed in seeds:
            at=[r for r in values if str(r['seed'])==str(seed) or seed is None and r['seed'] is None]
            if len(at)!=2 or {r['split'] for r in at}!=set(SPLITS) or any(r['status']!='ESTIMABLE' for r in at):continue
            byseed.append(dict(seed=seed,
                **{n:mean(r[n] for r in at) for n in ('total_mse','common_signed_error_squared','centered_error_component')},
                **{n:sum(r[n] for r in at) for n in ('participating_original_groups','participating_cells','common_group_positions','used_cell_points','all_test_valid_cell_points','registered_test_cells')}))
        ok=len(byseed)==len(seeds)
        risk={n:mean(r[n] for r in byseed) if ok else None for n in ('total_mse','common_signed_error_squared','centered_error_component')}
        counts={n:byseed[0][n] if ok else None for n in ('participating_original_groups','participating_cells','common_group_positions','used_cell_points','all_test_valid_cell_points','registered_test_cells')}
        coverage=counts['used_cell_points']/counts['all_test_valid_cell_points'] if ok and counts['all_test_valid_cell_points'] else None
        result.append(dict(model=model,window=window,status='ESTIMABLE' if ok else 'NOT_ESTIMABLE',
            **risk,**counts,cellpoint_coverage_all=coverage,
            centered_fraction=risk['centered_error_component']/risk['total_mse'] if ok and risk['total_mse']>0 else None))
    return result

def generate(lock,readout_result,decision,training_receipts,ridge_receipts,*,public_dir=None,report_dir=None,
             metadata_recovery=None):
    if public_dir is None or report_dir is None:
        from . import common as c
        public_dir=public_dir or c.PUBLIC;report_dir=report_dir or c.REPORT
    public_dir,report_dir=Path(public_dir),Path(report_dir);report_dir.mkdir(parents=True,exist_ok=True)
    units=csv_read(public_dir/'TEST_BY_SPLIT_SEED.csv');overall=csv_read(public_dir/'TEST_OVERALL.csv')
    contrasts=csv_read(public_dir/'PAIRED_CONTRASTS.csv');decomp=csv_read(public_dir/'ORIGINAL_G_ERROR_DECOMPOSITION.csv')
    information=csv_read(public_dir/'SIGNAL_INFORMATION_SUMMARY.csv')
    averages=model_means(units);decomp_means=overall_decomposition(decomp)
    neural=flat_receipts(training_receipts);ridges=flat_receipts(ridge_receipts,ridge=True)
    new_ridges=[r for r in ridges if r.get('model','').replace('Ridge-','') in VARIANTS or r.get('variant') in VARIANTS]
    primary=decision['primary'];full=primary.get('full') or {};near=primary.get('near') or {}
    status=Counter(r.get('status','UNKNOWN') for r in neural)
    totals={key:sum(int(r.get(key,0)) for r in neural) for key in ('effective_successful_updates','physical_successful_updates',
        'physical_step_attempts','physical_amp_skips','physical_charged_updates','physical_uncertain_or_abandoned_updates')}
    passed=primary.get('resource_pass',False)
    followup=('同特征小型非线性达到本轮相对 Ridge 的资源进入门槛，保留为普通强基线。下一阶段先识别其尚未解决的具体误差，再与成熟条件建模方法比较；不把 MLP 本身命名为论文创新。'
        if passed else '同特征小型 MLP 未达到超越 Ridge 的预定资源门槛。保留同信息 Ridge 为最低强基线，不自动加宽、加深或增加训练预算；利用本轮完整通道/时间对照登记具体表示问题，不能据此关闭全部跨工况研究。')
    main=['# 有效 VIQ 信息归因与同特征强基线：完整研究报告\n',
        '**主模型比较：'+decision['primary_contrast']+'；状态：'+decision['primary_contrast_status']+'。**',
        '**主要研究决定：**'+followup,
        '本轮连续完成冻结工件复用、16 个 Ridge 特征对照、8 个 Summary-MLP 配置、全部选择封存与统一开发留出评分。实际执行与失败状态以下表为准，未完成单元不能从配对中删除。',
        '## 研究范围与保持项\n',
        '只复用 ISU_ILCC 的 142 块电池、52 个作者 G、43 个倍率 pair，以及已冻结 G1/G2；两份 test 共 57 块电池、18 个不相交 pair，训练集重叠。没有随机 R 新训练、G3、额外 seed、D/H、标签或损失变更。',
        '输入是 provided cycles 1–100 的 SOH/VIQ/共同观测支持；不是 first 100 physical cycles 的认证。M 仅为预测时已知的充电倍率、放电倍率。N/S 保留共同 mask/coverage，不能叫严格 SOH-only。目标是 V1.1 有观测支持的现有容量保持率轨迹，不能视为每块电池完整认证 EOL。',
        '历史开发 test 已经暴露；本轮不是新独立确认或盲测，不是跨来源验证，也不能全部称为严格组合泛化。原协议包含训练范围内新数值；逐维范围覆盖不保证联合密集支持。',
        '## 固定特征与表示边界\n',
        '公共 S 为 520 维，RAW 摘要 F 为 [4 cycle blocks,2 phases,3 channels,15 bins] 共 360 维，M 为 2 维；Summary-MLP 使用与 Ridge-A+M 相同字段顺序 S+F+M，共 882 维。NM 仅将 360 个 RAW 数值槽全部置零，其他输入不变。',
        '四段固定为 1–25、26–50、51–75、76–100；每 phase 的 150 个重采样位置分成 15 个 bin。这些是存储/重采样索引，不宣称真实 SOC 或电化学阶段对齐。EARLY/LATE 只限制 VIQ，仍使用 SOH_1:100 与 SOH100 anchor，不能解释成只观察前 25 圈。',
        'I/V/Q/VQ/EARLY/LATE/ENDS 直接选择原 train 尺度列；MEAN 从列标准化前四段摘要按有效点数加权，再只用当前 G 的 train 支持 cell 拟合 90 列尺度。MEAN 同时改变维数和正则化条件，不是严格容量匹配的因果消融。',
        'Summary-MLP 固定 882→64→64→128，GELU、dropout=0.1，输出层 W/b 零初始化，最后只加一次本电池 anchor；无 clipping、ensemble、单调投影或 test 校准。与原大网络的比较同时改变了表示和容量，不能单凭胜负归因其中一个因素。',
        '## 正式执行与恢复账本\n',
        '冻结新增 16 个 Ridge grid（每个九个 alpha）和 8 个神经配置。神经终态计数：'+json.dumps(dict(status),ensure_ascii=False,sort_keys=True)+'。',
        table(('有效成功','物理成功','物理尝试','AMP跳步','未决/作废','实际计费','有效上限','含恢复硬上限'),
            [tuple(totals[k] for k in ('effective_successful_updates','physical_successful_updates','physical_step_attempts',
                'physical_amp_skips','physical_uncertain_or_abandoned_updates','physical_charged_updates'))+(6400,6600)]),
        '按成功更新数每 25 步验证，minimum_updates=200、patience=6、每轨迹≤800；源验证选 full group-macro native MAE。真实数据调试更新为 0。工程恢复不清零账本，不增加模型或超参数。',
        table(('G','模型','seed','状态','成功更新','尝试','AMP','best step','完整遍历','停止原因','late best'),
            [(r.get('split'),r.get('arm',r.get('model')),r.get('seed'),r.get('status'),r.get('effective_successful_updates'),
              r.get('physical_step_attempts'),r.get('physical_amp_skips'),r.get('best_step'),r.get('completed_epochs'),r.get('stop_reason'),r.get('late_best_at_budget')) for r in neural]),
        'Ridge 按原九个 alpha、FP64、不惩罚截距逐 query 求解；仅以各自 val 的 full group-macro MAE 选 alpha，1e-12 内取较大 alpha；零监督 query 返回零残差。旧 B0/Bfull 不重新拟合、不用 test 重选 alpha。',
        table(('G','特征组','状态','alpha','候选数','维数','系数身份'),
            [(r.get('split'),r.get('model',r.get('variant')),r.get('status'),r.get('selected_alpha'),len(r.get('alpha_grid',[])),
              r.get('feature_dimension'),r.get('coefficient_sha256')) for r in new_ridges]),
        '## 全程与近远端结果\n',
        '误差单位为 native 容量保持率；0.0005 对应 0.05 个百分比点。聚合为 cell 内有效点→pair 内 cell→来源→G→seed 风险等权，不先平均预测。Ridge 没有训练 seed，复用到两神经 seed 的配对不构成两个独立 Ridge 样本。RMSE/bias 先在 cell 计算再按相同层级聚合。',
        table(('G','模型','group MAE','cell MAE','RMSE','bias','cell','pair','point','状态'),
            [(r['split'],r['model'],r['mae'],r['cell_macro_mae'],r['rmse'],r['bias'],r['batteries'],r['groups'],r['points'],r['status'])
             for r in averages if r['population']=='all' and r['window']=='full']),
        table(('G','模型','队列','窗口','MAE','cell','pair','point','状态'),
            [(r['split'],r['model'],r['population'],r['window'],r['mae'],r['batteries'],r['groups'],r['points'],r['status']) for r in averages]),
        'all 各窗口支持可能不同，不能直接把其误差差解释为同一电池的时距效应。B_joint 固定为同时有 near 与 far 支持的同一批电池；表中两套支持和计数并列保留。',
        '## 主比较：同特征非线性能否超过 Ridge\n',
        table(('比较','状态','Ridge MAE','MLP MAE','绝对收益','相对收益','abs 95% CI'),
            [(decision['primary_contrast'],primary['status'],full.get('baseline_mae'),full.get('candidate_mae'),full.get('gain_abs'),full.get('gain_rel'),
              (primary.get('bootstrap') or {}).get('gain_abs_ci95'))]),
        table(('预定门槛','通过','证据'),[(key,g['pass_gate'],json.dumps({k:v for k,v in g.items() if k!='pass_gate'},ensure_ascii=False,sort_keys=True)) for key,g in primary.get('gates',{}).items()]),
        '只按任务书门槛：平均完整相对收益≥2%、绝对收益≥0.0005、两 G 方向正、两个 seed 总体方向正、near 总体恶化≤5%。2000 次分层配对 protocol-group 区间是描述性结果，不新增 CI 排除零或 60% 组改善的硬门槛。',
        table(('辅助模型比较','full gain','G1 gain','G2 gain','seed42 gain','seed3407 gain','状态'),
            [(key,(v.get('full') or {}).get('gain_abs'),(v.get('full') or {}).get('by_split',{}).get('G1',{}).get('gain_abs'),
              (v.get('full') or {}).get('by_split',{}).get('G2',{}).get('gain_abs'),(v.get('full') or {}).get('by_seed',{}).get('42',{}).get('gain_abs'),
              (v.get('full') or {}).get('by_seed',{}).get('3407',{}).get('gain_abs'),v['status']) for key,v in decision.get('auxiliary_findings',{}).items()]),
        '## VIQ 通道和时间段的信息作用\n',
        '以下所有固定对照均报告，不能按 test 排名给 MLP 换特征。gain_abs=baseline MAE−candidate MAE，正值表示候选更好。variant 对 B0 回答其相对 S+M 的增量；FULL 对 variant 回答四段全部 VIQ 的额外价值。方向一致和区间均属描述，不把近零数值差异自动称为机制。',
        table(('candidate','baseline','full gain','relative gain','G1','G2','abs 95% CI','状态'),
            [(r['candidate'],r['baseline'],r.get('gain_abs'),r.get('gain_rel'),r.get('by_split',{}).get('G1',{}).get('gain_abs'),
              r.get('by_split',{}).get('G2',{}).get('gain_abs'),
              next((ci['gain_abs_ci95'] for ci in read(public_dir/'BOOTSTRAP.json')['intervals'] if all(ci[k]==r[k] for k in ('candidate','baseline','window','population'))),None),r['status'])
             for r in contrasts if r['comparison_family']=='signal' and r['population']=='all' and r['window']=='full']),
        table(('特征','MAE','FULL MAE','相对B0收益','占FULL预测改变量比','FULL额外收益','特征−B0两G均正','FULL−特征两G均正'),
            [(r['variant'],r.get('variant_mae'),r.get('FULL_mae'),r.get('variant_gain_over_B0'),
              r.get('variant_prediction_gain_to_FULL_gain_ratio'),r.get('FULL_gain_over_variant'),
              r.get('variant_better_than_B0_in_both_G'),r.get('FULL_better_than_variant_in_both_G'))
             for r in information if r['population']=='all' and r['window']=='full']),
        '“占 FULL 预测改变量比”=(B0 MAE−variant MAE)/(B0 MAE−FULL MAE)，只有分母为正时报告，允许超过 1，不裁剪。它衡量两个固定预测器相对 B0 的改变量，通道间不具可加性，不是信息量或因果贡献百分比。本轮未登记等效界值，不能只凭接近的点估计证明 I-only/快照与 FULL 等效。',
        'I-only 接近 FULL 仅支持实际电流特征能够实现主要预测收益，不证明健康信息完全不存在。VQ 优于 B0 说明两项规定倍率与 SOH/common 之外仍有可利用曲线信息，不等于控制所有工况。FULL 优于端点/MEAN 与多时段信息有用相容，也可能包含测量去噪、阶段状态或函数类差别，不能直接宣布已辨识退化动力学。',
        '## 原作者 G 内平方误差分解与覆盖率\n',
        '仅复用旧 26 个冻结预测；按原作者 G，不按粗倍率 pair。固定该 G 的所有 test 成员，成员≥2且取其 V1.1 有效坐标交集；每个坐标计算 mean_i(e_i²)=mean_i(e_i)²+mean_i[(e_i−mean_i(e_i))²]。每 seed 先平方再平均风险，不先 ensemble 预测。',
        table(('模型','窗口','状态','原G','cell','共同组-位置','cell-point覆盖率','total MSE','共同误差平方','中心化误差','中心化占比'),
            [(r['model'],r['window'],r['status'],r['participating_original_groups'],r['participating_cells'],r['common_group_positions'],
              r['cellpoint_coverage_all'],r['total_mse'],r['common_signed_error_squared'],r['centered_error_component'],r['centered_fraction']) for r in decomp_means]),
        '分解汇总在原 G 内共同坐标平均，再按原 G、source、G、seed 风险等权，是其明确支持子集上的描述，不能替代全队列主指标。覆盖率分母为该 split/model/window 的全部 test 有效 cell-point；另保存 repeated-group 分母与参与电池比例。单电池 G、缺映射或没有共同位置报告不可估。',
        '每个可重复原 G 的成员数、共同位置数、组内有效 cell-point 分母与分量在 ORIGINAL_G_ERROR_BY_GROUP.csv 匿名保存；不将一个粗 pair 内不同 DoD 的作者 G 混合计算。',
        '这是误差代数恒等式；第二项不是已识别的纯个体老化方差。未用 test 真值均值改写预测、校正输出或重新评分。',
        '## 事实、假设与研究决定\n',followup,
        '事实：按本轮冻结预算记录的模型风险、每种固定特征对照、跨 G/seed 方向、区间与分解覆盖。假设：曲线可能通过规定倍率之外的状态或未观测工况提供预测信息；需要后续受控研究区分。当前结果不证明电化学因果、隐状态可识别性、论文新颖性或 CCF 等级。',
        '优势：复用相同划分、输入支持、尺度、anchor、监督和评分；MLP 与 Ridge 同固定特征；保留完整负结果、配对风险及计费恢复身份。风险：两个 seed、少量组、G 训练集重叠、历史 test 暴露、温度/DoD/休息等未观测工况、固定训练结果下区间不涵盖训练选模不确定性。执行核验置信度高，外部迁移与物理机制结论尚无独立证据。',
        '本轮没有新增温度/DoD/RPT、第二来源训练或旧 outer 评分。M 不稳定不能外推成温度、DoD、材料无用。MATR 补齐状况见 METADATA_RECOVERY_STATUS.md，不阻断或改变本轮固定矩阵。',
        '## 交付与停止\n',
        '固定特征/配置、Ridge 九 alpha 风险与身份、8 个神经训练历史/选中 checkpoint、各 G/seed/group/window 指标、配对表、bootstrap、原 G 分解覆盖均保存。原始逐 cell 数据、标签、预测、权重与 RNG 本地私有保留；远端仅源码、配置、匿名聚合和研究报告。',
        '本轮至此停止，不按 test 追加超参数、训练预算、seed、G3、D/H 或新模型。后续外部范围确认及针对性机制必须另行登记。']
    decision_text=['# 最终研究决定\n','**主比较：'+decision['primary_contrast']+'；'+decision['primary_contrast_status']+'。**',followup,
        table(('baseline MAE','candidate MAE','gain abs','gain rel','near baseline','near candidate'),[(full.get('baseline_mae'),full.get('candidate_mae'),full.get('gain_abs'),full.get('gain_rel'),near.get('baseline_mae'),near.get('candidate_mae'))]),
        '完整通道与时间对照、每 G/seed 反例、平方误差分解覆盖、所有资源门槛及限制见 MAIN_REPORT.md。普通 MLP 或特征消融不能作为论文创新命名；主比较不通过也不能据此关闭全部跨工况研究。',
        '本轮为已暴露 ISU 开发队列；不声明新的盲测、跨来源泛化或已识别物理退化机制。所有后续训练本轮均未授权。']
    files={'MAIN_REPORT.md':'\n\n'.join(main)+'\n','FINAL_RESEARCH_DECISION.md':'\n\n'.join(decision_text)+'\n'}
    for name,text in files.items():(report_dir/name).write_text(text,encoding='utf-8',newline='\n')
    receipt=dict(status='COMPLETE',readout_status=readout_result.get('readout_status'),
        primary_contrast=decision['primary_contrast'],primary_contrast_status=decision['primary_contrast_status'],
        neural_status_counts=dict(status),new_ridge_grids=len(new_ridges),training_cost_totals=totals,
        files={name:sha(report_dir/name) for name in files},
        report_generation_opened_private_targets_predictions_or_weights=False)
    write(report_dir/'REPORT_COMPLETE.json',receipt)
    return receipt
