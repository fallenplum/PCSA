"""Chinese synthesis of frozen source-specific kernel and information comparisons."""
from __future__ import annotations
import csv,json
from pathlib import Path
from . import common as c

def _csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def value(v):
    if v is None or v=='':return 'NA'
    if isinstance(v,bool):return '是' if v else '否'
    if isinstance(v,(dict,list)):return json.dumps(v,ensure_ascii=False,sort_keys=True).replace('|','\\|')
    if isinstance(v,float):return f'{v:.10g}'
    return str(v).replace('|','\\|').replace('\n',' ')

def table(headers,rows):
    rows=list(rows)
    if not rows:return '无可估计记录；不视为成功。\n'
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+
        ['| '+' | '.join(value(v) for v in r)+' |' for r in rows])+'\n'

def generate(lock,readout_result,decision,fit_receipts,*,public_dir,report_dir,matr_scope=None,equivalence=None):
    public_dir,report_dir=Path(public_dir),Path(report_dir);report_dir.mkdir(parents=True,exist_ok=True)
    rows=_csv(public_dir/'MAIN_RESULTS.csv');paired=_csv(public_dir/'PAIRED_RESULTS.csv')
    receipts=list(fit_receipts);counts=dict(grid_units=len(receipts),complete=sum(r.get('status')=='COMPLETE' for r in receipts),
        failed=sum(r.get('status')!='COMPLETE' for r in receipts),evaluated_candidates=sum(r.get('evaluated_candidates',0) for r in receipts),
        reused_linear_candidates=sum(r.get('reused_linear_candidates',0) for r in receipts),
        new_kernel_candidates=sum(r.get('new_kernel_candidates',0) for r in receipts),new_neural_training=0)
    cost_keys=sorted({k for r in receipts for k,v in r.get('costs',{}).items() if isinstance(v,(int,float)) and not isinstance(v,bool)})
    costs={k:sum(r.get('costs',{}).get(k,0) for r in receipts) for k in cost_keys}
    role_overlap_note=('本次两份 MATR 划分存在合法的跨 MG 角色重叠：MG1 的 10 块 test 电池全部属于 MG2 train；MG2 的 10 块 test 中，8 块属于 MG1 train，2 块属于 MG1 val。每个模型内部仍按物理身份和策略隔离，但 test-role 数值解码屏障仅约束 test 入口，不能表述为这些电池的未来数据在所有模型中全局从未被读取。全部来源选模后统一 test 评分的顺序保持不变；这不构成新的盲测。'
        if len(lock.get('source_splits',{}).get('MATR',[]))>1 else
        'test-role 数值解码屏障仅约束 test 入口；不能据此宣称所有 test 电池的未来在整个历史研究中从未被读取。全部来源选模后统一 test 评分，不构成新的盲测。')
    main=['# 受控非线性与第二来源内部协议留出：最终报告\n',
        '**主要后续决定：**'+decision['main_followup_decision'],
        '本轮分别回答：固定表示的受正则非线性能否超过同信息 Ridge；RAW 的信息收益能否在 MATR 内部协议留出复验。来源间从不混合平均。普通混合核、Ridge 和恒零守卫都不被命名为创新算法。',
        '## 冻结合同与实际执行\n',
        '固定起点 `0178b0ae69a9a251ac3874cffeda0c769f1f86ee`，独立分支 `codex/regularized-nonlinear-matr-v1`。ISU 继续原 G1/G2、guard、scaler、S520/F360/M2、V1.1 及 128 个 101–5000 provided-record 查询；S+M 保留公共缺测／coverage 与规定倍率，不能称严格 SOH-only。',
        'MATR 独立训练其 scaler、guard、核几何与模型，不复用 ISU 模型或尺度；只用已恢复且旧严格 parser 通过的候选、物理 alias 去重和合法计划策略。MG 划分依据元数据及既有资格，不依据寿命或误差；具体人口和不可用项见 MATR_SCOPE_AND_SPLITS.md。此处是第二来源内部留出，不是 ISU→MATR 零样本迁移。',
        role_overlap_note,
        table(('网格单元','成功','失败','val候选总数','复用线性候选','新增核候选','新增神经训练'),[tuple(counts.values())]),
        '一个候选包含 128 个按实际目标支持求解的输出，不是一次神经训练。选模后每单元只评估 L 和 K 两个全轨迹参数；没有 query 各自挑参数，没有新增核种类、带宽、eta、输出 clipping、平滑或残差融合。',
        table(('单元','来源','划分','信息','状态','L eta','L alpha','K eta','K alpha','候选','复用线性','正式成本'),[
            (r.get('unit_id'),r.get('source'),r.get('split'),r.get('information'),r.get('status'),r.get('L',{}).get('eta'),r.get('L',{}).get('alpha'),
             r.get('K',{}).get('eta'),r.get('K',{}).get('alpha'),r.get('evaluated_candidates'),r.get('reused_linear_candidates'),r.get('costs')) for r in receipts]),
        '正式求解成本汇总（直接按执行 receipt 命名）：'+value(costs)+'。线性等价验收的求解成本另列于 LINEAR_EQUIVALENCE.json，不伪装为新增科学候选或追加种子。',
        '## 线性等价与核数值边界\n',
        'eta∈{0,0.1,1}，alpha∈{1e-4,1e-3,1e-2,0.1,1,10,100,1000,10000}。ell2 仅由当前 source/split/信息预算训练特征正平方距离的中位数确定；s 仅由该训练核中心化迹比确定。几何退化只保留线性，未用 val/test 调带宽或 jitter。',
        '每个 query 使用其真实训练监督集合，分别中心化核和残差；无监督 query 残差为 0，单样本 query 为该训练残差常量，own anchor 仅加一次。L 从九个 eta=0 中选；K 从预登记候选中选，全轨迹共用一组参数；risk 平局 1e-12 时先较小 eta 再较大 alpha。',
        'ISU 所有九 alpha 的线性核 train/val query、主风险及原 alpha 选择均须通过预定数值容差，详见 LINEAR_EQUIVALENCE.json；通过后复用原 Ridge 系数。数值差不能包装为新线性收益。原 16 个通道／时间特征消融未重新拟合。',
        '## 来源分别报告的主结果\n',
        'native 风险为 .2*(encoded prediction−target)。有效点先在电池内汇总，再按协议组等权，再在同来源中对其预定划分等权；不将 ISU 与 MATR 平均，不把确定性模型重复拟合充当种子。RMSE 先逐电池开方，再按相同层级汇总。',
        table(('来源','划分','模型','队列','窗口','MAE','RMSE','bias','cell','group','point','状态'),[
            (r['source'],r['split'],r['model'],r['population'],r['window'],r.get('mae'),r.get('rmse'),r.get('bias'),r.get('batteries'),r.get('groups'),r.get('points'),r.get('status')) for r in rows]),
        'all 为完整合法队列；B_joint 固定为同一电池同时有 near 与 far 监督支持，避免把近远端不同人口当成误差冲突。near=101–200、mid=201–500、far=501–5000；这些为 provided 记录坐标，不称已核实物理循环间距。预测范围同存 MAIN_RESULTS.csv，未据范围删点或 clipping。',
        '## 主比较、RAW 增量、分组反例与资源条件\n']
    for source,outcome in decision['sources'].items():
        full=outcome.get('full') or {};near=outcome.get('near') or {};interval=outcome.get('bootstrap') or {}
        main.extend(['### '+source+'\n','**'+outcome['status']+'；范围：'+outcome['scope']+'。**',
            table(('主比较','K-FULL MAE','L-FULL MAE','绝对收益L−K','相对收益','near K','near L','gain 95%CI'),[
                ('K-FULL vs L-FULL',full.get('candidate_mae'),full.get('baseline_mae'),full.get('gain_abs'),full.get('gain_rel'),near.get('candidate_mae'),near.get('baseline_mae'),interval.get('gain_abs_ci95'))]),
            table(('划分','K MAE','L MAE','gain'),[(s,z['candidate_mae'],z['baseline_mae'],z['gain_abs']) for s,z in full.get('by_split',{}).items()]),
            table(('资源条件','通过','明细'),[(k,z['pass_gate'],{n:v for n,v in z.items() if n!='pass_gate'}) for k,z in outcome.get('gates',{}).items()]),
            'K-FULL 选择 eta='+value(outcome['selected_FULL_K_eta_by_split'])+'。eta=0 的层明确属于退回线性，不能计为非线性正结果；若只有一份 MATR 留出，标记 SINGLE_SPLIT_EXTERNAL_SCOPE，不能等同两份稳定性确认。'])
    main.extend([table(('来源','候选','基线','队列','窗口','candidate MAE','baseline MAE','绝对收益','相对收益','改善group/全部group','状态'),[
        (r['source'],r['candidate'],r['baseline'],r['population'],r['window'],r.get('candidate_mae'),r.get('baseline_mae'),r.get('gain_abs'),r.get('gain_rel'),
         str(r.get('improved_groups'))+'/'+str(r.get('tested_groups')),r.get('status')) for r in paired]),
        'PAIRED_BY_GROUP.csv 保留全部匿名协议组及正负收益，不挑选改善组。分组比例仅为分布描述，未新增多数比例门槛。2000 次配对协议组 bootstrap 在 source×split 内重采样，seed=20261029；区间条件于冻结模型／选择和已暴露数据，不包含训练或选模不确定性，不是新盲测或成功概率，多个辅助区间未据此称机制确认。',
        '资源条件为 full 相对收益≥2%且绝对收益≥0.0005、每份可行划分方向正、near 总体恶化≤5%、各预定 FULL K 确实选正 eta。没有 CI 排零、种子或改善组比例附加门槛。',
        '## 主要研究决定与结论边界\n',decision['main_followup_decision'],
        '可写：当前固定摘要信息、guard、监督、128 查询与预定尺度下，该混合核相对同信息线性基线的实际结果；RAW 线性增量在第二来源内部协议留出是否复现及其近远端代价。不可写：K 失败证明所有非线性无效；K 胜出证明旧 MLP 的唯一问题是优化；普通核或数值守卫构成新机制；新划分抹去历史开发暴露；已验证 ISU→MATR 迁移、联合凸包泛化或电化学因果。',
        '优势是线性特例严格核验、无随机梯度训练、source-train 几何和候选预算固定、同信息及逐 query 支持匹配、来源分开且保留反例。风险是固定表示、有限且非独立协议／批次、未知温度与其他工况、历史开发暴露，以及测试结果条件于冻结选模。工程与本轮有限队列结果的置信度依哈希和复算证据评定；外部泛化、物理解释和新颖性置信度低。',
        'SMHT 的密集监督、层级坐标和支持正则负结果不被重命名重做；相关论文定位及 RPT／DoD／Ah-throughput 信息差异见 LITERATURE_POSITIONING.md。此轮不复现经验衰退模型，也不根据其结论临时追加曲线约束。',
        '## 保存与停止\n',
        '原报告、原 Ridge 与所有负结果保留。逐电池目标、预测、核系数、scaler、guard、划分与候选生成记录留本地私有目录；远端仅代码、配置、匿名聚合、哈希、复算记录和报告。任务到此结束，不追加 seed、核、带宽、来源、树模型或神经网络。'])
    text='\n\n'.join(main)+'\n';(report_dir/'MAIN_REPORT.md').write_text(text,encoding='utf-8',newline='\n')
    short=['# 最终研究决定\n','**'+decision['research_exit']+'。**',decision['main_followup_decision'],
        table(('来源','范围','K-FULL MAE','L-FULL MAE','绝对收益','相对收益','全部资源门槛通过'),[
            (s,o['scope'],(o.get('full') or {}).get('candidate_mae'),(o.get('full') or {}).get('baseline_mae'),
             (o.get('full') or {}).get('gain_abs'),(o.get('full') or {}).get('gain_rel'),o['resource_pass']) for s,o in decision['sources'].items()]),
        table(('网格单元','成功','失败','val候选总数','复用线性候选','新增核候选','新增神经训练'),[tuple(counts.values())]),
        'ISU 和 MATR 分别独立训练和选模；没有将两个来源平均掩盖反例，也没有跨来源零样本迁移。MATR 的 RAW 线性增量与 K 的非线性主比较分开解释，不能互相代替。',
        role_overlap_note,
        '近远端、B_joint、选 eta/alpha、逐组反例和 2000 次条件 bootstrap 见 [MAIN_REPORT.md](MAIN_REPORT.md)。完整输入边界见 [LITERATURE_POSITIONING.md](LITERATURE_POSITIONING.md)，MATR 资格与划分见 [MATR_SCOPE_AND_SPLITS.md](MATR_SCOPE_AND_SPLITS.md)。',
        '既有开发曝光未消除；普通混合核、Ridge 与恒零守卫均不是论文创新。按本任务停止，不依据 test 再加候选、改分组或增加预算。']
    (report_dir/'FINAL_RESEARCH_DECISION.md').write_text('\n\n'.join(short)+'\n',encoding='utf-8',newline='\n')
    result=dict(status='COMPLETE',counts=counts,costs=costs,readout_status=readout_result.get('readout_status'),
        report_generation_reads_private_targets_or_weights=False,files={name:c.sha(report_dir/name) for name in ('MAIN_REPORT.md','FINAL_RESEARCH_DECISION.md')})
    c.write(report_dir/'REPORT_COMPLETE.json',result);return result
