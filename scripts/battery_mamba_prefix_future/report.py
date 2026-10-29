"""Chinese report from sealed aggregate risks and execution receipts only."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import csv,json
from . import common as c


def csv_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    identifiers={'split','model','seed','scope','subset','window','population','status','candidate','baseline','contrast','source_dataset','arm'}
    for row in rows:
        for key,value in row.items():
            if value=='':row[key]=None
            elif value in ('True','False'):row[key]=value=='True'
            elif value[:1] in ('[','{'):row[key]=json.loads(value)
            elif key not in identifiers:
                try:row[key]=float(value)
                except ValueError:pass
    return rows


def number(value):
    if value is None:return 'NA'
    if isinstance(value,bool):return '是' if value else '否'
    if isinstance(value,(int,float)):return str(int(value)) if float(value).is_integer() else f'{value:.9g}'
    return str(value).replace('|','\\|').replace('\n',' ')


def table(headers,rows):
    if not rows:return '没有可核验记录；不视为完成。\n'
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+
        ['| '+' | '.join(number(v) for v in row)+' |' for row in rows])+'\n'


def records(value):
    if value is None:return []
    if isinstance(value,(list,tuple)):return [x for v in value for x in records(v)]
    if not isinstance(value,dict):return []
    if 'unit_id' in value or 'model' in value or 'arm' in value or 'family' in value:return [value]
    return [x for v in value.values() for x in records(v)]


def generate(lock,result,decision,training_receipts,baseline_receipts,*,public_dir,report_dir,p3_status=None):
    public_dir,report_dir=Path(public_dir),Path(report_dir);report_dir.mkdir(parents=True,exist_ok=True)
    units=csv_read(public_dir/'TEST_BY_SPLIT_SEED.csv');overall=csv_read(public_dir/'TEST_OVERALL.csv')
    paired=csv_read(public_dir/'PAIRED_CONTRASTS.csv');group_pairs=csv_read(public_dir/'PAIRED_PROTOCOL_GROUPS.csv')
    interactions=csv_read(public_dir/'HEAD_GAIN_INTERACTION.csv')
    neural=records(training_receipts);baselines=records(baseline_receipts)
    source=decision['source'];phase='MATR_P3' if source=='MATR' else 'ISU'
    registered=lock.get('units',[])
    if source=='MATR':
        gate=p3_status if isinstance(p3_status,dict) else {}
        registered=gate.get('selected_units',[u for u in neural])
    registered=[u for u in registered if u.get('source',source)==source]
    attempts=[r for r in neural if r.get('effective_successful_updates',0)>0 or r.get('physical_step_attempts',0)>0]
    completed=[r for r in neural if r.get('status') in ('COMPLETE','SELECTED')]
    failed=[r for r in neural if r.get('status') not in ('COMPLETE','SELECTED','NOT_STARTED')]
    counts={'planned_neural_units':len(registered),'actual_started_neural_units':len(attempts),
        'completed_neural_units':len(completed),'failed_or_execution_limited_neural_units':len(failed),
        'not_started_neural_units':max(0,len(registered)-len({r.get('unit_id') for r in attempts})),
        'real_data_debug_optimizer_updates':sum(int(r.get('debug_optimizer_updates',0)) for r in neural),
        'registered_readout_units':result.get('registered_units'),'scored_archives':result.get('scored_archives'),
        'readout_failures':len(result.get('readout_failures',[])),'baseline_receipts':len(baselines)}
    costs={key:sum(int(r.get(key,0)) for r in neural) for key in ('effective_successful_updates','physical_successful_updates',
        'physical_step_attempts','physical_amp_skips','physical_uncertain_or_abandoned_updates','physical_charged_updates')}
    charged=decision.get('execution_flags',{}).get('physical_charged_updates')
    if charged is not None:costs['physical_charged_updates']=int(charged)
    flags=decision.get('execution_flags',{});budgets=decision['budget_decisions'];gate=decision['p3_gate']
    p3_public=({key:p3_status.get(key) for key in ('status','budget','selected_units_sha256','lock_sha256') if key in p3_status}
        if isinstance(p3_status,dict) else p3_status)
    profile=flags.get('model_profile',lock.get('model_profile'))
    summary=table(('信息预算','RAW基线MAE','Flow MAE','绝对收益','相对收益','资源门槛','匹配Direct门槛','双强基线均通过'),[
        (b,(d['resource'].get('full') or {}).get('baseline_mae'),(d['resource'].get('full') or {}).get('candidate_mae'),
         (d['resource'].get('full') or {}).get('gain_abs'),(d['resource'].get('full') or {}).get('gain_rel'),
         d['resource_pass'],d['mechanism_pass'],d['all_prespecified_strong_baselines_pass']) for b,d in budgets.items()])
    main=['# Mamba 前缀表征与未来状态流：受控研究报告\n',
        '**本轮来源：'+source+'；研究出口：'+decision['research_exit']+'。**',
        '**主要后续决定：**'+decision['main_followup_decision'],summary,
        '## 问题、信息预算与先验边界\n',
        '本轮只问：固定合法前缀、V1.1 监督、同信息强基线与训练预算后，Mamba 的层级前缀编码及冻结条件的稳定状态流是否具有可复现的独立收益。不是先假定 Mamba 或连续状态流构成创新，再以单个均值包装机制。',
        'A 仅使用前100条 RAW(V/I/Q)、SOH、对应观测 mask 和本电池 SOH100 anchor；不提供协议元数据。B 另提供任务书已定义的可观测条件元数据。A/B 同结构，A 的 M 被置零，因此有部分输入列参数不活跃，不能称两者有效容量严格相同。B 没有 GRU_B 对照，不能从 B 的正结果断言 Mamba 特异性。',
        '未观测化学体系、温度和未来工况时，合法前缀支持条件统计预测，不能唯一反演可识别的电化学退化状态或预测任意未来控制下的响应。未将真实寿命、未来有效长度或后续电压电流作为输入。未来坐标为原 provided 记录坐标，不宣称已核实物理循环间隔。',
        'P0 的论文与官方代码证据见 ../mamba_prior_art/MODULE_LEVEL_AUDIT.md、NOVELTY_DIFFERENCE.md 和同目录文献矩阵。已确认负对角 A 与常数驱动 b 的条件线性流属于经典稳定潜在 SSM/latent ODE。其半群只适用于固定同一电池的 A,b；显式依赖时间的读出不继承 SOH 半群、物理单调性或稳定性。',
        'Direct 和 Flow 都在同一128个 Query 上监督，再按原 FP64 插值重建；Direct 同样满足查询顺序、批次和网格一致性，该性质不能当作 Flow 独有收益。',
        '## 固定协议与执行数量\n',
        '全部 source-train/source-validation 选择终态封存后才统一打开对应 test 评分。ISU 主阶段为7臂×G1/G2×42/3407=28个新增单元，Flat/Hier Mamba、Hier GRU 与 Direct/Flow 形成预登记匹配比较；B 只比较 Hier Mamba 两种 Head。MATR 仅在预登记资源及机制门槛通过后批准8个对应预算的 Direct/Flow 单元。两来源分别评估，不混成一个均值，也不是跨来源零样本迁移。',
        table(('计划','实际启动','完成','失败/受限','未启动','真实调试更新','评分身份','成功归档','评分失败'),[
            tuple(counts[k] for k in ('planned_neural_units','actual_started_neural_units','completed_neural_units',
                'failed_or_execution_limited_neural_units','not_started_neural_units','real_data_debug_optimizer_updates',
                'registered_readout_units','scored_archives','readout_failures'))]),
        '神经终态：'+json.dumps(dict(Counter(r.get('status','UNKNOWN') for r in neural)),ensure_ascii=False,sort_keys=True)+'；失败身份保留，不能静默缩减矩阵。仅合成数据的工程测试不计入真实 source 调试或正式训练。',
        table(('有效成功','物理成功','物理尝试','AMP跳步','未决/作废','物理计费'),[tuple(costs.values())]),
        '每单元最多800次成功优化更新，每25次验证，至少200次后按patience6早停。固定 AdamW lr=3e-4、weight_decay=1e-4、clip=1、batch32、原 mask Query MSE；BF16投影、FP32 scan/flow、FP32评估；不按 test 结果变精度、改预算或追加超参数。每个验证事件保存完整 checkpoint，best/last/resume 及优化器、RNG、批次顺序可恢复，独立复算选中验证结果。',
        table(('G','模型','seed','状态','有效更新','best','完整遍历','late best','验证checkpoint完整','独立复算'),[
            (r.get('split'),r.get('arm',r.get('model')),r.get('seed'),r.get('status'),r.get('effective_successful_updates'),
             r.get('best_step'),r.get('completed_full_traversals'),r.get('late_best_at_budget'),
             r.get('validation_checkpoints_complete'),(r.get('replay') or {}).get('status')) for r in neural]),
        table(('G','基线','状态','alpha','eta','新拟合数'),[(r.get('split'),r.get('model',r.get('family')),r.get('status'),
            r.get('selected_alpha'),r.get('selected_eta'),r.get('new_fits',r.get('new_Ridge_fits'))) for r in baselines]),
        '## 同信息强基线、近远端与反例\n',
        '误差为 .2*(encoded prediction−target)，单位是真实容量保持率；0.0005等于0.05个百分点。依次按点→电池→协议组→来源→G→seed平均风险，不集成预测。RMSE 先逐电池开方，再按同样层级平均。确定性 Ridge 只保留一份身份，不能把与两种子配对当作两个独立基线。',
        'all 为全注册评分队列；B_joint 为同时具有 near 与 far 支持的同电池子集。near=101–200、mid=201–500、far=501–5000。无支持须显式不可估，不补值或删掉一域后继续声称完整比较。',
        table(('模型','队列','窗口','MAE','RMSE','bias','电池','协议组','点','状态'),[
            (r['model'],r['population'],r['window'],r.get('mae'),r.get('rmse'),r.get('bias'),r.get('batteries'),r.get('groups'),r.get('points'),r.get('status'))
            for r in overall if r['seed']=='mean']),
        table(('对照(candidate−baseline)','队列','窗口','candidate MAE','baseline MAE','收益','相对收益','改善电池比例','改善协议比例','电池','组','点','状态'),[
            (r['contrast'],r['population'],r['window'],r.get('candidate_mae'),r.get('baseline_mae'),r.get('gain_abs'),r.get('gain_rel'),
             r.get('improved_battery_fraction'),r.get('improved_group_fraction'),r.get('paired_batteries'),r.get('tested_groups'),r.get('points'),r['status']) for r in paired]),
        'gain_abs=baseline MAE−candidate MAE，正为改善。电池改善比例先对同电池的配对 seed 风险求平均再判方向，另存每 seed 比例。各 G、seed、source、组支持与预测范围均保存在 CSV；不能用改善最多的域、距离或电池比例替代主表。',
        table(('对照','G','全轨迹绝对收益','电池','点'),[(r['contrast'],r['split'],r['gain_abs'],r['batteries'],r['points'])
            for r in group_pairs if r['window']=='full' and r['population']=='all' and r['gain_abs']<=0]),
        '上表保留所有未改善协议组的数值，组身份在 PAIRED_PROTOCOL_GROUPS.csv 中以稳定哈希提供；逐电池原始身份与风险仅保存在本地私人归档。开发域与重叠训练集产生的历史暴露仍存在，两种子不构成独立泛化证明。',
        '## 预登记门槛与结构归因\n',
        '主资源门槛为 Flow 对同预算 Ridge_RAW：总体相对 MAE收益≥2%、绝对收益≥0.0005、两G方向均正、两seed总体方向均正、near恶化≤5%。匹配机制门槛为同 encoder 的 Flow 对 Direct 在每个G和每个seed方向严格为正。A优先，否则B；两个门槛同时满足才允许 P3。GRU用于分辨普通状态流与Mamba相关收益，不新增事后硬门槛。',
        'MATR 外部阶段在训练前已登记同时超过同预算 RAW 与 S 强基线的要求；因该来源 S 可能更强，不能只选较弱 RAW 比较。这是内部协议留出复验，不能替代未使用来源的外部部署验证。',
        table(('预算','比较','门槛','通过','值/证据'),[(b,label,key,value['pass_gate'],
            json.dumps({k:v for k,v in value.items() if k!='pass_gate'},ensure_ascii=False,sort_keys=True))
            for b,d in budgets.items() for label,res in [('RAW',d['resource']),('S',d.get('stronger_S_baseline'))] if res
            for key,value in res.get('gates',{}).items()]),
        table(('预算','匹配Direct收益','按G','按seed','机制门槛'),[(b,(d.get('matched_direct_comparison') or {}).get('gain_abs'),
            json.dumps((d.get('matched_direct_comparison') or {}).get('by_split',{}),ensure_ascii=False,sort_keys=True),
            json.dumps((d.get('matched_direct_comparison') or {}).get('by_seed',{}),ensure_ascii=False,sort_keys=True),d['mechanism_pass']) for b,d in budgets.items()]),
        table(('队列','窗口','Head收益交互','95%CI','状态'),[(r.get('population'),r.get('window'),r.get('interaction'),r.get('bootstrap_ci95'),r['status']) for r in interactions]),
        table(('预算','Direct对RAW收益','Direct资源5项描述','是否P3门槛'),[(b,
            (d.get('direct_resource_description_not_P3_gate',{}).get('full') or {}).get('gain_abs'),
            d.get('direct_resource_description_not_P3_gate',{}).get('resource_pass'),False) for b,d in budgets.items()]),
        'Direct 对同信息 Ridge 的正证据单独保留。即使 Direct 有增益而 Flow 机制门槛失败，也只说明本轮 latent-flow 方案不晋级，不能关闭全部 Mamba 表征方向。',
        'Head收益交互=(Mamba_Direct−Mamba_Flow)−(GRU_Direct−GRU_Flow)。相同 encoder 内 Direct/Flow 的注册结构、参数数量及初值相同，但各自联合训练后权重不同；该交互是匹配预测归因，不能称纯容量因果或物理机制证明。',
        '2000次 bootstrap(seed20261029)先平均同协议组的配对seed风险，再在source×G内重采样同一协议组；CI只描述有限组支持下的不确定性，不将seed视为独立电池，不增加CI排零或多数电池改善的晋级门槛，也不包含训练和选模不确定性。',
        '## 实现代价、梯度与复算身份\n',
        table(('G','模型','seed','注册参数','有梯度张量参数','非零梯度张量参数','训练秒','训练峰VRAM字节','总峰VRAM字节'),[
            (r.get('split'),r.get('arm',r.get('model')),r.get('seed'),r.get('registered_parameters'),r.get('forward_gradient_parameters'),
             r.get('nonzero_gradient_parameters'),r.get('seconds'),r.get('training_peak_vram_bytes'),r.get('peak_vram_bytes')) for r in neural]),
        '梯度计数以完整 parameter tensor 计，不是逐元素有效容量。A 的 metadata 输入列可能不活跃；零初始化输出投影造成首次上游梯度为零是预期行为，后续实际路径及计数由合成验收和正式receipt核对。初值、encoder/head与选中权重 SHA256保存在执行记录，不以“同参数量”取代真正相同初值核验。',
        table(('G','模型','seed','初值SHA256','encoder初值SHA256','head初值SHA256','选中checkpointSHA256'),[
            (r.get('split'),r.get('arm',r.get('model')),r.get('seed'),r.get('initial_state_sha256'),r.get('encoder_initial_sha256'),
             r.get('head_initial_sha256'),r.get('selected_checkpoint_sha256')) for r in neural]),
        '当前 Mamba2 scan 是为可核验性实现的纯 PyTorch dense SSD，序列项计算为O(L²)，没有使用 fused linear-time 官方训练内核。不能据此声称线性时间、部署加速或FLOPs优势；训练实际峰显存与耗时按上表报告。',
        '合成剖析/FLOPs口径：'+(json.dumps(profile,ensure_ascii=False,sort_keys=True) if profile is not None else
            'UNKNOWN：报告生成输入中未提供可核验的汇总剖析；不编造FLOPs或吞吐。'),
        '## 结论强度、局限与停止\n',
        '**P3状态：**'+gate['status']+'；选中预算='+str(gate.get('budget'))+'。'+
            (' P3执行回执：'+json.dumps(p3_public,ensure_ascii=False,sort_keys=True) if p3_public is not None else ''),
        decision['main_followup_decision'],
        '可以写：当前冻结数据与信息预算下的强基线对照、全矩阵正负结果、Head与encoder匹配比较、每G/seed及近远端代价、执行及复算证据。只有门槛通过才能将受控预测结构列为后续研究候选。',
        '不能写：普通Mamba/稳定潜在流就是新机制；潜变量识别LLI/LAM或电化学因果；latent稳定等于SOH稳定/单调；Query一致性只属于Flow；本轮已经解决未知未来工况、跨来源零样本泛化、实际部署或达到CCF等级。B正结果也不能弥补缺失的GRU_B。',
        '优势：信息预算明确、合法前缀与训练域统计、强同信息线性/核基线、Direct/Flow同初值匹配、统一封存后评分、完整恢复及失败保留。风险：两seed、组数有限、开发暴露、source内部留组而非零样本迁移、有限800更新预算、固定摘要/encoder归纳偏置，以及未观测未来控制的不可识别性。执行可靠性的置信度由哈希/测试/独立复算确定；新颖性、物理解释与真实部署可迁移性置信度低。',
        '本轮遵循已冻结的条件阶段与停止规则，不追加网络、seed、校准、损失、数据清洗或outer评估。无门槛时停止神经扩展；有门槛也仅执行精确批准的8单元P3，然后停止。全部权重、逐电池预测/标签/mask、scaler、训练历史、哈希及复算本地留存；公开仅代码、配置、匿名聚合报告及脱敏运行身份。']
    short=['# 最终研究决定\n','**'+source+'：'+decision['research_exit']+'。**',decision['main_followup_decision'],summary,
        table(('实际启动','完成','失败/受限','未启动','真实调试更新','评分失败'),[tuple(counts[k] for k in (
            'actual_started_neural_units','completed_neural_units','failed_or_execution_limited_neural_units','not_started_neural_units',
            'real_data_debug_optimizer_updates','readout_failures'))]),
        'P3='+gate['status']+'，预算='+str(gate.get('budget'))+'。全部G/seed、同电池近远端、组反例、Head交互与执行身份见MAIN_REPORT和公开CSV。',
        '结论限于当前同信息受控预测比较；不声称新的物理退化机制、普通稳定状态流的新颖性、跨源零样本迁移或CCF等级。']
    names={'MAIN_REPORT.md':'\n\n'.join(main)+'\n','FINAL_DECISION.md':'\n\n'.join(short)+'\n'}
    for name,text in names.items():
        c.public_guard(text);(report_dir/name).write_text(text,encoding='utf8',newline='\n')
    receipt={'status':'COMPLETE','source':source,'phase':phase,'counts':counts,'costs':costs,
        'research_exit':decision['research_exit'],'p3_gate':gate,'readout_status':result.get('readout_status'),
        'public_sha256':{name:c.sha(report_dir/name) for name in names},'private_arrays_read_by_report':False}
    c.write(report_dir/'REPORT_COMPLETE.json',receipt);return receipt
