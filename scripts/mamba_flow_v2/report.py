"""Chinese evidence report from fixed selections, native risks and manifests."""
from pathlib import Path
import csv
import json
from . import common as c


def rows(path):
    with Path(path).open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def fmt(value):
    if value is None or value == '': return '不可估'
    if isinstance(value, bool): return '通过' if value else '未通过'
    if isinstance(value, float): return f'{value:.9g}'
    return str(value).replace('|', '\\|').replace('\n', ' ')


def table(headers, records):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'] +
                     ['| ' + ' | '.join(fmt(v) for v in record) + ' |' for record in records])


def generate(lock, ledgers, readouts, gate):
    decisions = {phase: c.read(c.PUBLIC/phase/'RESEARCH_DECISION.json') for phase in ledgers}
    complete = [r for values in ledgers.values() for r in values]
    counts = {'started':len(complete),'completed':sum(r['status']=='COMPLETE' for r in complete),
              'failed_or_limited':sum(r['status']!='COMPLETE' for r in complete),
              'conditional_not_started':0 if gate['status']=='APPROVED' else 8,
              'effective_successful_updates':sum(r.get('effective_successful_updates',0) for r in complete),
              'physical_charged_updates':sum(r.get('physical_charged_updates',0) for r in complete),
              'real_data_debug_optimizer_updates':0,'new_full_model_synthetic_optimizer_updates':0,
              'new_Ridge_fits':0,'outer_evaluations':0}
    p1,p2 = decisions['P1'],decisions['P2']
    p3 = decisions.get('P3')
    labels = [p1['finding'],p2['carry_finding'],
              p3['finding'] if p3 else 'EXTERNAL_NOT_TESTED_SOURCE_VALIDATION_GATE',
              'NOVELTY_NOT_YET_ESTABLISHED']
    if p2['development_resource_pass'] and p3 and p3['development_resource_pass']:
        followup = '把本轮内部终态投影列为受控预测候选，仍须同信息现代强基线及未暴露验证后才讨论方法立项；不自动继续训练。'
    elif p2['internal_carry_direction_supported']:
        followup = '保留内部终态投影的有限方向性证据；未通过的资源或外部范围不晋级，不能以可接入状态替代可用新预测器。'
    else:
        followup = '本轮不支持把真实SSM终态接入未来头作为稳定收益来源，停止该候选晋级；保留通用Flow及所有正负对照，不推断全部Mamba无效。'
    intro = '**研究标签：**' + '；'.join(labels) + '。\n\n**主要后续决定：**' + followup
    parts = ['# Mamba真实内部状态延续：连续研究报告\n',intro,
        '## 执行身份、范围与数量\n',
        f'固定起点 `{c.BASE}`，新分支 `{c.BRANCH}`；执行锁SHA256 `{c.sha(c.LOCK)}`。旧分支、旧权重及负报告不覆盖。正式P1=8个GRU-B，P2=8个Carry/Bypass，条件P3最多8个MATR模型；不同划分不互用权重。',
        table(('实际启动','完成','失败/受限','条件未启动','成功更新','实际计费更新','真实调试更新','新Ridge拟合'),[tuple(counts[k] for k in ('started','completed','failed_or_limited','conditional_not_started','effective_successful_updates','physical_charged_updates','real_data_debug_optimizer_updates','new_Ridge_fits'))]),
        '每阶段8单元各最多800成功更新/1000attempt，阶段成功上限6400、含恢复物理计费上限6600。三个阶段分账；实际废弃/恢复/AMP跳步均留账。固定每25步验证、minimum200、patience6、AdamW3e-4、wd1e-4、batch32、clip1、原masked Query MSE。BF16训练、FP32 SSD/状态流累积和评估，TF32关闭。合成恢复测试的toy优化不属于真实数据或完整模型科学拟合；本轮完整模型合成optimizer更新0。',
        '## 问题拆解与信息合同\n',
        '只问给定前100条provided VIQ/SOH及mask后，实际最后跨记录Mamba SSD记忆是否在未来预测中提供必要的独立增量。预算A不给协议；B另给已知计划C-rate。原V1.1容量支持、人口、G1/G2与MG1/MG2、scaler、128query及本电池anchor不变。未来VIQ、未来测量、寿命或未来有效长度不进入模型。provided记录不等于重新认证的仪器循环。',
        'ISU仍为已暴露开发集合；MATR为同来源每模型协议留出重新训练，不是ISU到MATR零样本迁移。跨MG test均有另一MG source角色，不能称全局未见。完整私有角色身份与alias原件引用由DATA_MANIFEST绑定；公开仅统计和哈希。',
        '## P0：支持失效边界与旧Flow路线\n',
        '原all与B_joint评分复算最大差0。ISU各3/128、MATR各72/128 canonical节点无源训练监督；但四任务原test实际评分点均在source-train已观测dense支持内，最近canonical节点也有支持，超出最大受训query的评分点为0。MATR最大受训query2223，test最大观测仅878/1015。故72个无监督节点不能直接解释旧MATR主指标失败；不能用删除这些节点/电池来救援主表。',
        '旧8个ISU Flow selected模型仅在source-train/val作预登记no_grad四路干预。对称代数分解中传播路线的绝对敏感度份额约89%、near约94%；不是纯显式time旁路。但它传播的是池化64维z，不是真实SSM缓存；份额依赖干预、尺度与分解，不能称因果贡献或生物解释，也未据此调整新模型。完整分位与逐query结果见 [FLOW_STATE_ROLE](FLOW_STATE_ROLE.md)、[SOURCE_SUPPORT_VS_FAILURE](SOURCE_SUPPORT_VS_FAILURE.md)。',
        '## P2理论与实际替换位置\n',
        '实际S100为[B,8,16,16]，从最后history层同次in_proj、causal conv、Delta/x/B/C提取，观测输出仍走旧dense SSD。缺失槽原本仍可能通过bias/norm/conv更新缓存，保留该语义，没有暗改成无效槽no-update。',
        '固定rank1因子化P(z)、Sinf(z)；Lambda=softplus(g(z))*exp(A_log)，正scale初bias−2。Carry=S100+P，Bypass=P。两者总参数153616（ISU），新增driver19240，结构与初值完全相同。未来增量与固定C100收缩后经同层out_proj得到64维修正，旧common rate/drift、time和anchor-subtraction readout共同保留。没有future x/z/C/B输入，不是完整官方未来token selective update。',
        '精确代数：`(S(t)-Sinit)C100=(1-exp(-Lambda*t))*[(Sinf-Sinit)C100]`。因此未来只看128维C100投影、最多8个指数模式；全2048维state并非都可观测。自由正scale可补偿A_log，不证明物理同谱；latent半群不推出SOH单调、有界或物理状态可识别。完整层替换地图、零空间和证明见 [SSM_MECHANISM_AND_LAYER_MAP](SSM_MECHANISM_AND_LAYER_MAP.md)。这属于可核验边界，不是新定理主张。',
        'P1原GRU-B直接复用旧core；P2同容量Bypass是新增状态头容量控制。对旧pooled Flow的差异同时包含新增driver与函数类，不称纯缓存因果。Mamba/GRU总参数不同，不能把B的模型间差称纯容量排除。',
        '## P3源验证准入（先于任何新test评分）\n',
        '**P3准入：**'+gate['status']+'。只用P2选中source-val预测，与Bypass及旧pooled Flow按两seed风险配对后在每G比较full>0且near恶化≤5%。这是任务第5节进入条件；第6节2%/0.0005/60%组资源规则单独评价，不拿test决定P3，也不添加CI排零门槛。',
        table(('预登记源验证条件','结果'),list(gate['gates'].items()))]
    for phase in ledgers:
        d=decisions[phase]
        overall=rows(c.PUBLIC/phase/'TEST_OVERALL.csv')
        comparisons=rows(c.PUBLIC/phase/'PAIRED_CONTRASTS.csv')
        parts += ['## '+phase+'：原人口、两种子及同电池近远端\n',
            '结果标签：'+d['finding']+'。MAE/RMSE单位为真实SOH比例；误差=.2*(encoded_pred−target)。先电池再协议组等权、再G与seed平均风险，不集成预测。RMSE逐电池开方后同层级平均。near101–200、mid201–500、far501–5000；B_joint固定同电池同时有near/far支持。',
            table(('模型','窗口','人口','MAE','RMSE','bias','电池','组','评分点'),[
                (r['model'],r['window'],r['population'],r['mae'],r['rmse'],r['bias'],r['batteries'],r['groups'],r['points'])
                for r in overall if r['seed']=='mean' and r['subset']=='all']),
            table(('candidate−baseline','人口','窗口','绝对收益','相对收益','改善电池比例','改善组比例','电池','组','状态'),[
                (r['contrast'],r['population'],r['window'],r.get('gain_abs'),r.get('gain_rel'),r.get('improved_battery_fraction'),
                 r.get('improved_group_fraction'),r.get('paired_batteries'),r.get('tested_groups'),r['status']) for r in comparisons]),
            '正收益=baseline MAE−candidate MAE。逐G/seed/组、全部未改善组与预测范围见同阶段CSV，不挑最好域/seed。bootstrap2000次、seed20261029，先平均配对seed风险再在G内重采样协议组；不把seed当独立电池，不包含重训/选模不确定性，CI不作额外门槛。所有主比较及B_joint CI见该阶段BOOTSTRAP.json。',
            '结构/资源判定：\n\n```json\n'+json.dumps(d,ensure_ascii=False,sort_keys=True,indent=2)+'\n```']
    parts += ['## 工程验收、限制与机制解释\n',
        '真实S100与串行递推/逐token读出/梯度、full-state与128维收缩等价、S(0)、固定context组合、乱序重复query、single-anchor、mask/NaN、CPU/CUDA与BF16路径均按固定合成验收；源训练固定样本内部context验证通过原容差。源码、测试、参数/梯度路径和资源测量身份见MODEL_ACCEPTANCE_AND_PROFILE与SOURCE_TRAIN_INTERFACE_CHECK。原旧模型40项查询检查39通过、1项严格容差FAIL继续保留，不改阈值或声称所有旧检查通过。',
        '本实现仍为纯PyTorch密集SSD O(L²)，不引用官方融合线性scan效率来为其背书。解析forward FLOPs不包含所有非线性/反向，合成两次计时不能推断精度方案速度优劣。正式耗时、训练/总峰VRAM、晚best与选中身份如下：',
        table(('phase','G','模型','seed','状态','有效更新','物理计费','best','late-best','参数','有梯度张量参数','非零梯度张量参数','训练秒','训练峰VRAM'),[
            (phase,r['split'],r.get('model',r.get('arm')),r['seed'],r['status'],r.get('effective_successful_updates'),r.get('physical_charged_updates'),
             r.get('best_step'),r.get('late_best_at_budget'),r.get('registered_parameters'),r.get('forward_gradient_parameters'),
             r.get('nonzero_gradient_parameters'),r.get('seconds'),r.get('training_peak_vram_bytes')) for phase,values in ledgers.items() for r in values]),
        '优势：区分pooled与实际SSD state、真同初值同容量Bypass、GRU-B缺失对照补齐、源验证外部准入、支持审计与完整负结果。风险：固定C读出可观测性窄、状态/时间/pooled上下文联合优化仍有多种解释、缺失模式可编码来源、协议组/两seed与开发暴露限制外推，尚缺同合同现代强基线和未暴露验证。',
        '可以写：本轮条件下缓存终态投影的实际配对增量及范围、通用/特定head信号、源验证门槛与外部正负结果、精确代数可观测性。不能写：首次电池Mamba/状态延续、已反解物理退化、latent稳定等于SOH稳定、不同合同数字混排、已达到CCF标准。Mamba2官方已有state cache，PhyMamba已有老化特征调Delta；更多近邻见METHOD_AND_PRIOR_ART。',
        '## 最终研究决定与停止\n',followup,
        '执行身份/数值重放的置信度由验收与独立核验确定；有符号模型增量不是物理因果。若资源或外部未通过，如实停止；若全部通过，也只成为下一步候选，仍须更强同信息现代基线与未暴露验证。本轮不自动增加种子、骨干、非线性动力学、mask修复、校准或outer。',
        '拓展思考：可更新位置应由可观测性、选择性写入/读取或预测函数失效证据指向，而不是以更复杂模块命名替代问题。\n\n你可能想知道：本轮的完整状态/收缩计算等价不增加训练臂；它说明哪些内部自由度未来无法看见，并不证明未观测方向在其他任务无用。']
    text='\n\n'.join(parts)+'\n';c.public_guard(text)
    main=c.REPORT/'MAIN_REPORT.md';main.write_text(text,encoding='utf8',newline='\n')
    short='\n\n'.join(['# 最终研究决定\n',intro,
        table(('启动','完成','失败/受限','条件未启动','成功更新'),[(counts['started'],counts['completed'],counts['failed_or_limited'],counts['conditional_not_started'],counts['effective_successful_updates'])]),
        'P3源验证准入='+gate['status']+'；新Ridge拟合0、真实数据调试optimizer0、outer0。',
        'P0已排除“72个无监督query承载了原MATR评分点”的解释；真实缓存未来只可观测128维投影、最多8指数模式。完整结果、近远端反例与实际层替换边界见MAIN_REPORT及SSM_MECHANISM_AND_LAYER_MAP。',
        '旧查询严格容差1项FAIL保留；未知物理状态、原创性及CCF接受水平不由本轮直接建立。'])+'\n'
    c.public_guard(short);final=c.REPORT/'FINAL_RESEARCH_DECISION.md';final.write_text(short,encoding='utf8',newline='\n')
    c.write(c.REPORT/'REPORT_COMPLETE.json',{'status':'COMPLETE','counts':counts,'labels':labels,
            'P3_source_validation_gate':gate['status'],'lock_sha256':c.sha(c.LOCK),
            'public_sha256':{p.name:c.sha(p) for p in (main,final)},'new_fits_or_model_selection_by_report':False})
