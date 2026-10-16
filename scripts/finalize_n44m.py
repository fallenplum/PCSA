"""Verify every exact replay and summarize three questions without selecting a new model."""
import csv,json,math
from collections import defaultdict
import numpy as np
import n44b_common as c

OUT=c.ROOT/'results/n44_mechanism';REPORT=c.ROOT/'report/n44_mechanism'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def avg(x):
    a=np.asarray(list(x),float);a=a[np.isfinite(a)];return float(a.mean()) if len(a) else float('nan')

def markdown(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def risks(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['dataset']].append(float(r['mape_percent']))
    return avg(avg(x) for x in grouped.values())

def js(p,q):
    p=np.asarray(p,float);q=np.asarray(q,float);p=p/p.sum();q=q/q.sum();m=(p+q)/2
    return .5*float(np.sum(p*np.log(np.maximum(p,1e-20)/np.maximum(m,1e-20)))+np.sum(q*np.log(np.maximum(q,1e-20)/np.maximum(m,1e-20))))

def main():
    lock=json.loads((c.ROOT/'configs/N44M_LOCK.json').read_text());assert c.sha(c.LOCK)==lock['original_N44_lock_sha256']
    assert c.sha(REPORT/'PROTOCOL.md')==lock['protocol_sha256']
    for path,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/path)==h
    verification=[];memory=[];gradients=[];views=[];shift=[];corr=[];variance=[];old=read(OUT/'EXISTING_PAIRED_COMPARISONS.csv')
    for planned in lock['replays']:
        task=planned['task'];cell=planned['cell'];name=c.taskname(task);run=OUT/cell/name
        done=json.loads((run/'DONE.json').read_text());assert done['status']=='COMPLETE' and done['state_hash_exact_match']
        assert done['lock_sha256']==c.sha(c.ROOT/'configs/N44M_LOCK.json')
        for path,h in done['artifact_sha256'].items():assert c.sha(run/path)==h,('ARTIFACT_CHANGED',run,path)
        original=c.OUT/'diagnostic'/cell/name/'seed2024/manifest.json';assert c.sha(original)==planned['original_manifest_sha256']
        check=json.loads((run/'REPLAY_VERIFICATION.json').read_text());assert check['status']=='MATCH' and check['selected_state_hash']==planned['selected_hash']
        verification.append(dict(task=name,cell=cell,**check))
        factual={r['battery_id']:float(r['mape_percent']) for r in read(run/'INNER_FACTUAL_METRICS.csv')}
        mi=read(run/'MEMORY_INTERVENTIONS.csv');vu=read(run/'VIEW_INTERVENTIONS.csv');gg=read(run/'GRADIENT_GROUPS.csv')
        for mode in dict.fromkeys(r['intervention'] for r in mi):
            rr=[r for r in mi if r['intervention']==mode and r['split']=='inner'];deltas=[float(r['mape_percent'])-factual[r['battery_id']] for r in rr]
            memory.append({'task':name,'inner_domain':task['inner_holdout'],'cell':cell,'mode':mode,
                'mape_percent':risks(rr),'mean_delta_vs_factual_pp':avg(deltas),'mean_abs_battery_delta_pp':avg(abs(v) for v in deltas),
                'max_abs_battery_delta_pp':max(abs(v) for v in deltas),'permutation_repeats':len({r['permutation_seed'] for r in rr}),
                'not_independent_training_seeds':True})
        usage=read(run/'MEMORY_USAGE.csv');sources=[r for r in usage if r['split']=='train']
        source_sample=np.average([json.loads(r['slot_mass']) for r in sources],axis=0,weights=[int(r['battery_count']) for r in sources])
        source_macro=np.mean([json.loads(r['slot_mass']) for r in sources],axis=0)
        for r in usage:
            r.update(task=name,cell=cell,JS_source_sample_nats=js(json.loads(r['slot_mass']),source_sample),JS_source_macro_nats=js(json.loads(r['slot_mass']),source_macro))
        c.cwrite(run/'MEMORY_USAGE_SOURCE_COMPARISON.csv',usage)
        # This derived table is deliberately outside original per-run DONE: no replays or predictions change.
        for r in gg:
            r=dict(r);r.update(task=name,inner_domain=task['inner_holdout'],cell=cell)
            if r['group']=='ALL':
                norm=float(r['combined_norm']);teacher=next(x for x in gg if x['batch']==r['batch'] and x['group']=='trajectory_teacher')
                no_teacher=math.sqrt(max(0,norm*norm-float(teacher['combined_norm'])**2))
                no_align=math.sqrt(float(r['weighted_prediction_norm'])**2+float(r['weighted_recovery_norm'])**2)
                r.update(hypothetical_clip_without_teacher_grad=min(1,1/max(no_teacher,1e-12)),
                    hypothetical_clip_without_alignment=min(1,1/max(no_align,1e-12)))
            gradients.append(r)
        for mode in dict.fromkeys(r['intervention'] for r in vu):
            rr=[r for r in vu if r['split']=='inner' and r['intervention']==mode]
            delta=[float(r['mape_percent'])-factual[r['battery_id']] for r in rr]
            views.append({'task':name,'inner_domain':task['inner_holdout'],'cell':cell,'mode':mode,'mape_percent':risks(rr),
                'mean_delta_pp':avg(delta),'mean_abs_battery_delta_pp':avg(abs(v) for v in delta),
                'moved_SOC_fraction':avg(r['moved_SOC_fraction'] for r in rr),'moved_temporal_fraction':avg(r['moved_temporal_fraction'] for r in rr)})
        for r in read(run/'CROSS_VIEW_PROBES.csv'):
            # variance-weighted R2 = 1 - MSE / average target variance (in source-standardized units).
            variance.append(dict(task=name,cell=cell,**r,
                derived_target_variance_over_source_global=float(r['standardized_mse'])/(1-float(r['r2'])) if float(r['r2'])<1 else float('nan')))
        if cell=='M0':
            shift.extend(dict(task=name,**r) for r in read(run/'INPUT_SHIFT_BY_DOMAIN.csv'))
            corr.extend(dict(task=name,**r) for r in read(run/'INPUT_ERROR_CORRELATIONS.csv'))
    for filename,rr in [('REPLAY_VERIFICATION_MATRIX.csv',verification),('MEMORY_COUNTERFACTUAL_SUMMARY.csv',memory),
        ('GRADIENT_ALL_GROUPS.csv',gradients),('VIEW_COUNTERFACTUAL_SUMMARY.csv',views),
        ('CROSS_VIEW_PROBE_VARIANCE.csv',variance),('ALL_INPUT_SHIFT_BY_DOMAIN.csv',shift),('ALL_INPUT_ERROR_CORRELATIONS.csv',corr)]:c.cwrite(OUT/filename,rr)
    taskname='outer_RWTH__inner_Stanford_2';st=OUT/'M0'/taskname
    stbase=next(r for r in old if r['task']==taskname and r['cell']=='M0')
    m0memory=[r for r in memory if r['cell']=='M0'];m0views=[r for r in views if r['cell']=='M0']
    memory_table=[];grad_table=[];view_table=[];cka_table=[];shift_table=[];usage_table=[]
    for task in lock['tasks']:
        name=c.taskname(task);domain=task['inner_holdout']
        mr={r['mode']:r for r in m0memory if r['task']==name}
        originalM4=json.loads((c.OUT/'diagnostic/M4'/name/'seed2024/manifest.json').read_text())['summary_row']['inner_mape_percent']
        memory_table.append([domain,f"{mr['factual']['mape_percent']:.6f}",f"{originalM4-mr['factual']['mape_percent']:+.6f}",
            f"{mr['off_same_weights']['mean_delta_vs_factual_pp']:+.6f}",f"{mr['source_mean']['mean_delta_vs_factual_pp']:+.6f}",
            f"{mr['within_domain_wrong_retrieval']['mean_delta_vs_factual_pp']:+.6f}"])
        gg=[r for r in gradients if r['task']==name and r['cell']=='M0']
        ga=[r for r in gg if r['group']=='ALL'];gt=[r for r in gg if r['group']=='trajectory_teacher']
        gs=[r for r in gg if r['group']=='SOC_encoder'];gtr=[r for r in gg if r['group']=='temporal_RAW_encoder']
        grad_table.append([domain,f"{avg(float(r['weighted_recovery_norm'])/max(float(r['weighted_prediction_norm']),1e-12) for r in ga):.3f}",
            f"{avg(float(r['weighted_alignment_norm'])/max(float(r['weighted_prediction_norm']),1e-12) for r in ga):.3f}",
            f"{avg(r['recovery_alignment_cosine'] for r in gt):+.4f}",
            f"{avg(r['prediction_alignment_cosine'] for r in gs):+.4f}",f"{avg(r['prediction_alignment_cosine'] for r in gtr):+.4f}",
            f"{avg(r['clip1_scale_if_this_group_only'] for r in ga):.4f}"])
        uu=next(r for r in read(OUT/'M0'/name/'MEMORY_USAGE_SOURCE_COMPARISON.csv') if r['split']=='inner')
        usage_table.append([domain,uu['top1_unique_slots'],f"{math.exp(float(uu['slot_mass_entropy'])):.3f}",
            f"{float(uu['gate_mean']):.4f}",f"{float(uu['correction_over_direct_norm']):.4f}",f"{float(uu['JS_source_sample_nats']):.4f}"])
        vv={r['mode']:r for r in m0views if r['task']==name}
        view_table.append([domain]+[f"{vv[k]['mean_delta_pp']:+.6f}" for k in ('SOC_wrong','temporal_RAW_wrong','both_independent_wrong','both_same_wrong')])
        cc=read(OUT/'M0'/name/'VIEW_SIMILARITY.csv')
        cka_table.append([domain]+[f"{float(next(r for r in cc if r['split']=='inner' and r['scope']=='all' and r['representation']==rep and r['adjustment']=='none')['debiased_cka']):.4f}" for rep in ('pooled_pre','pooled_post','flatten_post')])
        sr=next(r for r in shift if r['task']==name and r['split']=='inner')
        shift_table.append([domain,f"{float(sr['SOH100_real_mean']):.4f}",f"{float(sr['RAW_nn_over_source_LOO_median_mean']):.3f}",
            f"{float(sr['SOH_nn_over_source_LOO_median_mean']):.3f}",f"{100*float(sr['M0_bias_real_soh_mean']):+.3f}"])
    functional=next(r for r in m0memory if r['task']==taskname and r['mode']=='off_same_weights')
    observed={'Stanford_comparison':'M0 better than SADT, worse than SOH-only MLP; not a controlled claim that RAW causes negative transfer',
        'Stanford_M0_MLP_gap_pp':-float(stbase['mean_gain_pp']),'Stanford_M0_battery_win_fraction':float(stbase['positive_battery_fraction']),
        'Stanford_bias_soh_pp':float(stbase['mean_bias_real_soh_pp']),
        'Stanford_same_weight_memory_off_delta_pp':functional['mean_delta_vs_factual_pp'],
        'architecture_modified':False,'new_model_promoted':False,'causal_root_cause_fully_identified':False}
    c.jwrite(OUT/'CONCLUSIONS.json',observed)
    report=f'''# N44 机制后续：Stanford_2、MDPM与双视角

## 执行范围

对既有M0/M4/M6/M7、四个source-internal任务、seed2024完成16项选中状态重放。**16个selected SHA与原N44一致，逐epoch source-validation轨迹和样本次序逐项核验**。没有保存checkpoint，没有训练新forecasting网络，没有修改完整Decoder、数据、损失、epoch选择或旧N44结果。置换三次不是训练三种子。

重放只恢复既有已选权重，不增加独立统计样本；本报告不能声称新模型提升或外层LODO验证。原架构与论文不同的信息条件仍成立：零条件元信息、固定canonical索引而非真实SOC；见SAMPLING_SEMANTICS.json和N44主报告。

## 1. Stanford_2究竟失败在哪里

先纠正参照：完整锚定M0为4.514458%，优于SADT的5.711384%，但弱于SOH-only MLP的2.966462%。它不是相对SADT的负迁移，也没有“去掉RAW就一定更好”的同架构证据：旧M3在该域为6.000114%。原生ABS完整N0为4.331633%，同样弱于小MLP，因此不能把差距全部归因于锚定坐标。

在101块Stanford电池上，M0只在{float(stbase['positive_battery_fraction'])*100:.2f}%优于S1，平均差距{-float(stbase['mean_gain_pp']):.6f}pp，平均有符号误差{float(stbase['mean_bias_real_soh_pp']):+.4f}个SOH百分点。不是少数异常电池单独造成的均值差。

{markdown(['内部域','SOH100均值','RAW NN/源LOO中位数','SOH NN/源LOO中位数','M0偏差SOH pp'],shift_table)}

NN使用270维早/晚局部canonical曲线描述和100点SOH两套特征；填补、StandardScaler、LedoitWolf及NN参考全部只拟合source-train。表中的倍率受源样本密度、特征尺度与描述方式影响，不是物理距离。不同域在不同outer-source组成下计算，不能直接当同一参照的跨任务OOD排名。

SAMPLING_UNITS_BY_DOMAIN.csv逐域核对第四通道、float16和前后半段电流符号；不重读原始PKL、不重建缓存。loader的current_voltage分支为V、C-rate、Ah，canonical新增第四通道是linspace索引。Q的绝对Ah尺度和不同电压范围可能携带工况/电池规格信息，但这不是已证明的错误来源。N37仅29个source重建匹配capacity分支，不能扩大为全缓存分支证明。

误差与输入关系完整列于ALL_INPUT_ERROR_CORRELATIONS.csv；在同一内部域内计算，避免只凭跨dataset相关性解释结果。全部特征保留，不事后挑一种OOD距离：若不同距离与误差方向不一致，只能说明单一距离不足解释失败，不能证明domain shift不存在。

Stanford域内，RAW最近邻距离与M0相对S1的误差差距Spearman为−0.0082，RAW收缩Mahalanobis距离为+0.2858；SOH100为+0.3479，已观测SOH10→100变化为+0.5068。这些探索性相关没有干预控制，也没有多重检验显著性声明。它们将后续关注点指向前缀状态/变化对应的跨域标定，而不支持“距离越远就是唯一原因”。

![源验证与Stanford内部域风险、逐电池误差](figures/N44M_Stanford.png)

图1：左侧source-validation为已知源域等权MAPE，内部域仅Stanford；右侧使用全部101块电池。相关性不代表前缀变化导致模型失败。

**当前回答：** 证据支持系统性的偏低预测与跨域标定差距，输入/采样语义存在明确适配边界；尚未因果定位为某一个归一化错误或SOC错误。不能把相关性或源码边界直接包装成唯一失败原因。

## 2. MDPM：训练收益与真实检索作用要分开

所有下表符号均为“干预后MAPE−factual”，正值表示干预恶化。重训M4与同权重关闭检索不是同一种实验。

{markdown(['域','M0 %','重训M4−M0 pp','同权重关闭 pp','source均值替换 pp','域内错配检索 pp'],memory_table)}

Stanford直接关闭仅变化{functional['mean_delta_vs_factual_pp']:+.6f}pp，逐电池绝对变化均值{functional['mean_abs_battery_delta_pp']:.6f}pp、最大{functional['max_abs_battery_delta_pp']:.6f}pp。不能将重训消融的全部收益记为个体化检索贡献，也不能从均值小直接说每块电池都无影响。三个置换seed的全部逐电池结果保留。

MEMORY_USAGE_SOURCE_COMPARISON.csv给出每域Top1/Top2、质量熵、使用槽、gate及source-reference JS；跨域JS分别使用源样本加权/域等权参考。低槽使用不自动等于无效：应与source均值替换和错配干预共同看。M4的检索不参与预测，其未使用检索不可当作学到的有效Memory。

{markdown(['M0内部域','Top1使用槽数','质量熵有效槽数','gate均值','gated memory/direct范数比','JS源样本参考'],usage_table)}

### 融合接口的严格尺度性质

公开代码先将Memory slots单位化，再用非负且和为1的TopK权重求和。因此在精确算术下，`||v_mem||₂≤1`；sigmoid gate逐维在[0,1]，进一步有`||g⊙v_mem||₂≤1`。Direct projection `d`没有同样的范数约束。上表报告实测范数比例，不能仅凭此比例断定输出贡献，因为输出矩阵可能放大特定方向；同权重关闭与错配干预才直接补充输出端证据。

这是一项具体的接口不对称，不是“性能必然失败”的定理。它使**teacher–检索–GatedFusion接口的监督/尺度一致性**成为有根据的后续检验候选；本轮未训练新的scale、projection或loss，不能预设改后有收益。

### 梯度依赖

{markdown(['M0域','100×rec/pred范数','10×align/pred范数','teacher rec-align cos','SOC pred-align cos','Temporal pred-align cos','全模型clip系数均值'],grad_table)}

固定source-train四批、FP32、dropout关闭、无optimizer step。范数之比是各损失加权梯度的比值，不是总目标实际更新份额，梯度相互抵消时尤其不能直接相加。

结构链：prediction不经过训练专用TrajectoryEncoder/Recovery；recovery不直接经过forecasting encoder；alignment连接检索与teacher。全模型共同clip仍耦合这两个参数集合。GRADIENT_ALL_GROUPS.csv保留各层而非只看全局cosine，含去teacher/去alignment的假想裁剪系数，**它们不是训练改进实验**。共享numel指计算图可达张量，不能理解成所有scalar都非零更新。

负cosine仅表示选中状态下的局部一阶冲突：`L_b(theta-eta*g_a)=L_b(theta)-eta*g_b^T*g_a+O(eta²)`；不能当作训练全程冲突、AdamW更新幅度或跨域因果解释。尤其不能把teacher上的recovery-alignment冲突偷换成encoder上的prediction-alignment冲突。

实测四任务teacher的recovery–alignment平均cosine均为负；SOC/Temporal的prediction–alignment则随任务和参数组改变正负，未形成统一的forecast-encoder冲突结论。加权辅助梯度范数较大与共同clip提供优化耦合证据，但不等同于已经证明其造成预测损失。

![重训与同权重检索干预、分组梯度](figures/N44M_Memory.png)

图2：右侧每点为一个固定source-train批次，不使用内部域标签求梯度；左侧重训消融与推断干预的差不能直接分解为因果训练收益。

**当前回答：** 存在检索使用、辅助目标和共同裁剪的不同作用路径；域间不稳定需要由这些实测分开解释。仅凭M0/M4/M6/M7还不能确认“辅助监督与检索目标失配是唯一根因”，本轮也未改变或验证新的辅助损失配方。

## 3. 双视角是否在重复学习

旧风险交互并不等同表征互信息。这里使用[CKA](https://proceedings.mlr.press/v97/kornblith19a.html)比较几何，并分别测量实际sourceNorm/位置编码前后的token，全部原始值和去偏差估计保留。

{markdown(['M0内部域','pooled前 debias CKA','pooled后 debias CKA','flatten后 debias CKA'],cka_table)}

池化前SOC与Temporal RAW；池化后/flatten是Decoder实际接收的SOC与Temporal+SOH token。它们不是同一个变量，不能择最高CKA证明冗余。高维去偏差估计可能为负或未定义，未强行裁剪；样本少于4不报告CKA。source-fitted SOH/domain调整在未知域可能外推失配，调整后CKA也不等于严格的条件独立性检验。

source-only Ridge预测一个视角的pooled表示，比较SOH-only与SOH+另一视角，固定alpha10。CROSS_VIEW_PROBE_VARIANCE.csv同时保留标准化MSE、R²和相对源全局的域内方差；低域内方差会使R²极端负值，不能将MSE低或源验证R²高单独当作跨域充分冗余。

### 完整Decoder不变的对应关系干预

{markdown(['M0域','错配SOC pp','错配Temporal RAW pp','独立错配两视角 pp','同供体错配两视角 pp'],view_table)}

保留全部130tokens、原SOH历史/Anchor及完整Decoder，只更换同dataset电池间的RAW表征对应。单例保留并报告moved fraction；干预重复不是训练重复，也不是可部署的批次预测方法。域内交换保留域线索，所以变化小只说明在该域观测范围内，对个体RAW对应不敏感，不证明跨域RAW先验无用或信息被encoder彻底丢弃。

实际结果并非四域一致：MATR错配Temporal RAW后变差约0.0560pp，说明该选中状态利用了个体对应；ISU与Tongji相同干预反而改善；Stanford两视角独立错配仅变化约+0.00085pp。Stanford的高前池化CKA（0.8913）在实际Decoder输入池化后降至0.0478，因此不能把编码早层相似性直接写成最终表征重复。

![双视角几何与完整Decoder内对应关系干预](figures/N44M_Views.png)

图3：CKA不同列比较的变量定义不同；右图正值表示置换恶化。三次干预均值不是三训练种子结论。

**当前回答：** 是否几何重复依赖具体层和表征定义；风险负交互不足以裁掉一个视角。是否独立有用应结合完整Decoder的对应关系敏感性，不能只凭CKA。两视角训练移除仍有收益，而域内对应关系可能作用较弱，这两项并不矛盾。

## 科研判断、优势与风险

优势：精确恢复原选中权重；完整Decoder与任务不变；将重训、同权重干预、几何和梯度四类证据分开。原N44数值和负结果没有覆盖，没有新增架构获益声明。

风险：只有seed2024及四个内部任务；CKA/源拟合残差/梯度局部性/特征距离都有解释边界。没有新的物理对齐、真实工况元信息或因果实验，不能宣布唯一根因或否定完整论文机制。置信度：所列实际行为与hash核验高；机制解释中；跨seed、外层和唯一因果解释低/未证实。

**后续决策：本轮不晋级新模型，不新增Decoder或堆叠模块。** 后续优先验证MDPM的teacher–检索–GatedFusion接口：区分个体检索贡献与辅助训练作用，直接验证目标坐标、teacher梯度耦合及融合尺度的独立影响。上述是待验证假设，不是已经有效的新网络。双视角没有可据高CKA直接删除的证据；若改接口，仍须保留完整Decoder和同信息对照。当前没有新的CCF B/A算法收益证据。

文献：[BatteryMFormer](https://arxiv.org/abs/2605.27044)、[CKA/ICML2019](https://proceedings.mlr.press/v97/kornblith19a.html)、[Gradient Surgery/NeurIPS2020](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)。梯度诊断借鉴其定义，没有实施PCGrad或宣称收敛保证。
'''
    REPORT.mkdir(parents=True,exist_ok=True);path=REPORT/'N44_MECHANISM_REPORT.md';path.write_text(report,encoding='utf-8')
    c.jwrite(OUT/'DONE.json',{'status':'COMPLETE','exact_replays':len(verification),'original_forecast_model_changed':False,
        'new_architecture_trained':False,'new_forecast_performance_claim':False,'report_sha256':c.sha(path),
        'lock_sha256':c.sha(c.ROOT/'configs/N44M_LOCK.json'),'outer_used':False})
    print(json.dumps({'exact_replays':len(verification),'conclusions':observed}))

if __name__=='__main__':main()
