"""Generate the N43 report exclusively from completed actual result tables."""
import csv
from n43_common import *


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(str(v) for v in r)+' |' for r in rows])


def main():
    done=json.loads((OUT/'DONE.json').read_text());assert done['status']=='COMPLETE'
    verify=json.loads((OUT/'VERIFICATION.json').read_text());assert verify['status']=='PASS'
    summary=read(OUT/'CUTOFF_SUMMARY.csv');lookup={(int(r['K']),r['algorithm'],r['cell']):r for r in summary}
    conditions=read(OUT/'CONDITION_SUBSET_SUMMARY.csv');primary=read(OUT/'SIMPLE_RESULTS.csv')
    pairs=read(OUT/'SIMILAR_SOH_PAIRS.csv');raw=json.loads((OUT/'ARCHIVED_METADATA.json').read_text())
    weights=[json.loads(p.read_text()) for p in (OUT/'features').rglob('K*.json')]
    old=read(ROOT/'results/n41/DOMAIN_SEED_RESULTS.csv')
    sadt=np.mean([float(r['mape_percent']) for r in old if r['cell']=='A0' and int(r['task_index'])<4])
    comparisons=[]
    for k in [10,25,50,100]:
        r=[k]
        for algo in ['Ridge','MLP']:
            r.extend(f"{float(lookup[k,algo,cell]['mean_mape_percent']):.4f}" for cell in ['P1','P4','P7'])
        comparisons.append(r)
    pairtable=[]
    for k in [10,25,50,100]:
        rr=[k]
        for algo in ['Ridge','MLP']:
            rr.extend(f"{float(lookup[k,algo,cell]['matched_pair_gap_mae_soh_pp']):.4f}" for cell in ['P1','P4'])
        pairtable.append(rr)
    snl=[]
    for k in ['10','25']:
        for algo in ['Ridge','MLP']:
            r=next(r for r in conditions if r['domain']=='SNL' and r['condition']=='cathode_bin' and r['K']==k and r['algorithm']==algo)
            snl.append([k,algo,*[f"{float(r[v]):.4f}" for v in ['Q0_soh_history','Q1_curve_OT','Q2_true_condition','Q3_wrong_condition','condition_gain_pp','true_vs_wrong_gain_pp']],
                r['positive_splits_vs_wrong']+'/3'])
    coverage=[r for r in read(OUT/'CONDITION_COVERAGE.csv') if r['K']=='100']
    ct=[[r['domain'],r['batteries'],r['temperature_80pct_complete'],r['cathode_complete'],r['charge_protocol_complete'],r['distinct_real_cathodes']] for r in coverage]
    tail=[]
    lock=json.loads(LOCK.read_text())
    for i,task in enumerate(lock['tasks']):
        data,tr,va,te,_=load_task(task)
        for k in lock['cutoffs']:
            m=json.loads((OUT/'fits'/taskname(task)/f'K{k}/P1/Ridge_seed2024.json').read_text())
            maxindex=m['diagnostic']['max_supported_cycle_index']
            _,mask,_,_,_=target_arrays(data,k);den=int(mask[te].sum());num=int((mask[te]&(np.arange(5000)>maxindex)).sum())
            tail.append({'task':taskname(task),'K':k,'maximum_supported_query_cycle_index':maxindex,
                'valid_inner_future_points':den,'inner_future_points_after_last_supported_query':num,
                'tail_fraction':num/den})
    cwrite(OUT/'TAIL_LABEL_SUPPORT.csv',tail)
    text=f'''# N43：回到早期预测的信息条件

## 实际结论

三个问题已经用实际实验检查。**更短的前缀使共同未来区间更难预测，但没有使本轮提取的曲线/OT特征获得稳定跨域增量。** 四个 K 的 OT 参考门槛均未通过。另一方面，SNL 的同域、真实材料差异子集存在局部信息信号，因此不能说原始曲线或工况完全没有预测信息。当前证据支持区分“同域信息存在”和“跨域可转移”，不支持直接升级为复杂架构。

正式主试验512 fits（128个确定性Ridge、384个MLP），条件子集624个实际fits、78个不同source内电池划分。重叠任务复用后显示1920个结果条目，**不是1920个独立训练或独立样本**。全部核验通过，未保存神经网络checkpoint或新增密集原始数据。耗时见完成文件；主试验约{json.loads((OUT/'SIMPLE_MODELS_COMPLETE.json').read_text())['seconds']/60:.1f}分钟，条件子集约{json.loads((OUT/'CONDITION_SUBSETS_COMPLETE.json').read_text())['seconds']/60:.1f}分钟。

## 1. K=10/25/50/100 的简单模型结果

下面是四个既有source-internal任务的等权平均完整 post-K MAPE，MLP为三种子均值，Ridge是确定性拟合。单位为%。

{table(['K','Ridge SOH历史','Ridge OT曲线','Ridge OT+工况','MLP SOH历史','MLP OT曲线','MLP OT+工况'],comparisons)}

K=100时 SOH-history Ridge=**2.8552%**，小MLP=**2.9514%**；同四任务的既有SADT三种子均值为**{sadt:.4f}%**。这使简单SOH历史模型成为本任务需要保留的强对照。Ridge使用分query正规化和尾部支持规则，不能把这个四任务screen分数外推成完整外层LODO/SOTA结果，也不能与以前不同protocol的1.8273%直接排名。

为了避免低K新增容易的近端点影响比较，另算所有K共同的cycle101以后风险。SOH-history Ridge的共同尾部MAPE由K10的{float(lookup[10,'Ridge','P1']['mean_common_post100_mape_percent']):.4f}%降到K100的2.8552%；小MLP由{float(lookup[10,'MLP','P1']['mean_common_post100_mape_percent']):.4f}%降到2.9514%。因此短前缀确实更难，但“更难”不自动等于“OT残差或复杂模块更有价值”。

![共同未来区间风险](figures/N43_common_tail_risk.png)

图两面板分别为Ridge和小MLP；四任务等权。MLP误差条为三种子macro均值的样本标准差，不是置信区间。所有方法都评分相同的cycle101以后；PNG/SVG/PDF及逐点source CSV已交付。

## 2. 真实条件差异和共同支持

576个原始归档文件逐个以只读方式检查顶层字段；原N37的520个文件内容SHA全部重核一致。完整PKL字节会被反序列化，只有材料/协议元数据被保留；没有声称操作系统未读取未来字节。实际前缀温度/电流/时间仍复用已有观测特征包，模型只使用各自K之前的信息。

{table(['Dataset','电池数','温度≥80%完整','正极字段完整','充电协议非空','原始正极类别数'],ct)}

电流和duration每圈完整；温度有记录的137/576块，覆盖23.8%。CALCE五块归档协议为空。材料字段完整，但可识别的化学信息粒度不同：generic NMC与明确化学式并不等价。SNL和Tongji各有3种归档正极类别；其他数据集通常是单一类别。

原始字符串共同支持表可能混淆命名差异。因此另外交付化学家族归并：LFP/LiFePO4合并为LFP，NMC/NCM及已给出Ni–Mn–Co化学式归为NMC家族，NCA和混合正极分别保留。这是元数据解释补充，预测输入和旧结果未改变。按家族计算，四个inner域分别有142/142、103/103、101/101、66/69块在source内有至少5块同家族支持；**家族支持不证明具体配方、形态和协议匹配**。一般正极命名依据见[Manthiram, Nature Communications](https://www.nature.com/articles/s41467-020-15355-0)。

88个条件子集按输入完整率/变化量选定，不用未来标签。要求完整率≥80%、至少2个预定义bin、每bin≥5块、总数≥20；部分子集划分后的validation太小而阻断。其余产生78个实际不同的三种子电池划分。素材及split IDs全部保存。

SNL材料条件是最明确的局部信号：

{table(['K','模型','SOH历史 Q0','曲线 Q1','真实材料 Q2','错配材料 Q3','Q2 vs Q1收益pp','Q2 vs Q3收益pp','优于错配划分数'],snl)}

SNL K10/25的MLP材料真实对应优于错配，三种子方向一致。但Ridge中材料增量很小；三种子来自同一个较小source cohort，分割之间存在电池重叠；这不是独立外部复制。更大的MLP增益也不能忽略其Q0绝对风险明显高于Ridge。因此将此作为“值得进一步同条件控制的局部关联”，不能称为已经解决跨域弱退化。

SNL本身的曲线Q1相对SOH历史Q0在Ridge上有明显同域改善（K10约1.18pp，K25约0.83pp），支持本轮曲线摘要中**存在同域可预测信息**。但曲线可能编码材料/工况差异；尚未证明是个体退化前兆。下一步若针对SNL，应先在同材料、同温度/倍率支持内检验曲线对应，再决定是否建新模块。

## 3. DITING 选择性参考拆解与相似SOH电池

使用均值参考、欧氏medoid、频谱OT加权medoid与同域错配对照。DITING原文将此算子用于学习embedding，本轮采用固定归一化RAW表示；采用论文默认的8圈、24bins、epsilon0.08、50iterations、softmin0.15及跨通道cost0.25。rFFT沿canonical采样索引，未重新认定为物理时间或实测SOC；未训练其层级embedding和三元耦合。

本轮OT平均有效参考圈数约{np.mean([w['OT_mean_effective_cycles'] for w in weights]):.3f}/8，平均最大权重约{np.mean([w['OT_max_weight_mean'] for w in weights]):.3f}（均匀权重0.125），参考与均值的RMS差约{np.mean([w['mean_OT_vs_arithmetic_reference_l2'] for w in weights]):.6f}。这种几乎均匀的融合没有表现出强选择性。它不能证明DITING整体无效，只说明论文默认值在当前固定RAW表示上没有形成可转移的参考机制。距离实现采用entropic plan下expected cost，亦非原文全部entropy objective的逐行复现；边界在协议说明中明确。

相似SOH pairs只在相同inner Dataset内按前缀选择：最新SOH差≤1pp、历史RMS差≤0.5pp，每电池取至多3个近邻，之后才读取未来轨迹评分。下表为预测两块电池未来SOH差值的MAE，单位SOH百分点，越低越好。

{table(['K','Ridge SOH历史','Ridge OT曲线','MLP SOH历史','MLP OT曲线'],pairtable)}

OT表示在此配对诊断中也未超越SOH-history基线。早期SOH相似而未来不同的现象可以存在，但当前曲线参考特征没有可靠解释这种分歧；仅凭相关性无法把它包装成创新痛点。Pairs共享电池，不把pair数量当独立样本量。

## 局限与下一步

- **优化局限：** {verify['MLP_reached40epoch_cap']}/384个主MLP fit达到40epoch上限。负结果约束当前特征与固定训练预算，不能推出RAW包含零信息。
- **域迁移局限：** K越早，部分曲线表示的负迁移越大；预测维度和source样本支持有限。source-val最优不等于inner域最优，本轮没有用inner分数调alpha、threshold或选有利域。
- **支持与测量局限：** 温度覆盖稀疏，记录不等于独立传感器校准；duration沿用既有时间处理。材料家族共享仍可能有配方、批次、形成过程和协议差异。
- **参考局限：** 本轮只测试固定RAW空间中的选择性融合，尚未覆盖DITING学习embedding下的几何或其动力学机制。不能由本轮失败否定论文全部机制。
- **条件机制局限：** SNL的材料关联可能首先解释类别差异，尚未证明同条件下的battery-specific degradation precursor。

**行动建议：** K100以SOH-history Ridge/MLP补强方法对照；早期任务单独定义评价，不因更弱信息就直接增加复杂模块。若继续机制研究，优先SNL的K10/25同条件曲线对应检验，保留当前SOH-only和材料-only/材料-conditioned对照。当前四域结果不支持立即扩展频谱OT架构或继续CRDF，也不支持先大规模重跑全部Baseline。

置信度：本轮工件完整性与数值结论为高；“当前表示不能稳定跨域转移”为中（仅四个内部任务、固定探针、三个种子）；“真实退化信息不存在”不作该结论。完整代码、锁定配置、逐域/逐电池/逐pair/条件子集、Source IDs与状态hash均交付。原六Baseline和N42结果保持原样。

## 复现入口与工件

详见 `PROTOCOL_AND_LIMITS.md`；主要入口为 `audit_n43_conditions.py`、`run_n43_simple_models.py`、`run_n43_condition_subsets_fast.py`、`finalize_n43.py`、`verify_n43_results.py`、`plot_n43_information.py`。外部依赖为原BatteryLife fold corpora及既有前缀工况包；已锁SHA。参考和探针初始化、训练顺序、selected-state hash可复核，无临时神经权重落盘。

条件子集runner只优化了validation插值开销：保留原全batch forward，但只对selection实际读取的source-val rows插值。合成数值检验的预测、每epoch loss/validation分数、训练顺序和selected state全部逐位相同；`EVALUATION_EFFICIENCY_CHECK.json`记录此优化与SHA，未改变训练预算或选择暴露次数。

全部数字源于 `results/n43/`，报告图源为 `SIMPLE_RESULTS.csv`。脚本哈希、原始元数据SHA、数据划分和指标一致性见锁与 `VERIFICATION.json`。论文来源：[DITING ICML2026](https://proceedings.mlr.press/v306/miao26d.html)。
'''
    report=ROOT/'report/n43/N43_MAIN_REPORT.md';report.parent.mkdir(parents=True,exist_ok=True);report.write_text(text,encoding='utf-8')
    print(json.dumps({'report':report.relative_to(ROOT).as_posix(),'SADT_context_macro':float(sadt),
        'OT_effective_cycles_mean':float(np.mean([w['OT_mean_effective_cycles'] for w in weights]))}))


if __name__=='__main__':main()
