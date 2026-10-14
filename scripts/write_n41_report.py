"""Generate the N41 report from verified results; no forecast fitting/selection."""
import csv
import statistics as st
from n41_common import ROOT,OUT,LOCK,LABELS,json


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    lock=json.loads(LOCK.read_text())
    summaries={r['cell']:r for r in read(OUT/'CELL_SUMMARY.csv')}
    domains=read(OUT/'DOMAIN_SUMMARY.csv')
    pairs={r['control']:r for r in read(OUT/'PAIRED_COMPARISONS.csv')}
    gains=read(OUT/'PAIRED_DOMAIN_SEED_GAINS.csv')
    diagnostics=json.loads((OUT/'SELECTED_CHECKPOINT_MECHANISM_DIAGNOSTICS.json').read_text())
    gate=json.loads((OUT/'MECHANISM_GATE.json').read_text())
    verified=json.loads((OUT/'DELIVERY_VERIFICATION.json').read_text())
    failure=gate['status']!='PASS'
    lead=('**核心异质 Claim 证据不足，停止 E3 扩展。**' if failure else
          '**E3 通过预注册内部机制 gate，可以冻结进入外层验证；尚未证明外层泛化。**')
    result_rows=[]
    for cell,s in summaries.items():
        delta=float(summaries['A0']['mean_mape_percent'])-float(s['mean_mape_percent'])
        result_rows.append([cell,LABELS[cell],f"{float(s['mean_mape_percent']):.6f} ± {float(s['sd_across_three_seed_macros_pp']):.6f}",
                            f'{delta:+.6f}',s['total_params'],s['active_params'],f"{float(s['mean_fit_seconds']):.2f}"])
    all_domains=[]
    lookup={(r['task_index'],r['cell']):r for r in domains}
    for i,t in enumerate(lock['tasks']):
        values=[]
        for c in LABELS:
            r=lookup[(str(i),c)]
            values.append(f"{float(r['mean_mape_percent']):.4f}±{float(r['sd_across_seeds_pp']):.4f}")
        all_domains.append([t['inner_holdout'],lookup[(str(i),'A0')]['inner_battery_count']]+values)
    paired_rows=[]
    for c,p in pairs.items():
        paired_rows.append([c,f"{float(p['mean_gain_pp']):+.6f}",
                           f"[{float(p['ci95_low_pp']):+.6f}, {float(p['ci95_high_pp']):+.6f}]",
                           p['positive_domain_means']+'/6',p['positive_seed_macro_means']+'/3',
                           p['positive_task_seed_pairs']+'/18',
                           '通过' if p['gate_pass']=='True' else '未通过'])
    critical=[]
    for c in ['A6','A7','A8']:
        p=pairs[c]
        critical.append(f"- A1 对 {c}：平均收益 {float(p['mean_gain_pp']):+.6f} pp，"
                        f"域均值获胜 {p['positive_domain_means']}/6，种子宏均值获胜 {p['positive_seed_macro_means']}/3，"
                        f"区间 [{float(p['ci95_low_pp']):+.6f}, {float(p['ci95_high_pp']):+.6f}] pp。")
    def mechanism(c):
        p=pairs[c]
        if c=='A9' and p['gate_pass']=='True':
            return '学习静态权重及特征调制的组合通过本轮描述性判据；区间下界接近0，不能独立归因给融合权重'
        if p['gate_pass']=='True':return '本轮得到较稳定的正向支持（内部任务范围）'
        if float(p['mean_gain_pp'])>0:return '平均收益正向，但稳定性判据未满足'
        return '平均收益非正，本轮不支持其独立预测价值'
    diag_rows=[]
    for c in ['A1','A3','A4','A5','A6','A9']:
        v=[float(r['other_nodes_response_soh_pp']) for r in diagnostics if r['cell']==c and 'other_nodes_response_soh_pp' in r]
        diag_rows.append([c,len(v),f'{st.mean(v):.9g}' if v else 'NA',f'{min(v):.9g}' if v else 'NA',f'{max(v):.9g}' if v else 'NA'])
    weights=[r['static_weights'][0] for r in diagnostics if r['cell']=='A1']
    source_receipt=json.loads((ROOT/'report/n41/PRIMARY_SOURCES.json').read_text())
    sources=source_receipt['sources']
    source_table=table(['原始来源','类型','状态','SHA256'],[[s['name'],s['kind'],s['status'],s.get('sha256','NA')] for s in sources])
    decision=('本轮不开展外层 LODO 或六 Baseline 重新比较；这遵循预注册的停止规则。'
              if failure else '下一阶段使用冻结 E3 进行完整外层 LODO，沿用既有六 Baseline 与 BatteryMFormer 的统一协议。')
    innovation=('当前 E3 **不足以作为 CCF B/A 级算法创新的核心证据**。零初始化、Attention、MLP 与静态混合均属于已有技术，'
                '新颖性必须来自本任务中可证实的机制优势。本轮核心对照未稳定支持异质混合，不能用低于 SADT 的平均 MAPE 替代这一证据。'
                if failure else '当前 E3 获得内部任务的异质结构支持，但这仍不足以判定能支撑 CCF B/A 论文。'
                '需要冻结外层主表、强基线比较、创新边界及计算效率证据；不存在由内部 MAPE 或函数族包含关系推出录用的保证。')
    secondary=['Attention：A1 vs A4，'+mechanism('A4')+'。',
               'Joint Coarse Preview：A1 vs A5，'+mechanism('A5')+'。',
               '学习静态融合：A1 vs A9，'+mechanism('A9')+'。']
    txt=f'''# N41：E3 Heterogeneous Trajectory Refinement 机制验证报告

{lead}

本轮完成全部180个结果单元，其中104项新增训练、76项严格复用。所有结果来自同一六个 source-internal 任务及 seeds 42/2024/3407。outer-test assessments=0。保留 N40 及之前全部结果。

## 1. 文献问题与方法边界

原文、官方代码、具体位置以及 Literature Gap → Insight → Model Design → Theory → Ablation → Claim 的完整映射见 [理论与文献说明](THEORY_AND_LITERATURE.md)。本报告不把文献动机当成 E3 性能证明。

BatteryMFormer 的域间归纳偏置差异支持检验异质结构，Implicit Forecaster 支持检验解码阶段；FreDF 针对损失与相关标签 NLL 的差异。E3 保持 masked query MSE，故不声称解决 FreDF 的目标函数问题。原 Direct MLP 也有共享隐藏层与多输出耦合。

## 2. 固定协议与直接实现

- 输入、K=100、SOH100 Anchor、四层历史 Transformer、Direct 主头、128 query grid、masked MSE、real SOH 解码和完整未来 MAPE 均继承 N40。
- AdamW，LR=3e-4，weight decay=1e-4，batch32，最多40 epoch，patience10，gradient clip1，CUDA forward fp16 / loss fp32。
- 唯一模型选择依据：source-validation dataset-macro full-future MAPE。inner holdout 不用于选择 epoch、超参或子域。
- A0/A1/A2/A3 的六域三种子全部复用；A8 原四域 seed2024 复用，剩余14项补训；A4/A5/A6/A7/A9 各18项新增训练。
- A4 的 tokenwise QKV 替代 Attention 与原 Attention 参数量完全相同；A5 用同参数时间投影替代 Joint Coarse Preview。A6/A7 decoder 差±120参数（0.031%），A8 比 E3 多1141（0.296%），A9 移除680个固定权重下无效的参数。

## 3. 总体结果与成本

MAPE 为六任务等权、三个种子等权平均；±是三个种子各自六任务宏均值的样本标准差，不是18个独立样本的标准误。收益定义为 control−candidate，正数代表 candidate 更好。

{table(['Cell','结构','MAPE (%) ± seed SD','相对 SADT 收益(pp)','全部参数','有效参数','平均 fit 秒'],result_rows)}

fit 时间包含训练、验证、checkpoint I/O 和结果计算；复用历史 run 的时间直接来自原 manifest，属于实际执行成本，不能当作统一负载的纯 GPU 速度 benchmark。原模型保留的116868个未激活参数在所有 cell 中一致，容量比较同时列出有效参数。

## 4. 逐域结果（三种子均值±SD）

{table(['内部验证域','电池数']+list(LABELS),all_domains)}

CALCE仅5块电池，因此该域结果为低样本量描述。表中全部六域都保留，没有剔除负迁移域或按结果改变权重。原六 Baseline 的既有结果保持原协议，本轮六个内部任务的数字不能直接用于跨协议排名。

## 5. 配对收益与异质核心 gate

{table(['A1 对照','平均收益(pp)','双向配对95%区间(pp)','域均值获胜','seed宏均值获胜','task×seed获胜','稳定性判据'],paired_rows)}

核心比较（预注册为 A6/A7/A8）：

{chr(10).join(critical)}

预注册要求每项控制均满足正平均收益、≥4/6域获胜、≥2/3种子获胜、区间下界>0。区间按相同任务和种子索引配对重采样，20000次、seed41041；它是当前证据的重采样敏感性描述，不能把训练数据重叠的六任务理解成独立总体样本。次要消融未做多重比较校正，不据此宣称普适统计显著性。

**决策：{gate['status']}。** {decision}

完整配对收益、各次负迁移见 `results/n41/PAIRED_DOMAIN_SEED_GAINS.csv`；逐电池误差见 `BATTERY_RESULTS.csv`。

## 6. 模块独立贡献

{chr(10).join('- '+s for s in secondary)}

A2/A3 更少参数且剩余分支权重重归一为1：它们能检验单分支参照，不能单独排除容量或双分支调制的作用。A6/A7/A8 是对异质函数结构更直接的容量控制。

A4 用逐节点函数替代 cross-node attention，检验信息交互拓扑；它同时改变对应变换形式。A5 只删除 Joint 的预测预览，MLP 仍读取完整 coarse trajectory。A9 的门控调制恒为0，故 A1 vs A9 检验学习静态权重及其伴随特征调制这一组合，不能进一步分离两者。

## 7. 数学性质与 selected-checkpoint 行为

三种子所有模型在真实 source-train 输入上的 fp32 eval 初始预测误差均为0，编码器和主头初值哈希一致。零 readout 严格保留初始预测；它不保证学习路径、最终风险或 MAPE 不劣于 SADT。

固定半权重下的异质加性函数族包含相应单分支子族；此包含关系不证明函数族相互独立、互补或泛化优越。具体证明及平方风险改变量公式见理论文件。

训练后选择的 checkpoint，固定 pooled history/coarse prediction，在 Joint query64 加固定小扰动，测其他 query 的**未加融合权重的 Joint 输出**响应：

{table(['Cell','run数','平均响应(real SOH pp)','最小','最大'],diag_rows)}

该结果证明/排除对应计算拓扑中的跨节点响应，不能充当物理解释或模块预测价值证据。独立预测收益仍必须读第5、6节消融。

E3 的 selected-checkpoint 全局静态 Joint 权重：平均 {st.mean(weights):.6f}，范围 [{min(weights):.6f}, {max(weights):.6f}]。这些权重不随 battery 或 horizon 动态变化，因此不声称其学习了 horizon-adaptive 或 domain-aware routing。

## 8. 六个问题的明确回答

1. **顶会实际承认什么局限？** 文献分别关注域间结构偏好、解码阶段全局模式以及标签自相关学习目标；它们没有共同证明“异质双分支一定更好”。具体原文位置和官方实现对应见理论文件。
2. **E3 哪个模块针对这些局限？** Joint 的时间坐标/未来 Attention 针对显式 future-node interaction；全向量 MLP 提供另一种有限容量预测映射；两分支静态融合是本研究待验证的组合假设。
3. **数学依据 vs 假设？** 零初始化恒等式、限定函数族包含关系和节点计算依赖有明确依据。误差互补、未来形态更正确、域外泛化更好都必须靠实验，不能当作定理。
4. **哪项消融直接证明独立价值？** 主要读 A1 vs A6/A7/A8；Attention 和 Joint Preview 读 A1 vs A4/A5。它们的实际收益和稳定性已完整列出。
5. **哪些 Claim 成立/不成立？** 初始预测保持成立；Future Attention 具有跨节点计算依赖成立。核心异质预测 Claim 的判定为 **{gate['status']}**，模块收益逐项见第6节。没有电化学机制结论、无偏预测保证或外层主表胜出结论。
6. **是否足以支持 CCF B/A 算法创新？** {innovation}

## 9. 失败、复现与交付完整性

首个新增 A4 fit 的训练和 source-validation checkpoint 选择已完成，保存描述性诊断时因缺失导入而失败。保留初始协议锁和失败 manifest，在仅修复诊断导入后直接从相同选定 checkpoint 完成结果保存；没有重新训练或重新选择 checkpoint。该 run 的 inner metric 做了一次确定性重复计算，唯一评估 checkpoint 数仍为1。VRAM峰值无法从训练状态还原，保留缺失值，不伪造成本。修复链见 `DIAGNOSTIC_FAILURE_RECORD.json` 和协议锁中的 diagnostics-only amendment。

已核验 {verified['artifact_hashes_verified']} 个 artifact 哈希、180 个 selected checkpoint、{verified['shared_dataloader_order_checks']} 项 DataLoader 顺序、{verified['source_hashes_verified']} 个源代码哈希及5个 corpus 哈希。旧结果保持原哈希。

复现入口（仓库根目录）：

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' scripts/run_n41.py --preflight
& 'D:/Anaconda/envs/tslib/python.exe' scripts/run_n41.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/finalize_n41.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/inspect_n41_selected.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/write_n41_report.py
```

corpus 与选定模型权重继承本地缓存、均不推送；其 SHA 和加载路径保留在锁/manifest。run 会核验完整结果后复用，不自动重训。新环境需按父分支的数据构造入口生成相同 SHA 的五个 source-only corpus；本轮没有改变原处理或分割。

需要独立从头训练时使用 `scripts/reproduce_n41.py`，例如 `python scripts/reproduce_n41.py --cells A1 --task-indices 0 --seeds 2024`。该入口不复用已有权重，在独立 `results/n41_reproduction` 目录生成结果，不修改本轮证据。数据构造继承 `src.paper_bdtf.core.materialize_fold_corpus` 与 `scripts/n35_common.py:load_task`；必须先配置父项目的 BatteryLife 原始数据根目录并生成相同 corpus。数据文件内容、PyTorch/CUDA 版本和硬件会影响跨环境逐位复现，不能把缺少本地缓存误报为已复现实验。

## 10. 原始文献/代码来源

{source_table}

完整 URL 与获取回执见 [PRIMARY_SOURCES.json](PRIMARY_SOURCES.json)。PDF 和官方代码仅在本地研究缓存，不随代码分支重新分发。

## 11. 下一阶段建议

{decision} {innovation}

优势：可证伪的等容量对照、多个内部域和配对种子，避免把 SADT 之上的微小平均收益直接包装为机制。局限：内部域样本量不均、共享训练数据、只有三个种子，以及各控制虽很接近但并非全部逐参数精确相等。对本矩阵结果真实性的置信度高，对独立目标域泛化的置信度仍低。
'''
    path=ROOT/'report/n41/N41_MECHANISM_REPORT.md';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(txt,encoding='utf-8')
    print(json.dumps({'report':str(path),'gate':gate['status']}))


if __name__=='__main__':
    main()
