"""Literature/gradient evidence reuse, with no new optimizer or forecasting architecture."""
import json
from collections import defaultdict
import n44b_common as c
from n44m_analysis import parameter_group

R=c.ROOT/'report/n45';O=c.ROOT/'results/n45'

def main():
    sources=json.loads((R/'PRIMARY_SOURCES.json').read_text());assert all(s['status']=='CAPTURED' for s in sources['sources'])
    receipts=[]
    for task in json.loads((c.ROOT/'configs/N45_RETRIEVAL_LOCK.json').read_text())['tasks']:
        for cell in ('M0','M4','M6','M7'):
            run=c.ROOT/'results/n44_mechanism'/cell/c.taskname(task);d=json.loads((run/'DONE.json').read_text())
            for name in ('GRADIENT_GROUPS.csv','GRADIENT_BATCHES.csv'):
                assert c.sha(run/name)==d['artifact_sha256'][name]
                receipts.append({'task':c.taskname(task),'cell':cell,'path':(run/name).relative_to(c.ROOT).as_posix(),'sha256':c.sha(run/name)})
    model,_=c.build('M0',2024,c.torch.device('cpu'))
    rows=[]
    # These are tensor graph reachability counts, not nonzero scalar-gradient counts.
    for name,p in model.named_parameters():
        first=name.removeprefix('native.').split('.')[0]
        pred=first not in ('trajectory_encoder','trajectory_decoder','life_predictor')
        rec=first in ('trajectory_encoder','trajectory_decoder')
        align=first not in ('trajectory_decoder','life_predictor','gating_network','output_projection','output_extrapolation')
        rows.append({'parameter':name,'group':parameter_group(name),'numel':p.numel(),
            'M0_prediction_graph':pred,'M0_recovery_graph':rec,'M0_alignment_graph':align,
            'M4_prediction_graph':pred and first not in ('M_val','query_generator','gating_network'),
            'M4_recovery_graph':rec,'M4_alignment_graph':False})
    c.cwrite(O/'PARAMETER_GRAPH_COUNTS.csv',rows)
    registered={name:p.numel() for name,p in model.named_parameters()};activity=[]
    for task in json.loads((c.ROOT/'configs/N45_RETRIEVAL_LOCK.json').read_text())['tasks']:
        for cell in ('M0','M4','M6','M7'):
            mp=c.OUT/'diagnostic'/cell/c.taskname(task)/'seed2024/manifest.json';m=json.loads(mp.read_text());summary=m['summary_row']
            active=sum(registered[n] for n in m['active_parameter_names']);nonzero=sum(registered[n] for n in m['nonzero_parameter_names'])
            assert active==summary['active_params'] and nonzero==summary['nonzero_params']
            activity.append({'task':c.taskname(task),'cell':cell,'registered_numel':summary['total_params'],
                'tensors_with_grad_numel':active,'tensors_ever_nonzero_grad_numel':nonzero,'source_manifest_sha256':c.sha(mp),
                'scope':'Original N44 training first 2 epochs union; tensor numel, not count of individual nonzero scalars.'})
    c.cwrite(O/'ORIGINAL_TRAINING_GRADIENT_ACTIVITY.csv',activity)
    sums={k:sum(r['numel'] for r in rows if r[k]) for k in rows[0] if k.endswith('_graph')}
    sums['registered_parameters']=sum(r['numel'] for r in rows)
    # Cross-check structural intersections against selected-state autograd receipts.
    import csv
    def read(p):
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    for task in json.loads((c.ROOT/'configs/N45_RETRIEVAL_LOCK.json').read_text())['tasks']:
        gg=read(c.ROOT/'results/n44_mechanism/M0'/c.taskname(task)/'GRADIENT_GROUPS.csv')
        for a,b,key in [('prediction','recovery','prediction_recovery'),('prediction','alignment','prediction_alignment'),('recovery','alignment','recovery_alignment')]:
            count=sum(r['numel'] for r in rows if r['M0_'+a+'_graph'] and r['M0_'+b+'_graph'])
            assert all(int(r[key+'_shared_parameter_numel'])==count for r in gg if r['group']=='ALL'),(key,count)
    c.jwrite(O/'GRADIENT_REUSE_RECEIPT.json',{'scope':'N44M four selected source-train FP32 batches, dropout off, no optimizer step',
        'no_PCGrad_CAGrad_RKD_VICReg_implemented':True,'source_receipts':receipts,'parameter_counts':sums,
        'count_semantics':'Registered tensor numel reachable by each loss, not all scalar gradients nonzero. Intersections match selected-state autograd.',
        'total_parameters_include_inactive_modules':True})
    graph='''flowchart LR
    X[Observed RAW and SOH prefix] --> E[SOC and Temporal encoders]
    E --> D[Complete ACDecoder]
    D --> P[Direct projection and forecast head]
    P --> LP[Prediction loss]
    D --> Q[Memory query]
    M[Learned memory slots] --> V[Top-2 retrieved vector]
    Q --> V
    V --> G[GatedFusion]
    G --> P
    V --> LA[Alignment loss]
    Y[Source-train future labels] --> T[TrajectoryEncoder teacher]
    T --> LA
    T --> R[TrajectoryDecoder]
    R --> LR[Recovery loss]
    Y --> LP
    Y --> LR
    LP -. gradients .-> C[One global clip across registered gradients]
    LA -. gradients .-> C
    LR -. gradients .-> C
'''
    (R/'GRADIENT_CONNECTIVITY.mmd').write_text(graph,encoding='utf-8')
    literature='''# N45 文献与梯度判定

## 原文及官方代码核对

原文和官方代码已实际读取，下载URL、版本/commit、SHA与PDF页数见PRIMARY_SOURCES.json。完整论文/第三方源码只作临时阅读，不纳入交付。OpenReview页面出现验证挑战，VICReg正文改从作者arXiv获取；不把抓取失败伪称阅读成功。

| 文献事实 | 原文/代码位置 | N45迁移差异与边界 |
|---|---|---|
| BatteryMFormer：学习槽Top-2余弦检索、未来轨迹Teacher及recovery/alignment、latent门控融合 | [论文§3.3–3.4，PDF第5页](https://arxiv.org/abs/2605.27044)；官方BatteryMFormer.py的trajectory_encoder、compute_sparse_attention、output_projection、gating_network | N45 Bank是逐源电池真实future residual，不是可学习latent槽；保留PCSA前缀/Anchor信息条件，不能冒充原论文完整真实工况/SOC输入。代码Direct projection与论文式28文字图示层数并非完全一致，沿用N44已核验代码。 |
| RAFT：从训练历史滑窗提取key及后续value，Pearson、Top-m、softmax，多周期线性变换后与输入预测融合 | [ICML2025论文§3、§5.1、附录C.1/C.2](https://proceedings.mlr.press/v267/han25d.html)；[固定官方源码](https://github.com/archon159/RAFT/tree/bfe2320f5d719d1e2a024330de3410b370bbb2a9)，Retrieval.py:37–78/102–144，models/RAFT.py:70–102 | 官方训练屏蔽重叠滑窗。N45改为跨电池group排除、Top5、变长mask、源SOH100残差、固定0.25输出混合；无官方完整多周期网络。官方decompose_mg分别对key及future value减各自末值，N45的value基准明确不同。不能把组合key称为RAFT原算法。 |
| RKD：距离/角度关系蒸馏，允许表示结构关系保持，而非逐样本向量完全相等 | [CVPR2019论文§3.2，第3–4页](https://arxiv.org/abs/1904.05068) | 是未来可能的对齐替代；没有证据表明其一定修复电池跨域检索，本轮不实现。 |
| VICReg：invariance、逐维方差下界和非对角协方差正则 | [ICLR2022原文§4](https://arxiv.org/abs/2105.04906) | 少数槽Top1集中不是全部embedding变常数的证明；使用熵、范数或CKA不等于已证明需要VICReg，本轮不实现。 |
| PCGrad：对冲突任务梯度作投影；原文明确冲突本身不足以证明有害 | [NeurIPS2020原文§2.2及算法1](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) | N44M的负余弦主要在teacher rec–align；预测encoder并非稳定冲突，不能对全部参数盲目投影。 |
| CAGrad：在平均梯度附近约束更新方向，优化最差局部任务改善 | [NeurIPS2021原文式3/§3](https://papers.nips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html) | 其理论条件和平均目标不能直接成为本任务跨域MAPE保证；本轮无梯度手术或冻结teacher训练。 |

## 实测依赖链与参数计数

GRADIENT_REUSE_RECEIPT.json引用原16个选中状态的梯度回执。PARAMETER_GRAPH_COUNTS.csv逐参数给出pred/rec/align连通性，其两两交集与原selected-state autograd实测共享计数逐任务核对。ORIGINAL_TRAINING_GRADIENT_ACTIVITY.csv另列原训练前2epochs的grad非None张量量与曾非零梯度张量量，和原manifest数值核对；它不是选中状态诊断，也不是逐标量非零计数。计数包括可达但当前输入下可能为零的标量，不将参数登记量等同实际全部非零更新。

```mermaid
'''+graph+'''```

箭头表示正向依赖；损失梯度沿相反方向传播。recovery不经过预测Encoder，prediction不经过Teacher；alignment连接二者。全局clip耦合所有已有梯度：即使Teacher与预测参数不共享，Teacher范数也可改变共同裁剪系数。这不等同AdamW实际步长，也不证明移除Teacher会提升。

本机未发现draw.io CLI，本图提供GitHub可渲染Mermaid及独立.mmd源码；未宣称完成draw.io原生导出。没有因图表工具缺失中断实验。

## 新颖性及可证伪主张

RAFT已提出真实future-value检索与预测融合，不能重新声称该思想原创。N45目前仅检验其跨电池、状态锚定、变长支持和严格未见域迁移；这些协议/任务适配尚不足以形成独立算法贡献。Gate A只检验固定检索信息与固定混合，不能代替可训练Adapter消融。Gate失败不能证明所有检索理论无效，也不自动开启另一蒸馏/优化架构。
'''
    (R/'LITERATURE_AND_GRADIENT_AUDIT.md').write_text(literature,encoding='utf-8')
    print(json.dumps(sums))

if __name__=='__main__':main()
