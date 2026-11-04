# PCSA：多前缀起点—变化坐标对照 V1

日期：2026-11-04  
状态：**待执行方案；这里没有运行新模型或私有数据。**  
仓库：`fallenplum/PCSA`  
基点：`2c04247db309dbdf5492b93a47fae98d8fdf2b69`  
建议分支：`codex/anchor-change-coordinates-v1`

## 0. 研究决定

最新损失归因已完成24次训练、16次复用，共40个评价单元。3407/2024的目标四域MAPE为：NONE10.015087%、FUTURE10.031502%、ANCHOR10.492423%、BOTH9.467861%、REPEAT1009.796404%。完整双目标相对两个单项有正条件增量；相对REPEAT的收益存在种子、来源和时距反例。source的损失因子交互是-0.012567个百分点，target是+1.040978个百分点，不能说联合效应在source同样稳定。

保留O-BOTH/O-MULTI及P-MULTI的已有效结果。不要因组件单独失败就删除有效双目标，也不要把这些结果说成电池专属Mamba或物理机制已经成立。

本轮**不是新增骨干，也不是再搜索辅助权重**。只检验一个固定输出坐标下的假设：现有辅助未来损失把起点误差和变化误差相加后评分；在相同标签、相同模型及近似相同监督曲率下，分别约束两者，是否减少误差补偿并改善预测？该假设有明确代数形式，但尚未被数据证明。

所有16条新训练在验收后连续完成，不因第一个种子不利而取消其它种子。复用16条已有完整多前缀结果，得到32个核心单元。不得扩展到r64、fixedgain、共享生成器、EPO、Carry、QSR、PCGrad或新的域权重。

## 1. 为什么是这个对照，而不是直接设计高级网络

当前输出确实具有：`prediction_K(n)=anchor_K+change_K(n)`。已有实验分离了“有无两项辅助标签”，没有分离“未来绝对水平误差中的起点—变化交叉项”。本轮借鉴分解损失的已有研究原则，使用当前可解释的训练坐标进行最小测试。

DBLoss（NeurIPS2025）已经通过趋势/季节分量损失分析混合误差；PS Loss（ICML2025）已经分别约束局部均值、相关性和分散程度；PCGrad（NeurIPS2020）已经讨论参数梯度干扰。**本轮的基本代数不是原创理论，也不是这些论文的完整复现；它是同一电池任务下的机制对照。**

重要限制：预测误差出现正统计交互不等于梯度相容；输出坐标交叉项为零不等于网络参数梯度正交；局部输出Hessian不等于整体训练Hessian；可观测任务有收益不等于潜在物理状态可识别。

## 2. 必读与复用

读取最新 `report/multiprefix_loss_attribution_v1/{FINAL_RESEARCH_ANSWER,FINAL_EVIDENCE_REVIEW}.md`、对应PRIMARY_RESULTS及逐域表、`scripts/multiprefix_loss_attribution/{train,losses}.py`、上一轮 `scripts/multiprefix_signal_confirmation/model.py`、原 `scripts/state_dynamics_shared_flow/model.py`。

O-BOTH复用当前归因实验中认证的O-MULTI selected；P-BOTH复用 `773fed26fe08a7319b9d33636c7124a481d49753` 中P-MULTI。都只使用seeds3407、2024的原四折。仅核对输入、scaler、合法支持、模型初始化、selected身份、运行环境和损失版本；不重审全库数据、旧全部训练或元数据。

若旧checkpoint不可用但同合同评分归档可认证，复用评分归档，缺失的诊断标为NA。不要自动重训16个旧控制。若缺少公平配对风险，明确该对比受限，不能凭名称填入旧数字或擅自增加预算。

## 3. 固定问题、数据与输入

- 输入仅前100条provided records的标准化VIQ `[B,100,2,150,3]` 和point_mask `[B,100,2,150]`。
- 不读实测SOH、SOH100、温度、材料、协议、数据来源ID或未来长度作为网络输入。
- source训练可使用本来已授权的合法SOH标签，包括辅助y40/y60/y80；它们只进入损失，不进入forward。
- HUST/RWTH/ISU_ILCC/MATR原四个LODO；每折其余九来源作为source池；名单不变。
- 原128个query `round(linspace(101,5000,128))`、query插值主评分、V1.1、原容量合法支持与原train-only scaler不变。
- 网络输出encoded；native=0.8+0.2*encoded只在原评分处转换。
- 保留上游静态容量阈值影响mask的限制，不能宣称整个加工链无元数据。
- 四域target有研发曝光；新种子不是新电池；source191次出现只有56个不同提供ID。

## 4. 精确数学定义

对一块电池与某辅助K∈{40,60,80}，定义：

`a_hat = output['anchor']`

`d_hat_q = output['queries'][:,q] - a_hat`

`a_true = source_y_K`

`d_true_q = source_y_nq - source_y_K`

`e_a = a_hat - a_true`

`e_dq = d_hat_q - d_true_q`

在合法起点和未来共同支持上，`e_future_q = e_a + e_dq`。

原辅助目标：

`L_old = mean_q(e_future_q^2) + e_a^2`

在一块电池全支持的说明情形中：

`L_old = 2 e_a^2 + 2 e_a mean_q(e_dq) + mean_q(e_dq^2)`。

候选目标：

`L_coord = 2 e_a^2 + mean_q(e_dq^2)`。

因此：

`L_old - L_coord = 2 e_a mean_q(e_dq)`。

这是**去除该误差坐标的交叉项**，不是简单删除未来监督或删除起点监督；不能将它称为新的物理损失。保留两份e_a^2是为了不把测试混同于单纯降低起点方向的二阶权重。

在单future点、独立(a,d)预测坐标下：

`H_old=[[4,2],[2,2]]; H_coord=[[4,0],[0,2]]`。

两个对角元素相同。只对这组输出坐标作陈述；在(p=a+d,a)坐标下原损失本来就是分开的，而网络共享参数经过Jacobian后仍会产生耦合。不要将坐标依赖的Hessian观察当成神经网络全局收敛证明。

原两项平方损失已能在自由输出空间唯一确定正确起点和未来变化，不是严格不可辨识；不能声称本候选修复了原本必然存在的精确神经网络对称性。候选改变的是有限训练下的误差惩罚几何，可能改善，也可能破坏原来对总预测有益的补偿。

### 4.1 真实mask与分母：不得把缺少合法起点的电池删掉

对有效batch，令M_iq为原未来loss_mask，A_i为合法辅助起点标记，P_iq=M_iq A_i，U_iq=M_iq(1-A_i)。

`Nq=sum_iq M_iq`；`Na=sum_i A_i`，沿用原完整batch分母。

候选辅助损失精确定义为：

`L_coord = [sum_P(e_d^2 + e_a^2) + sum_U(e_future^2)]/max(Nq,1) + sum_A(e_a^2)/max(Na,1)`。

原损失与新损失的差为：

`L_old - L_coord = 2*sum_P(e_a*e_d)/max(Nq,1)`。

- 有合法起点：使用残差和点权重起点项。
- 没有合法起点但未来合法：继续使用原未来绝对误差，不删样本、不填造yK。
- 合法起点但没有未来：只用原anchor项。
- 不把Nq改成paired点数；不将不同支持的微批loss均值再平均。
- NaN在减法、平方之前屏蔽。原输出及目标在合法支持上非有限时应报错。
- `d_hat=queries-anchor`不能detach anchor；否则改变为另一种梯度路由方案。label均不需要梯度。

### 4.2 仅替换辅助项

主K100目标保持原 `F100+A100`。

`L_total = F100 + A100 + 0.25*L_coord(K)`。

K继续按成功更新前索引 `[40,60,80][update % 3]`轮换。第二次前向、原dropout、有效batch分母、clip和AdamW顺序与旧MULTI一致。不得同时修改K100主目标、辅助权重或选模准则。

## 5. 注册矩阵与预算

|架构|旧完整双目标|新坐标目标|
|---|---|---|
|非共享r16观测器|O-BOTH，复用8单元|O-COORD，新增8单元|
|原pooled Mamba+Flow|P-MULTI，复用8单元|P-COORD，新增8单元|

seeds3407/2024 × 原4折。新增16个，总核心32个。

新臂不得进入构建seed：O-COORD直接使用`build('O-MULTI',seed)`，P-COORD使用`build('P-MULTI',seed)`。同架构相同seed的初始化、parameter keys、参数数量与对应旧原初始化一致；不从selected微调。

FP32、AdamW lr3e-4、wd0.01、有效batch32、clip1，原microbatch不变。最多4000成功updates，每100更新完整source验证，1500处重置patience，之后10次无改善停，保留update100以来最优权重。主选模仍K100 source全程点加权native MAPE。

新增成功update硬上限64000。沿用已授权资源，不购买、不扩并发授权。不因为某域或某seed结果不好新增超参。16条都执行到正式完成；工程故障保存可恢复状态，真实报告缺失，不把失败删除后生成较好均值。

## 6. 随训练一起完成的有限机制分析，不单独停止在审计阶段

先从已有O/P完整双目标checkpoint在source-validation做K40/60/80/100前向，计算e_a²、e_d²、交叉项和未来MSE，并验证上述逐batch恒等式。只需要已有支持字段，不重新构造曲线。

按原query目标分母与逐电池宏两种层级分别报告，不混称；不能用宏平均RMSE平方倒推MSE。负交叉项表示当前误差抵消，不等同模型故意作弊或证明跨域原因。

可选的有限梯度测量：每fold/seed/架构取按固定ID排序的一个至多16电池source-train微批，记录原F/A与新坐标目标对前端、历史生成器、未来生成器、anchor头的梯度范数和余弦。只读反传、0次optimizer step；零范数余弦记NA。不得据这些统计选择辅助权重或改变16臂清单，也不能把selected处梯度当整个训练史。

训练完成后在同一source诊断队列复算对应量。target的误差分解只在所有source选择封存后统一执行。没有source支持的理论解释应如实写“未获支持”，不能用target重写动机。

## 7. 有限合成验收

必须验证：

1. 新旧forward与初始state_dict完全相同，新增参数0。
2. K后raw/mask改变不能影响K前缀预测。
3. 原损失减候选等于注册交叉项；FP64说明例Hessian对角相同、混合项为零。
4. 微批与完整batch的loss、梯度可加性，分母保持整个有效batch。
5. 缺失辅助起点时按原future回退；全无支持是有限、可微零。
6. 屏蔽区NaN不能污染loss与梯度，合法非有限值应报错。
7. 预测残差相减没有detach，测试直接anchor分支在配对残差项中的显式导数抵消；共享前端仍可有梯度。
8. native/encoded只执行一次原转换；没有输出clipping、目标offset或目标域路由。

附录参考函数已在此处用CPU合成张量测试以上损失代数中的主要部分；没有运行私有模型和优化更新。Codex仍需针对实际模型接口完成验收，不能将参考函数测试冒充全训练验证。

## 8. 评价、解释与结果出口

主要对比：O-BOTH−O-COORD与P-MULTI−P-COORD。正值表示候选风险更低。两项主MAPE区间各97.5%域内配对电池bootstrap、10000次，种子风险先平均。native MAE与结构交互为探索性95%。区间条件于当前域/队列，不覆盖未知域或全部训练随机性。保留每seed方向。

分别报告：source与target；四域等权与电池等权；全部逐域；同电池近101–200/远501–1000支持；逐域窗口相对恶化超过5%的警示及绝对变化；全部删一域敏感性。不能因主均值有利隐去某域近/远端反例，不能因某一门槛失败抹去所有正结果。

继续投入的资源标准预登记为：相对MAPE改善≥2%、native MAE改善≥0.0005、两seed宏方向一致、至少3/4域有利；所有逐域同电池近/远端>5%恶化都构成稳健性主张限制。它们不是录用标准或理论常数。未检出差异不等价。

- source和target均有稳定改善且减少相应误差补偿：支持进一步研究该训练坐标，仍不能直接宣布新电池Mamba理论。
- 只pooled改善：保留通用训练优化，不能强称观测器必要。
- 两者都改善且相近：收益可能是模型无关的监督方式，不称Mamba专属协同。
- 只有target均值改善、source反向或个别域远端受损：保留范围，不能将候选晋级成普适方法。
- 候选未获益：保留已有效的原BOTH，不追加权重搜索，不扩大r，不恢复旧失败机制。

这是一次新的预登记验证，不能根据target反推哪一项loss应该删掉。本文不承诺新方法一定更好。

## 9. 文献与新颖性边界

- DBLoss, NeurIPS2025：`https://arxiv.org/html/2510.23672`。已核对3.2/3.3与附录C的分量及交叉梯度分析。其EMA趋势/季节分解不同于这里的受监督前缀起点，但“分量监督减少混合误差”已有先例。
- Patch-wise Structural Loss, ICML2025：`https://proceedings.mlr.press/v267/kudrat25a.html`，全文`https://arxiv.org/html/2503.00877`。已核对3.3–3.5；局部均值、相关性和波动单独建模已有先例。
- Gradient Surgery, NeurIPS2020：`https://arxiv.org/html/2001.06782`，2.2–2.4。参数梯度干扰需实际测量，不能从两loss目标交互自动推出；本轮不引入PCGrad。

论文中的结论也要限定假设：例如一项非零分量误差并不总意味着耦合梯度非零（可能抵消），不能复述为不加条件的数学必然。

优势：不新增网络或标签；只改变辅助监督坐标；可以精确验证交叉项与对角曲率；包含普通pooled同训练对照。风险：真实起点标签噪声会进入每个未来残差；去掉有益的误差抵消可能使最终绝对轨迹更差；共享网络参数仍耦合；理论性质不能保证跨域有效；该思想与已有分解损失很近，目前不构成独立原创性声明。

## 10. 交付和执行指令

建议新增 `scripts/anchor_change_coordinates/`、`report/anchor_change_coordinates_v1/`、`results/anchor_change_coordinates_v1/`。

交付冻结配置、16新训练/16复用清单、初始化对齐、source选择封存、主表/逐域/逐seed、两个主对比及探索性交互、逐域时距风险、source误差坐标诊断、成本和最终结论。保留selected/resume、optimizer/RNG、数据身份和评分档案。仅发布代码、配置、聚合及必要哈希；不公开逐电池标签/预测、权重、原始数据、访问令牌和私人路径。

原始错误与修复保留，不生成大量重复审计脚本代替研究。保存可恢复训练状态，不按每次诊断重新初始化。16次完成后到报告为止，不自动扩大seed、结构或损失网格。

可直接交给Codex：从2c04247db309dbdf5492b93a47fae98d8fdf2b69新开分支，复用已认证VIQ四域工件。保持原O/P网络与双目标信息，只在K40/60/80辅助目标上使用本文精确坐标损失；两架构×四折×seeds3407/2024=16新训练，复用16个原BOTH控制。连续完成有限source机制分析、训练、统一评分和报告，不停在准备阶段；不改K100主目标、标签支持、超参、未来网格，不从selected微调。

## 附录：可直接适配的训练期辅助损失参考

以下返回值不含0.25权重。调用者按原顺序计算main、extra后，将0.25乘返回值；标签不会进入model.forward。

```python
"""Training-only auxiliary objective; never supplies labels to the predictor."""
from __future__ import annotations
import operator
import torch
from torch import Tensor


def anchor_change_auxiliary(
    queries: Tensor, anchor: Tensor, target_queries: Tensor, target_anchor: Tensor,
    query_mask: Tensor, anchor_mask: Tensor,
    query_denominator: int, anchor_denominator: int,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return the unweighted auxiliary objective (caller multiplies by 0.25).

    All values are encoded SOH. Denominators belong to the whole effective
    batch, not a microbatch. Main K100 objective remains unchanged. The loss
    uses the same query/anchor labels as the old BOTH auxiliary objective.
    Prediction and anchor must not be detached when forming the residual.
    """
    if queries.ndim != 2 or queries.shape != target_queries.shape or query_mask.shape != queries.shape:
        raise ValueError('Matching [B,Q] query tensors are required.')
    if anchor.shape != queries.shape[:1] or anchor.shape != target_anchor.shape or anchor_mask.shape != anchor.shape:
        raise ValueError('Matching [B] anchor tensors are required.')
    if query_mask.dtype != torch.bool or anchor_mask.dtype != torch.bool:
        raise TypeError('Support masks must be boolean.')
    if isinstance(query_denominator, bool) or isinstance(anchor_denominator, bool):
        raise TypeError('Denominators must be nonnegative integers.')
    nq, na = operator.index(query_denominator), operator.index(anchor_denominator)
    if nq < int(query_mask.sum()) or na < int(anchor_mask.sum()):
        raise ValueError('Effective-batch denominators cannot be below microbatch support.')
    dtype = torch.float64 if queries.dtype == torch.float64 else torch.float32
    p, a = queries.to(dtype), anchor.to(dtype)
    y, ak = target_queries.to(dtype), target_anchor.to(dtype)
    for value, mask in ((p, query_mask), (y, query_mask), (a, anchor_mask), (ak, anchor_mask)):
        if not bool(torch.isfinite(value[mask]).all()):
            raise ValueError('Nonfinite value on legal support.')
    pair = query_mask & anchor_mask[:, None]
    unknown_anchor = query_mask & ~anchor_mask[:, None]
    # Mask before subtraction and squaring; invalid NaNs never enter arithmetic.
    p_pair = torch.where(pair, p, 0.)
    y_pair = torch.where(pair, y, 0.)
    a_pair = torch.where(pair, a[:, None], 0.)
    ak_pair = torch.where(pair, ak[:, None], 0.)
    e_delta = (p_pair - a_pair) - (y_pair - ak_pair)
    e_anchor_pair = a_pair - ak_pair
    e_fallback = torch.where(unknown_anchor, p, 0.) - torch.where(unknown_anchor, y, 0.)
    e_anchor = torch.where(anchor_mask, a, 0.) - torch.where(anchor_mask, ak, 0.)
    residual = e_delta.square().sum() / max(nq, 1)
    point_anchor = e_anchor_pair.square().sum() / max(nq, 1)
    fallback = e_fallback.square().sum() / max(nq, 1)
    original_anchor = e_anchor.square().sum() / max(na, 1)
    loss = residual + point_anchor + fallback + original_anchor
    return loss, dict(residual=residual, point_anchor=point_anchor,
                     fallback=fallback, original_anchor=original_anchor)
```
