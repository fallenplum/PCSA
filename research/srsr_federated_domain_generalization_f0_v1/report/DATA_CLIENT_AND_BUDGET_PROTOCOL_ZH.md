# F0 数据、客户端与更新预算协议

## 本轮范围与证据身份

F0检验按数据来源构造客户端后，标准联邦优化是否能支持既有SR-111的未见来源预测。当前仅形成可行性协议与实现，实验结果须等待正式执行。ICA的720次真实解析拟合保持未启动，其实现和合成验收保留。

沿用576块电池、原前100条provided-record VIQ、point mask、自参考视图及合法标签支持。记录尚未认证为物理循环。来源名称只用于客户端身份、既有划分与结果分层，不输入网络。真实SOH100、未来寿命、未来有效长度、材料、温度与协议元数据继续排除在部署输入之外。

客户端计数由父任务从既有各role NPZ仅读`domains`核实。身份路径为`.cache/viq_only_10lodo_v1/data/folds/<fold>/<role>.npz`，相应只读计数与SHA保存为`READONLY_CLIENT_COUNTS.json`并纳入执行锁。本文件没有自行读取真实监督数组。

## 按规模预定三个outer

全队列十来源电池数按升序为2、5、30、32、44、48、69、101、103、142。UL_PUR是最小来源，RWTH是第六个来源即上中位，ISU_ILCC是最大来源。偶数样本的数值中位数为46，RWTH的48不能称为恰等于数值中位数。

固定outer为UL_PUR、RWTH、ISU_ILCC，种子2024。该选法依据已有队列规模，不参考模型误差。三个来源与种子均有历史研发曝光，F0属于有限探索性可行性检查。

| 来源 | 全队列 | 原train | 原val | UL_PUR outer | RWTH outer | ISU_ILCC outer |
| --- | ---: | ---: | ---: | --- | --- | --- |
| CALCE | 5 | 5 | 0 | client | client | client |
| HUST | 44 | 40 | 4 | client | client | client |
| ISU_ILCC | 142 | 128 | 14 | client | client | target |
| MATR | 103 | 93 | 10 | client | client | client |
| MICH | 30 | 27 | 3 | client | client | client |
| RWTH | 48 | 43 | 5 | client | target | client |
| SNL | 32 | 29 | 3 | client | client | client |
| Stanford_2 | 101 | 91 | 10 | client | client | client |
| Tongji | 69 | 62 | 7 | client | client | client |
| UL_PUR | 2 | 2 | 0 | target | client | client |
| 全队列合计 | 576 | 520 | 56 | — | — | — |

| outer | source客户端 | source train | source val | target电池 |
| --- | ---: | ---: | ---: | ---: |
| UL_PUR | 9 | 518 | 56 | 2 |
| RWTH | 9 | 477 | 51 | 48 |
| ISU_ILCC | 9 | 392 | 42 | 142 |

每折去掉其target来源后，其余九来源各自作为一个客户端。客户端数据仍按原train/val角色划分，不随机重抽，不把验证电池并入训练。CALCE与作为source的UL_PUR没有原val电池，不能擅自从其训练电池补建验证集。

表中的电池数不同于合法query或anchor监督数。执行前还需逐source client登记128-query loss支持、K100 anchor支持和K40/60/80 anchor支持。支持为零的项沿原零分母规则处理并记数，不伪造标签，不按支持或误差删除客户端。

## 五个比较与共同初始化

五臂为CENTRAL、LOCAL、FEDAVG、FEDPROX、SCAFFOLD。各折各臂从同一认证未训练SR-111初值开始。主比较使用本轮匹配的SGD中央模型，历史AdamW中央结果作为次级参考。

每轮全部九客户端参与，22轮，每客户端每轮20个local step。batch为32，microbatch为8，FP32。标准SGD不使用动量或自适应二阶状态。SCAFFOLD控制变量更新须与实际SGD步长、参数集合及聚合权重一致。不得将AdamW步长或裁剪后的位移直接套入普通SGD的Option II解释。

LOCAL保留九个独立模型，各自完成440步。部署输出预先固定为`p_i=n_i/N_train`加权的预测ensemble，并并列报告九个个体模型。九个模型在共同轮数上的ensemble source验证分数用于共同选checkpoint，不按target选expert，不对九个模型分别挑target最优轮次。

## batch采样、重复样本与监督分母

每个client每一步从其原train电池中均匀有放回抽32次。采样键固定包含fold、seed、client、round、local step。各策略采用相同采样键与辅助cutoff顺序，保持数据暴露可比。

UL_PUR作为source时只有两块训练电池。一个batch的32次抽样对应的独立电池最多为2。每块电池的期望出现次数为16，但重复电池不会增加独立寿命轨迹数量。单client正式440步共有14080次抽样，UL_PUR每块电池期望被呈现7040次，CALCE每块期望2816次。

重复抽样可以改变当前经验分布附近的随机梯度方差，模型dropout也会增加随机性。两块电池不能据此支持稳定估计总体电池分布的独立样本方差。若每条电池监督支持不同，loss中的随机分母还会使梯度方差区别于简单的32个同分布单样本梯度平均。

在关闭dropout且每块电池梯度可直接等权相加的理想情形，设两块电池梯度为`g_A,g_B`。32次独立有放回抽样的均值梯度满足

\[
\operatorname{Cov}(\bar g)=\frac1{128}(g_A-g_B)(g_A-g_B)^\top.
\]

这是给定两块电池后的抽样方差，不能估计未知电池总体的泛化方差。实际BOTH还包含支持不同的比值分母与dropout，因此应另行记录实际梯度或更新差异，不能将该理想公式直接当作本轮实测方差。

保留原BOTH四项监督。每个client batch的未来query分母是全部32次抽样中的合法query数，anchor分母是全部32次抽样中的合法anchor数。重复抽到的电池按抽样次数重复计数。microbatch8共享完整client batch的分母。不能将32次分子累加后除以去重后的两块电池数，也不能对四个microbatch分别独立平均。

需同时保存总抽样次数、每步不同电池数、逐电池重复次数、四项合法监督呈现数及零监督步数。这些计数承担不同含义。

## CENTRAL的匹配目标与既有目标差异

记`p_i=n_i/N_train`，每个client随机batch的原BOTH损失为`L_i(B_i;θ)`。本轮中央SGD每一步在同一θ上分别计算九个batch梯度，再作

\[
g(\theta)=\sum_{i=1}^{9}p_i\nabla L_i(B_i;\theta).
\]

随后只执行一次中央SGD更新。每个中央步计算九份client batch梯度。因此中央440个optimizer step与其他策略3960个local optimizer step具有相同的3960份client-batch梯度当量。

F0对应的随机目标为

\[
F_{F0}(\theta)=\sum_i p_i\,\mathbb E_{B_i}[L_i(B_i;\theta)].
\]

这一定义直接匹配当前client内随机分母损失。由于不同电池的合法query数不同，batch内分子除以随机支持数通常不是全client有限数据点均值的无偏估计。`n_i`加权的client平均也通常不等于跨client所有合法query一次池化后的点加权平均。

原AdamW中央训练采用混合来源batch32及该batch的统一监督分母。当前CENTRAL采用九client各32再按`n_i/N`组合梯度，优化器和随机目标都发生了登记变化。可将F0中的联邦策略与匹配SGD中央比较，不应把其与历史AdamW的差距全部归因于联邦训练。

FedProx局部增加相对本轮广播参数的二次近端项，该项不替代BOTH监督。SCAFFOLD采用相同`p_i`的全参与加权版本，服务器控制变量应始终等于加权client控制变量和。原论文明确允许加权推广，仍需验收本实现的权重、符号及Option II恒定步长关系。原始理论假设不会自动成为本电池网络的泛化或隐私保证。[FedProx原论文](http<PRIVATE_ABSOLUTE_PATH> [SCAFFOLD原论文](http<PRIVATE_ABSOLUTE_PATH>

## 仅聚合统计量的source验证

各source client仅在自己的原val电池上计算合法native pointwise绝对百分比误差和及对应合法点数。服务器接收这两个标量并计算

\[
\operatorname{MAPE}_{source}=100\frac{\sum_i\sum_{(b,q)\in\mathcal V_i}|\hat y-y|/|y|}{\sum_i|\mathcal V_i|}.
\]

这是原source native point-weighted MAPE。不能平均各client MAPE后再按训练电池数加权。无val的CALCE或UL_PUR发送零分子和零计数，仍保留其训练client与模型权重。source选择对这些零val来源没有直接验证覆盖，须在结果中披露。

LOCAL ensemble可将九份模型参数发送给验证client，在其本地组合预测后返回上述标量。ensemble先组合预测再求误差，不能平均九个expert的误差充当ensemble误差。

pilot超参数与正式checkpoint均仅使用当前折的source验证统计。所有15个正式source选模封存后，才统一评价三个target。不得合并三折pilot分数选择一个跨折共享超参数，因为一个折的target来源会作为另一个折的source参与训练或验证。

## Source-only全局R/N scaler

九个source train client提交原输入统计方法所需的`count/mean/M2/minimum/maximum`。服务器合并这些统计量并广播全局scaler。验证与target不参与scaler拟合。N仅使用reference有效的source train电池统计。每块电池的reference仍只依赖其前20条，V直接沿用R，fallback保持原规则。

原实现按原role训练电池顺序逐电池合并FP64 mean/M2。直接先压缩成九份client统计再合并，在浮点数下未必逐bit相同。严格复放可让client提交带原顺序标识的逐电池充分统计量，服务器按原训练role顺序调用同一合并函数，并核验scaler JSON SHA、R/N数组和fallback身份。不得从已经标准化的R反解近似物理曲线后声称得到原scaler的逐bit复现。

F0允许认证复用现有scaler，并单独提供统计量重放证据。若尚未完成统计量重放，应如实写为复用历史source-only预处理，不能宣称已经实现完全分布式的预处理管道。传输统计量、控制变量或模型参数仍可能泄漏分布信息，尤其小client。当前属于联邦优化模拟，没有差分隐私或安全聚合保证。

## 正式与pilot成本

一份梯度当量定义为一个client batch32的完整BOTH梯度计算。它与一次`optimizer.step`、一个microbatch或一次独立电池观测不同。

| 每折正式策略 | 梯度当量 | 实际optimizer更新 | 最终部署网络份数 |
| --- | ---: | ---: | ---: |
| CENTRAL | 3960 | 440 | 1 |
| LOCAL | 3960 | 3960 | 9 |
| FEDAVG | 3960 | 3960 | 1 |
| FEDPROX | 3960 | 3960 | 1 |
| SCAFFOLD | 3960 | 3960 | 1 |
| 每折合计 | 19800 | 16280 | 13 |
| 三折合计 | 59400 | 48840 | 39 |

每折η固定三个候选，CENTRAL和FEDAVG各跑两轮pilot。每个pilot为360份梯度当量，中央40次optimizer更新，FedAvg360次。随后μ固定三个候选，各跑FedProx两轮pilot。μ阶段共1080份梯度当量和1080次optimizer更新。

| 阶段 | 三折梯度当量 | 三折实际optimizer更新 |
| --- | ---: | ---: |
| η pilot | 6480 | 3600 |
| μ pilot | 3240 | 3240 |
| 全部pilot | 9720 | 6840 |
| 正式 | 59400 | 48840 |
| 总计 | 69120 | 55680 |

正式含15个policy-fold运行，pilot含27个policy-fold候选运行。每折每个正式策略的抽样呈现数为126720。三折正式共1900800次，pilot共311040次，总2211840次。每次含K100主路径与一个辅助prefix前向，两种输入呈现需分别登记。它们不等于独立电池数量。

η与μ的具体候选值、源内选择函数、并列容差和重启规则须在首个pilot前写入固定SPEC。共同η建议按CENTRAL与FEDAVG的预定source验证评分组合选择，避免仅对一个策略调参。不得在查看target后更换组合规则。正式全部从共同未训练初值重启，不继承某个获胜pilot的训练权重。pilot与正式成本分别保留。

控制变量更新、模型聚合、scaler统计、验证前向、LOCAL九模型推理、checkpoint I/O都需要独立计时。相同梯度当量不意味着相同运行时间、显存、通信成本或推理成本。

## 设计优势、局限与进入条件

优势是保持真实来源分组和原划分，以匹配SGD中央控制隔离本地更新及聚合策略，固定预算，并保留小客户端的真实困难。

风险包括client大小差异、两个来源零val、client内重复抽样与随机监督分母、单种子、三折历史曝光，以及UL_PUR target仅两块电池。F0可以发现数值故障、优化崩溃或明显负迁移，无法据此确立稳定的联邦域泛化结论。

进入正式执行前应完成九client身份、全部源监督支持、共同初始化、有效batch分母、CENTRAL的一步加权梯度等价性、SCAFFOLD控制变量恒等式与μ为零的FedProx/FedAvg一致性验收。协议层面已核算预算，以上验收尚需真实执行证据。当前不增加其他客户端划分、优化器或神经模块。
