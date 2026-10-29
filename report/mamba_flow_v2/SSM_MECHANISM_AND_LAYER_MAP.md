# 内部状态机制、可观测性与可替换层：本轮理论边界

本文件在新神经训练前写出，针对固定Mamba2代码作代数拆解，不把已知状态空间性质当作新理论。新实验只测试任务书指定的GRU-B与Carry/Bypass，不因此增加训练臂。

## 1. 三种“状态”必须分开

| 对象 | 实际张量 | 来源与功能 | 本轮可检验内容 |
| --- | --- | --- | --- |
| 观测token | `[B,100,64]` | RAW/SOH/mask经局部编码与两层history得到 | 与旧encoder逐token输出保持一致 |
| pooled表征 | `[B,64]` | 对有效history token池化 | 旧Flow从它构造另一套64维rate/drift，并未延续SSD缓存 |
| 最后history层的SSD状态 | `[B,8,16,16]` | 选择性递推累加实际观测的矩阵记忆 | Carry输入该真实终态，Bypass不输入；未来模块其余完全相同 |

`d_state=16`只是最后一个state轴，完整缓存有head与channel轴，共2048个数。它没有独立电化学诊断监督，不能命名为真实LLI/LAM或唯一退化状态。

## 2. 实际选择性记忆写入了什么

在单B/C group的当前实现中，令h为head，p为head feature，n为state feature：

`S_k[h,p,n] = exp(A_h*Delta_kh)*S_(k-1)[h,p,n] + Delta_kh*x_khp*B_kn`。

零初态时严格展开为：

`S_100,h = sum_k exp(A_h*sum_(j=k+1..100) Delta_jh)*Delta_kh*(x_kh outer B_k)`。

因此每个head存储一个由输入依赖Delta控制遗忘、由x与B写入的加权矩阵统计。C_k负责当前读出，D*x是旁路，z/RMSNorm再改变输出；“Mamba有效”不能自动归因于这段跨记录记忆。Delta/B/C从融合token得到，该token还含SOH、位置与缺失信息，它们不是纯电化学量。

新实现`StateExposingMamba2`复用实际同一次in_proj/causal conv/Delta/x/B/C，观测输出仍调用原dense SSD。终态公式、逐token读出、输入及参数梯度与串行参考作数值验证；不能换一个近似终态后仍声称读到了原缓存。

缺失处理保持原合同：输入数值先屏蔽，块输出和池化再按mask屏蔽；SSM内部并不跳过缺失槽。norm/bias/卷积可以使零槽产生状态更新。故本轮测试的是原支持语义下的真实缓存，不是“只在有效电信号出现时更新”的另一模型；另改mask更新必须另有独立对照，本轮禁止暗改。

## 3. 新未来算子及其精确可观测性

固定rank1；由pooled z生成低秩P、Sinf及8个正校准系数，新增driver19240参数。使用同一最后层A_log：

`Lambda_h = softplus(g_h(z))*exp(A_log,h) > 0`；

`S(t) = S_init + (1-exp(-Lambda*t))*(Sinf-S_init)`，`t=(query-100)/1000`。

Carry取`S_init=S100+P(z)`；Bypass取`S_init=P(z)`。两者注册参数、参数初值、前端、观测history、C100、输出投影、time features、readout与优化协议完全相同。实际前向和梯度路径必然不同；它是对“接入真实缓存”的匹配预测归因，不是生物或纯容量因果实验。

未来读出为`Delta_y_h(t)=(S_h(t)-S_init,h) C100`，再经共享的最后层out_proj投影到64维，加回z后用原anchor-subtraction头。未来没有真实x、z、B、C或Delta输入，因此不虚构D*x或未来z/RMSNorm；这不是完整官方Mamba future-token继续更新。

**代数结论A（精确压缩）：**固定head标量Lambda与C100时，

`Delta_y_h(t)=(1-exp(-Lambda_h*t))*[(Sinf,h-S_init,h) C100]`。

证明只需将与p/n无关的标量因子移出求和。故可先将2048维状态收缩为8×16=128个数，完全等价地产生全部query；实现采用该式以避免B×Q×2048中间量，并保留完整终态用于核验。FP64输出与梯度等价测试不是第三个训练模型。

当C100非零时，每head每p的n轴有15维零空间；共1920个方向在这个固定读出中不可见。未来状态驱动的时间基最多8个指数，非线性readout及显式time还可产生其他输出形状。不能将结果解释成“2048维内部记忆全部在未来起作用”。Carry优于Bypass至多先支持与C100相容的终态投影提供预测价值。

**代数结论B（谱耦合不等于谱识别）：**模型虽然把同一A_log代数接入未来Lambda，但自由正校准可补偿其尺度。单凭该乘积不能识别哪个因子代表真实退化速率，也不能声称函数类受到独立的物理同谱约束。不同状态坐标变换也可保留观测读出，隐状态通常不是唯一物理表示。

**代数结论C（边界保证有限）：**固定context的仿射S流有组合性质且t=0为S_init；最终预测单次加本电池anchor。但带显式time和非线性readout的SOH不自动单调、有界或有SOH半群。不同query共同坐标一致不代表不同节点间插值折线相同，更不能替代远期误差检验。

## 4. 哪些层可替换，进入条件是什么

| 位置 | 当前明确作用 | 本轮证据/控制 | 尚不能直接进行的理论升级 |
| --- | --- | --- | --- |
| in_proj的x/B/Delta | 输入依赖写入、遗忘和支持响应 | 不改；Carry/Bypass共享 | 老化特征调Delta已有PhyMamba近邻，不能换名重做 |
| causal conv、z、RMSNorm | 局部混合与非线性输出 | 不改；旧M1/M4/M5/M8负例保留为不同合同证据 | 本轮没有单独证明任何一个必要，不同时重构 |
| A_log与未来正scale | 观测谱参数与未来指数时间基关联 | 新模型显式连接；检查梯度/数值 | 参数关联不证明物理谱相同；自由scale的可补偿性需承认 |
| dense_ssd终态接口 | 真实S100矩阵统计 | 本轮唯一新增的观测state暴露 | 读取缓存并非原创；官方已有final-state/cache/step |
| 未来C100读出 | 只看128维投影，存在明确零空间 | 完整/收缩公式等价，不增加训练 | 若要query相关C或改变观测性，须先有当前限制对应的稳定误差证据，再立项；本轮不追加 |
| history pooling | 把100个token压为64维 | Bypass预测初态，Carry再加实际缓存 | 终态收益也可能是未池化读出/优化路径，不能称全部长程记忆独有效 |
| 显式time与anchor头 | 共同的函数预测接口和精确起点 | 保持相同；P0只作冻结敏感度 | 冻结干预的数值份额不是物理因果贡献，不能据此选新损失或路由 |

## 5. 研究判据与优劣

P1补齐已知协议B的GRU控制；P2先问Carry是否稳定超过同容量Bypass，再问是否超过旧pooled Flow及同预算Ridge等强参考。若只有前者成立，只能写内部终态投影存在有限预测效应，不能写新预测器已可用。MATR严格由源验证准入，原样保留72个零监督query及全部测试电池，不用测试结果救援。

优势：真实状态、可证明的压缩等价、共同初值与模块、明确可观测零空间，能把“接线成功”“缓存有增量”“可用强预测器”“算法原创”四层分开。风险：固定C/标量谱下表达受限、pooled条件/显式time仍可主导、联合训练与缺失模式解释未完全隔离、历史开发暴露及少样本。代数结论在所列假设下置信度高；预测价值待训练；物理识别、普遍适用性与原创性目前未建立。

原始方法来源：[Mamba2/SSD ICML2024](https://proceedings.mlr.press/v235/dao24a.html)、[官方Mamba2](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)、[PhyMamba作者预印本](https://arxiv.org/html/2608.27978v1)。固定版本与Mamba3/LatentODE/BatteryMFormer/Li2025差异见同目录METHOD_AND_PRIOR_ART.md及上一轮文献审查；不将数学重写称为新定理或新电池机制。
