# RLinear 运算分解设计

## 已核验的实际实现

本文件是实验D的设计审查，未新增神经训练，未读取电池数组或本轮target结果。上一轮真实适配代码为 `scripts/viq10lodo_srsr_head_anchor_v1/rlinear_model.py`，SHA256为 `203ce949827f8aea7d7a9db205c06fee4661f995a9b2f9c942e076a44b0be4b3`。

原模型固定作者提交 `0fec00104f754f4fbf795b9b4da5fa2459b32e76`。原共享时间Linear为100→129，输入每记录900个VIQ值与300个point mask，共1200通道。相同1200→1 SOH读出用于129个输出槽，第0槽监督anchor，其余槽对应原128个固定query。部署前向不接收真实SOH。[作者模型](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/models/RLinear.py)

RevIN按每实例每通道在100个存储槽上计算均值与总体方差，包含清理后的padding与cutoff后零值，统计量detach。正向先中心化与除标准差，再用可学习channel affine。逆过程先撤销可学习affine，然后乘该实例标准差并加均值。原epsilon为1e-5，撤销affine的分母为gamma+epsilon平方。输入mask也属于这些1200个通道。[作者RevIN实现](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/layers/Invertible.py)

原共享时间映射13,029参数，channel affine2,400参数，SOH读出1,201参数，合计16,630。上一轮30个原RLinear单元只有在数据、初始化、训练与选模身份均一致时复用。

## 核心设计约束

归一化与逆变换构成一对依赖操作。关闭归一化后仍直接乘该电池sigma并加mu，会额外改变输入尺度，无法解释为普通无归一化对照。

本设计采用三种合法坐标路径。三条路径保留同一组可学习channel affine及其撤销操作，便于隔离实例统计作用。RAW控制应明确称为含共同affine包裹的原尺度读出，它与作者直接设置rev=False后的参数化存在差异。

SOH读出始终在最后将1200维中间特征映射至同一encoded SOH。NORM路径省略的是中间特征的实例统计恢复，最终监督单位与评分转换保持原协议。

## 精确定义

令X属于B×100×1200，是原 `prefix_features` 产生的安全输入。mu与sigma仅来自该电池当前cutoff允许的前缀及原零槽规则。

\[
\mu_c=\frac1{100}\sum_tX_{tc},\quad
\sigma_c=\sqrt{\frac1{100}\sum_t(X_{tc}-\mu_c)^2+10^{-5}}.
\]

令gamma、beta为共同的1200维可学习affine，初值1与0。定义

\[
A(Z)=\gamma\odot Z+\beta,\qquad
A^{-1}_{\varepsilon}(Y)=\frac{Y-\beta}{\gamma+10^{-10}}.
\]

共同保留原dropout0.1，时间函数记作T，SOH读出记作q。

| 路径 | 输入坐标 | 时间映射后的坐标 | 最终预测 |
| --- | --- | --- | --- |
| RAW | X | U=A逆(T(dropout(A(X)))) | q(U) |
| NORM | (X−mu)/sigma | U=A逆(T(dropout(A((X−mu)/sigma)))) | q(U) |
| FULL | (X−mu)/sigma | U=A逆(T(dropout(A((X−mu)/sigma)))) | q(sigma×U+mu) |

RAW路径不使用该实例mu、sigma改变前向。NORM与FULL使用完全相同的统计规则与affine。FULL加原Linear时，应逐位恢复上一轮RLinear的实际算子与初始化。

所有组均从认证未训练初始化端到端训练。不能用原selected的RevIN或时间Linear继续微调。保留原BOTH、辅助前缀、合法支持及source native point-weighted MAPE选模。

## 最小嵌套矩阵

建议在本轮采用以下四格，新增90次训练。

| 配置 | 坐标路径 | 时间函数 | 参数 | 新训练 |
| --- | --- | --- | --- | --- |
| RL-FULL-LINEAR | FULL | 原100→129 affine | 16,630 | 0，认证复用30 |
| RL-RAW-LINEAR | RAW | 原100→129 affine | 16,630 | 30 |
| RL-NORM-LINEAR | NORM | 原100→129 affine | 16,630 | 30 |
| RL-FULL-MLP | FULL | 100→56→129，GELU | 16,610 | 30 |

前三组采用完全相同的初始W、时间bias、gamma、beta及SOH读出。MLP的共同affine与SOH读出仍采用相同初值，两个时间投影采用独立登记键构建。MLP不加额外dropout。

时间MLP的参数为100×56+56+56×129+129=13,009，比原时间Linear少20。全部16,610参数应有实际梯度路径。20个参数的差异如实保留，避免通过闲置参数补齐。该比较同时改变两层因子化、隐藏瓶颈和非线性，结果适用于两个完整时间函数类。

| 登记比较 | 正向效应定义 | 允许解释 |
| --- | --- | --- |
| 归一化作用 | R(RAW-LINEAR)−R(NORM-LINEAR) | 在共同affine与无统计恢复条件下，实例中心化／缩放的增量 |
| 统计恢复作用 | R(NORM-LINEAR)−R(FULL-LINEAR) | 给定归一化与原时间Linear，中间特征恢复mu／sigma的增量 |
| 时间函数比较 | R(FULL-MLP)−R(FULL-LINEAR) | 给定完整RevIN，原共享时间affine相对近等参MLP的效果 |

三项为嵌套条件比较，不能解释为三个彼此独立的全局主效应。也没有检验坐标路径与时间函数的全部交互。若需要该交互，应在看target前另固定RAW-MLP、NORM-MLP两个配置，使其成为3×2六格。六格需新增150次训练，本文件优先保留四格的有限范围。

每个新单元最多4000次成功更新，90次对应360,000更新上限。采用原10LODO、31415／2024／1234、batch32／micro8、AdamW3e-4／wd0.01／FP32／clip1、原1500步重置后10次无改善及最早2500步规则。update0排除。全部新source选模封存后统一target评分。

## 可先完成的零训练代数核验

在eval时dropout关闭，原RLinear的最终输出可以精确展开。令W为129×100时间权重，d为129维时间bias，v与b为SOH读出权重及bias。令

\[
r_h=\sum_tW_{ht},\quad \delta_c=\gamma_c+10^{-10},\quad\alpha_c=\gamma_c/\delta_c.
\]

则

\[
\hat y_h=\sum_tW_{ht}\sum_cv_c\alpha_cX_{tc}
+\sum_cv_c\mu_c-r_h\sum_cv_c\alpha_c\mu_c
+(r_h-1)\sum_cv_c\sigma_c\beta_c/\delta_c
+d_h\sum_cv_c\sigma_c/\delta_c+b.
\]

该式为现有算子的代数展开，保留原affine撤销的epsilon分母。它揭示eval预测包含共享时间线性作用与依赖前缀统计的修正项。sigma由输入计算，因此整体函数包含非线性。

当gamma=1、beta=0且忽略仅数值量级的epsilon平方时，有

\[
\hat Y=WX+(1-W\mathbf1)\mu+d\sigma.
\]

原逆变换已将标准化内容恢复到原尺度。仅凭FULL优于NORM，无法断言全部收益来自移除幅值，或归一化本身提取了物理健康状态。建议先在合成数组和固定source上核验展开式，并记录mu项、sigma项及其与h的函数基。该诊断不增加训练，也不以target表现选取分解公式。

## 优势、风险与验收

优势是四格各自回答清楚的条件问题，三个Linear配置精确等参，原FULL基线可认证复用。原VIQ、mask、label及监督规则保持一致。

风险包括以下方面。

- RAW含共同channel affine包裹，应披露它与作者rev=False的差别。
- NORM移除的统计同时包含VIQ和mask通道，不能把统计恢复的收益全部解释为电池绝对幅值。
- MLP的20参数差异与隐藏因子化都必须保留，性能差不直接等同于非线性单项因果。
- 原RevIN使用100个零槽统计，辅助cutoff与缺失程度影响mu／sigma。此次分解沿用该行为。
- 原affine撤销分母存在数值敏感性。不得静默加clipping、改变epsilon或提高精度后仍标记旧身份。
- 多个来源已用于研发，三个种子存在历史选择。条件bootstrap不能构成独立新来源保证。

验收至少覆盖FULL原算子与初始化恢复、三Linear参数结构及初值一致、MLP20参数差异、全部参数梯度路径、四cutoff隔离、无效点NaN清理、encoded输出单位、源域选模复算及独立dense评分。先前缺少FAIR FP32 marker的入口问题应在正式训练前一次性核验。

对实际算子身份与参数推导的置信度为高。对新增对照的预测收益尚无实证。
