# PM16：解析 Flow 与共享时间查询头的最小必要性对照

**状态：拟议任务，尚未执行。日期：2026-11-05。**

仓库 `fallenplum/PCSA`；基点 `a292a215310ffc80cbf6cd15291741fcc6ea4c28`。
新建分支 `codex/pm16-flow-vs-query-v1`。配套 JSON 与本任务书共同冻结，不改上游已完成结论。

## 0. 为什么做这个对照，而不是继续改风险权重

最新来源—电池等权实验已完成8个新训练。原PM16目标域宏MAPE为9.160728%，PM16-BAL为9.583560%；两个种子宏方向均不利于BAL。MATR改善、另外三个域恶化。保留原PM16、原BOTH多前缀目标、原点权训练；不继续权重温度、Group DRO、COORD或按来源路由搜索。

已有记录 `results/state_dynamics_shared_flow_v1/FACTORIAL_REPLACEMENT.json` 明确为 `NO_STARTED_OLD_FACTORIAL_FOUND`，旧因子实验新增拟合数为0。此前设计过的“共同编码器下Flow对共享时间查询头”没有形成已完成结果，不能把后来的观测器/池化实验当作同一个比较。

本轮只有一个研究问题：**在相同PM16历史编码、学习起点、前缀监督和近似相同活跃参数量下，指数潜在状态演化是否比普通共享时间查询函数具有独立预测增量？**

这不是宣称新算法，也不预设Flow必然胜出。若普通查询头足够强，应接受这个结果。若Flow获益，仍只能支持当前解码归纳偏置，不等于真实电化学动力学被辨识。

## 1. 固定合同

- 部署：只读最早100条provided records的VIQ与point_mask。源SOH仅作训练标签，不输入实测SOH100、材料、温度、倍率、协议、dataset ID或未来长度。
- 四个outer target：HUST、RWTH、ISU_ILCC、MATR。每折source仍是原另外九来源。原电池名单、合法标签支持、scaler、128个query及插值评分全部不变。
- query使用原101–5000的128个整数位置；100是提供记录坐标，不能宣称已认证的仪器物理循环。
- 上游phase mask既有静态额定容量阈值限制继续披露，不扩展为全加工链无元数据。
- 坚持原encoded输出和损失，评分才转换native：`native = 0.8 + 0.2 * encoded`。
- 只用3407、2024两个种子。外部target已经历史曝光，本轮封存不能重新制造盲测身份。

## 2. 对照矩阵和唯一预算

|方法|每折×seed|操作|
|---|---:|---|
|PM16-FLOW，原Linux强基线|4×2=8|复用固定selected与已认证结果|
|PM16-QUERY，共享时间查询头|4×2=8|从未训练初值新训练|

新增8次，最多32000次成功更新；核心评价16单元。不得自动补seed42、重跑PM16、调宽度或扫描权重。

基线固定来自 `6e08b59ff1d58267c68c5c781343dd33de604a53` 的 `common_flow_linux_confirmation_v1`；可使用最新risk-weighting分支认证复用的相同PM16档案，但不将PM16-BAL混为基线。先核对checkpoint/scaler/query/支持身份，不重新审计整库。

## 3. 保持的计算图

以 `scripts/common_flow_state_encoder_factorial/model.py:PooledStateDynamicsFlow` 的M版本构建PM16，恢复完整、认证、未训练初值，保留：

`frontend / local / cycle_projection / condition_blocks / condition_norm / condition_pool / state_projection / generator_f / anchor_head`。

所有公共buffer、64维局部编码、16维condition、16维初态和学习起点不变。不能从已选checkpoint微调。只移除原 `decoder` 并建立下面定义的查询读出。

历史编码输出：

\[
s_K\in\mathbb R^{16},\quad c_K\in\mathbb R^{16},\quad
(\lambda_K,\mu_K)=G_F(c_K),\quad \hat a_K=A([s_K,c_K]).
\]

`lambda = softplus(raw_rate)+1e-4`，`mu=tanh(raw_mean)`沿用原公式和参数，所有参数保持活跃。对两个方法都不增加元数据或标签访问。

## 4. 现有Flow与新Query的准确区别

### 4.1 固定参考，不重训

\[
\tau=(n-K)/1000,
\quad s_F(\tau)=\mu+e^{-\lambda\tau}\odot(s_K-\mu),
\]
\[
\hat y_F(n)=\hat a_K+D(s_F(\tau))-D(s_K).
\]

原D为 `Linear(16,64,bias=True) -> GELU -> Linear(64,1,bias=False)`，参数1152。

### 4.2 新查询头

将同样的前缀信息构成查询特征：

\[
u(\tau)=[s_K,\mu,\log(1+\lambda),\tau,\log(1+\tau)]\in\mathbb R^{50}.
\]

`log1p(lambda)`是固定、可逆的数值压缩，不拟合新统计，不提供额外信息。`tau`是已请求的时间位置，不是真实剩余寿命。

\[
\hat y_Q(n)=\hat a_K+q_\psi(u(\tau))-q_\psi(u(0)).
\]

q严格为 `Linear(50,22,bias=True) -> GELU -> Linear(22,1,bias=False)`，共1144参数。PM16总参数100525，新臂100517，只少8个。22由这一容量匹配算式确定，不是物理维度或调参结果。

新臂没有指数传播、不增加历史观测器、没有将所有未来位置独立参数化。`s,mu,lambda`和两个时间特征全部进入q，因此不存在为凑容量而保留闲置生成器的情况。

查询头用独立固定初始化标签 `pm16_shared_query_50_22_v1` 和上游 `_seed`/`isolated_cpu_seed`创建；第一层按既有Linear默认初始化，最后一层Normal(0,0.01)、无输出bias。公共模块张量逐位不变。新旧头形状不同，不能宣称其头部初值相同。

**解释限制：**输入特征映射与隐藏宽度不同，参数量接近不意味着函数类、优化条件或FLOPs相同。比较的是“指数状态构造+共享读出”相对于一个近似同成本、共享时间查询函数的归纳偏置，不是无条件隔离某条乘法指令的因果效应。

## 5. 多前缀和时间边界

每步保留K100主训练，再独立前向K=40/60/80之一，按原成功更新计数轮换。所有前缀前向使用真实cutoff，仅允许记录1..K进入编码。实际target query与标签索引不移动。

\[
\mathcal L=\mathcal L^{future}_{100}+\mathcal L^{anchor}_{100}
 +0.25(\mathcal L^{future}_{K}+\mathcal L^{anchor}_{K}).
\]

两种头均满足 `prediction(K) == learned_anchor(K)`；这不是实测SOH输入。计算q(u0)时使用同一电池同一前向得到的s、mu、lambda。不允许detach任何状态、生成器或anchor梯度。不对预测值clipping。

恢复原有效batch内合法point分母，不继承BAL固定importance coefficients，不加入COORD、分量损失、单调约束、额外时间平滑或PCGrad。

## 6. 有限验收与训练

验收只覆盖新增头和公共接口，不重跑整库审计。至少检查：

1. 公共参数和buffer与认证未训练PM16一致；新头与总参数数目符合1144/100517。
2. K40/60/80/100后不可见输入（包括任意大值或NaN）不影响输出；合法位置非有限则明确失败。
3. 查询n=K时残差精确为0；query置换只置换输出；分批与整批前向在既定容差内一致。
4. 主/辅实际query不移位，tau原点均为K；主输出和评分尺度不重复转换。
5. 合成非退化输入下s、mu、lambda、anchor和查询头都有合法梯度；没有以detach或未使用参数获得假等容量。
6. 原model forward及基线档案不被改写；模型加载无需任何目标标签。

采用Linux/RTX A6000/Python3.11.9/Torch2.9.1+cu128/CUDA12.8的既有环境类；沿用FP32、effective batch32、microbatch8、AdamW(lr3e-4, wd0.01)、gradient clip1、无scheduler。验证每100次成功更新，1500后按原10次无改善早停规则，上限4000。

仍按K100 source全程native点加权MAPE选selected。不能看到target后换为source macro、最差域分数或新的选模器。源内验证不保证OOD选模最优，这一限制并列报告，不在本轮同时改动。

完整跑完8个source单元并封存selected，再统一评价新target。不混用Windows训练，不从跨平台selected续训。复用现有耐久恢复与隐私导出机制，不扩展为一轮无关基础设施重构。

## 7. 评价和结论

主要比较定义：

\[
\Delta=R(\mathrm{QUERY})-R(\mathrm{FLOW}).
\]

正值有利于Flow。主指标沿用四域等权逐电池MAPE；同时报native MAE/RMSE、电池等权、各域、各seed、同电池近远端支持和全部四次删域描述。

在固定四域内做10000次配对电池bootstrap，seed20261105；先平均同电池种子风险，再域等权。主MAPE报告95%区间，MAE与窗口为探索性。这些区间不覆盖新来源与完整训练随机性。

作为投入参考，记录相对MAPE至少2%、MAE差至少0.0005、两seed一致和至少3/4域方向，逐域窗口>5%风险同时附native绝对差。不以某一项单独宣称普遍优越，也不因未达到阈值否认所有平均效应。

必须回答：

- 显式Flow是否超过一个共享时间查询模型，而不只是超过5000维Direct输出头？
- 结果是否跨seed与来源，近端/远端有没有交换代价？
- 速度/显存/有效参数差异如何？共享GPU墙时不冒充独占算法性能。
- 结论能否支持保留该具体状态演化形式？若不能，是否应转向更一般的时间条件预测，而不是给Flow添加专属叙事？

若Flow获益：只支持本匹配设置的结构偏置，不自动支持真实动力学或Mamba不可替代。
若QUERY相近或更好：不能证明所有动力学建模无用，但不能继续把现有Flow当作已证明必要的核心创新。
若种子/域反转：保留有限结论，不新增第三头、更大hidden、核或额外seed救援。

## 8. 文献与信息合同备注

- N-BEATS已有学习基展开与结构化时间序列预测的先例；“输出共享函数”不是本轮原创。
- DomainBed将模型选择视为域泛化的一部分；源验证平均下降不能推出未知域风险下降。
- 2026-11-02公开的FlowBatt采用flow matching和DiT，生成时间不同于电池退化时间；与当前解析affine Flow不是同一个机制。
- 当前读取的作者README与`flowbatt/sampling.py`明确显示生成推理会将已观测SOH prefix传给initializer，且数据划分、SOH归一化、截断/填充及评分合同不同。它应进入最近邻文献表，但本轮不调用其预训练结果作为严格VIQ-only基线，也不把它的报告RMSE与PCSA的MAPE直接比较。不把合法的已观测前缀使用误说成未来泄漏。

参考原文：
- https://arxiv.org/abs/1905.10437
- https://arxiv.org/abs/2007.01434
- https://arxiv.org/abs/2611.03150
- https://github.com/HamidrezaEiv/FlowBatt/blob/main/flowbatt/sampling.py

## 9. 交付与执行出口

保留全部原PM16与BAL证据。本轮发布新的配置、训练台账、逐seed/逐域/同电池窗口表、paired HEAD_EFFECT、参数和计算成本及最终结论。私有RAW、标签、逐电池预测、权重和服务器路径不提交公开报告；其身份与授权私有位置按现有机制保存。

先完成有限验收，随后连续完成8次训练和16个评价单元，不停在模型实现或第一个seed完成处。若必要档案不可恢复，应逐项报告缺口，不能静默补训超预算或创造基线。完成后不自动启动另一轮新架构。

**本任务只是把一个未完成的关键方法对照补齐；不声称已形成电池专属Mamba，也不保证正结果。**
