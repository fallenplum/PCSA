# PCSA：Mode-Query梯度路径分离实验 V1

日期：2026-11-06。定位：明确前向条件化与反向耦合的受控实验，**不是新算法原创性声明，也不是旧模型补种子**。

## 0. 仓库与执行范围

- 仓库：`fallenplum/PCSA`。
- 基点：`ab429cba040798780f6c3da6faf14eaa8fb86a53`。
- 新分支：`codex/mode-query-gradient-routing-v1`。
- 新模型：`MQ-SG`，只停止速率通过历史state-reader的反向路径。
- 四折：HUST / RWTH / ISU_ILCC / MATR；每折source仍是其余九个原来源。
- 种子：3407 / 2024，不补seed42。
- **8次新训练，每次最多4000次成功更新，总上限32000。**
- 复用PM16、MQ-STATIC、MQ-FLOW各8个单元；A-Q另8个作竞争参考；最多40个评价单元。
- 这是建议交给Codex的完整执行任务，尚未在本会话执行真实训练，也未修改远程仓库。

本轮不再添加新前端、教师、Flow、损失、宽度或频率，不改变任何目标域名单和标签支持。工程验收后连续完成8次训练与报告，不能停在初始化或梯度分析阶段；不能凭第一个单元分数取消其余单元。

## 1. 已知证据与不得预设的解释

原Mode-Query任务已完整完成16次新训练、57300次成功更新。主表（两种子风险平均，逐电池后四域等权）：

|模型|source MAPE|target MAPE|target native MAE|
|---|---:|---:|---:|
|PM16|1.857913|9.160728|0.085486674|
|MQ-STATIC|1.857729|9.352591|0.087015825|
|MQ-FLOW|1.850937|9.359286|0.087180784|

FLOW相对STATIC的MAPE增益为-0.006694 pp，95%条件区间[-0.060418,+0.055010]，不能称等效，也没有正收益证据。两个种子分别为-0.734380/+0.720992 pp，平均值掩盖了相反的训练结果。FLOW相对PM16的两种子风险也相反。

源码已确认新增速率路径真实存在，source冻结干预有非零输出变化。不能说查询未接上；不能因seed2024好就选择它为赢家。也没有证据说明梯度冲突是失败的唯一原因。

本次只回答：**前向仍使用同一块电池的Flow速率时，取消“读取历史反过来更新速率”的额外路径，会怎样改变结果？**

## 2. 文献与新颖性边界

1. CATS，NeurIPS 2024，*Are Self-Attentions Effective for Time Series Forecasting?*：已经研究未来相关查询读取历史。官方入口：
   https://proceedings.neurips.cc/paper_files/paper/2024/hash/cf66f995883298c4db2f0dcba28fb211-Abstract-Conference.html
2. SimSiam，CVPR 2021，*Exploring Simple Siamese Representation Learning*：stop-gradient已经是成熟训练设计。官方入口：
   https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.html

文献支持把计算值与梯度通路分开研究，不提供本任务涨点保证。不能移植视觉表示学习中防塌缩的结论，声称本模型必然塌缩或detach一定有效。这个控制本身不是论文级创新。

## 3. 唯一科学改动

原模型：

\[
s=S(H,\lambda),\qquad
z(\tau)=\mu+e^{-\lambda\tau}\odot(s-\mu),
\]
\[
\hat y(\tau)=a(s,c)+D(z(\tau))-D(s).
\]

新模型：

\[
s=S(H,\operatorname{sg}(\lambda)),
\]

其他公式逐字保持。sg仅在反向视为常数，数值不变。

实际集成只需要在`ModeQueryFlow.infer`调用reader的位置改为：

```python
state, details = self.state_reader(H, valid, rate.detach())
# return original theta, NOT detached rate, to the future Flow
return state, anchor, theta, context
```

**禁止**对`H`、`c`、`state`、`mean`、`theta`整体detach，禁止冻结generator_f，禁止未来Flow读取detached rate，禁止改变query函数。mode reader内部仍使用原MQ-FLOW分支。

同一权重、同一输入下，新旧两者前向函数完全相同；部署计算图的数值没有新功能。训练后的权重不要求相同，差异正是训练策略的效果。

### 参数、初始化和接口

- 总参数99845、reader参数5136、无新增参数。
- 恢复每seed已经封存的**未训练MQ-FLOW**权重和buffer，不能从selected微调。
- 包括query/key/value/readout、lambda_init、omega在内逐张量认证。
- 固定权重时FULL与SG在CPU/FP64和GPU/FP32的全部cutoff与query子集数值一致；用预登记容差验证，不为结果临时放宽。
- 初始query调制为零，STATIC、FLOW和SG初始输出应一致。SG与STATIC的初始参数梯度应在数值容差内一致，而FLOW允许存在额外路径梯度。
- 新参考集成代码在`pcsa_model_reference.py`。这里只做过语法检查，没有真实仓库导入验收；Codex必须完成与父类forward/训练alias的适配。loss仅增加arm名称别名，公式与分母不得变化。

## 4. 为什么需要这个控制：准确的链式法则

固定H、c、mu，把lambda当独立中间变量。记E=diag(exp(-lambda*tau))，J_S=ds/dlambda，J_D为decoder Jacobian，J_a为anchor关于state的导数。原模型有：

\[
\frac{\partial\hat y}{\partial\lambda}
=\underbrace{-J_D(z)\,\mathrm{diag}\{\tau e^{-\lambda\tau}\odot(s-\mu)\}}_{g_F:\text{直接未来传播路径}}
+\underbrace{[J_a+J_D(z)E-J_D(s)]J_S}_{g_R:\text{速率—读取—初态/起点路径}}.
\]

在tau=0，直接未来项为零，间接项化为J_a J_S。所以原模型中的起点监督能够经query更新速率。这个路径**不是bug，也不必然有害**，只是与“未来速率只承担未来时间尺度”的直觉不同。

SG只去掉局部rate→reader导数，保留真实Flow rate梯度。由于编码器、condition和generator内部参数共享，**不能说所有模型参数或所有起点梯度都被完全解耦**。

SG采用定向的替代梯度规则，不再是完整复合前向函数的普通全链式梯度；不宣称它是无偏梯度、精确块坐标最优解或跨域理论保证。

## 5. 数据、训练和评价合同全部继承

部署输入只有前100条provided records的VIQ与point_mask。没有观察SOH、SOH100、温度、材料、协议、dataset ID、真实寿命或未来mask输入。

保留上游phase mask涉及静态容量阈值的既有披露；这不是本轮修复或新增信息。

- K100主任务，K40/60/80辅助轮换，BOTH权重0.25。
- encoded future MSE+encoded anchor MSE，原完整有效batch合法分母；不能改microbatch平均。
- tau=(原query记录-K)/1000；128个round(linspace(101,5000,128))查询不变。
- AdamW，lr=3e-4、wd=.01，betas(.9,.999)，eps1e-8，无scheduler。
- effective batch32、microbatch8、FP32、global clip1。
- 每100次成功更新验证，最低1500后按原10次patience，最早2500；每单元最多4000。
- K100 source全程native点MAPE选模，初始权重不参与选模；不改为target或macro挑选。
- Linux/RTX A6000/Python3.11.9/Torch2.9.1+cu128环境类，记录实际版本和每单元运行环境；一物理GPU至多一个本轮训练worker。
- 不跨Windows/Linux续训，不把浮点末位差扩大成根因解释。

## 6. 有限验收与训练执行

P0只做合成前向、VJP、身份和数值检查，不做真实优化调试：

1. SG对FLOW固定权重前向等价；参数、buffer、输入、query、anchor边界一致。
2. reader-rate梯度在SG为零，Flow-rate梯度仍非零；H和reader参数正常有梯度。
3. anchor的局部lambda-reader路径移除，但起点头自身仍可训练。
4. cutoff后NaN/大值隔离、合法输入非有限时报错、全缺失状态为零、query重排与分批一致。
5. 保留原训练RNG设置和数据次序；初态恢复不重新抽样reader。
6. frozen前向等价检查不可通过更改模型函数实现；只增加新arm alias和一处detach。

P0通过后执行全部8个单元，配置信息在JSON中。只有工程/数据安全失败可暂停修复，不以source或target分数中止其他已登记单元。

## 7. 作用量诊断：最多16次source编码器前向，无新训练

使用8个旧MQ-FLOW selected与8个新MQ-SG selected，每单元固定一个source-val批次，最多8块电池，按提供ID稳定哈希选取；同fold使用相同名单。K=100，eval模式，读取合法source标签用于诊断。

编码一次后冻结H、c、mu数值，构造数值相同的独立rate叶节点lambda_F与lambda_R：一个进未来Flow，一个进reader。分别对原未来loss、起点loss及其和做只读VJP。

记录局部坐标中g_F、g_R的范数、点积、cosine（零范数记NA）、sum与共享rate总导数的核对。在SG的真实图中g_R=0；若额外计算“假设恢复反向时”的g_R，必须明确标为反事实梯度，不能报告为真实训练梯度。

**不得**从负点积直接断言目标域失败根因。它只针对当前source批次、固定权重和局部rate坐标，不是全模型参数梯度，更不是未知目标泛化证据。

新SG的标准source恢复前向可复用原QUERY_REF/QUERY_ROLL1干预，记录attention/state/anchor/residual差异；不得按目标结果寻找新的干预或阈值。

## 8. 统计与最终决策

主比较：R(MQ-FLOW)-R(MQ-SG)，正值有利于SG。

关键次比较：R(MQ-STATIC)-R(MQ-SG)、R(PM16)-R(MQ-SG)。A-Q只作竞争参考。

全部source选模封存后，统一评分新target。旧32个单元从已认证保存数组/回执复用，不重新训练、不逐域挑平台、不混合不同初始化。

- 四域等权MAPE为主，native MAE/RMSE为辅。
- 主95%区间：同电池先平均两种子风险，固定域内配对bootstrap10000次，seed20261106；所有臂共享抽样。
- 明确条件于固定域/拟合实例，不将337块×2当674块独立电池，不声称覆盖完整训练随机性或新域。
- 分别报告两个seed、四个域、电池等权、原六窗口、288块近远共同支持及四次完整描述性删域；337块主支持不变。
- 不把固定权重干预等同重新训练控制，不把2种子样本标准差当稳定性证明。

结果解释必须分开：

A. SG只超过FLOW，仍不超过STATIC/PM16：反向路径有经验影响，尚无实用改进。
B. SG同时超过FLOW、STATIC和PM16，且方向与范围合理：支持继续研究单向条件化训练，不证明真实物理协同。
C. SG与FLOW接近或更差：没有证据支持当前stop-gradient干预；不要自动换梯度缩放、交替训练或频率。
D. 个别seed/来源特别好：保留全部反例，不挑最佳seed、不按来源路由。

本控制结束后没有自动新模型/第三seed授权。没有实用收益则关闭当前速率条件查询配置，保留PM16。

## 9. 成本与交付

8次新增神经训练，最多32000次成功更新；0教师拟合、0新增seed、0超参搜索。旧结果复用32，最多40个评价单元。诊断额外优化更新0。

输出目录建议：
- `scripts/mode_query_gradient_routing/`
- `configs/mode_query_gradient_routing_v1/`
- `report/mode_query_gradient_routing_v1/`
- `results/mode_query_gradient_routing_v1/`

报告至少包括执行账本、初值认证、原始主表、每seed/域、共同支持风险、条件区间、局部rate梯度分解、实际reader作用量和成本。

私有保存checkpoint/optimizer/RNG、原始VIQ、scaler、预测/标签/mask和细粒度attention；远端只发布允许共享的代码、聚合和脱敏记录。

## 10. 本地参考验证状态

本执行包的`routing_reference.py`和独立小型网络测试使用CPU/FP64，共12项检查通过；包括前向等价、梯度路径移除、直接Flow路径保留、链式分解和初始STATIC/SG梯度一致。

这是数学玩具系统，不是PM16/Mamba仓库集成，也不是PCSA真实性能证据。`pcsa_model_reference.py`提供完整infer改写，仅语法编译通过。Codex仍须完成真实GPU有限验收。

未运行私有模型、未下载私有checkpoint、未修改远端仓库、没有新训练结果。

## 直接执行指令

从上述基点开新分支，执行JSON的8个MQ-SG单元。唯一科学改动为reader入口的rate.detach，实际future theta保持可微。复用已认证的未训练MQ-FLOW初值与旧预测结果；保持全部数据、预算和损失不变。有限验收后连续训练、source封存、target评分并交付完整报告，不停在诊断阶段，不额外发明新模型。
