# PCSA：Flow模式条件化历史读取（Mode-Query Flow）V1

**状态：授权实现并连续执行16次新模型训练。不是零训练评审，不是补旧种子。**

- 仓库：`fallenplum/PCSA`。
- 固定基点：`ce58641af359def22391ecc5fe7fab74853ded0d`。
- 新分支建议：`codex/mode-query-flow-v1`。
- 配套规格：`PCSA_MODE_QUERY_FLOW_V1_SPEC_20261106.json`。
- 参考代码：包内`mode_query.py`、`repository_adapter.py`；将其集成到独立的`scripts/mode_query_flow/`，不要覆盖历史源码。
- 本轮2个新模型：MQ-STATIC、MQ-FLOW。每个4折×2种子，全部完成；不得按第一个种子的结果取消另一模型或剩余任务。
- 正常新增神经训练16次，每次≤4000成功AdamW更新，总≤64000。教师拟合0；辅助新目标0；额外优化调试0；旧训练重跑0。
- 原Linux PM16的8个selected为主基线；已有A-Q 8个selected为竞争参考。最终32个评价单元，其中16个复用。
- 这是一项候选结构机制的检验。不得将数学性质、注意力图、单一平均改善或“Flow”名称当作已成立创新。

## 0. 直接执行的研究问题

在保持PM16的VIQ前端、跨记录Mamba、动力学生成器、学习起点函数、未来Flow、损失与训练设置不变时，仅替换16维初始状态的构造方式：

1. 使用16个普通可学习查询，直接读取压缩前的历史token。
2. 使用相同的16个查询，但由当前电池对应的Flow速率调制查询。

这里的query是“从历史token构造初态的读取请求”，不是上一轮PM16-QUERY的未来时间预测头；两新臂的未来端都仍然是Flow。

唯一主要对比是`R(MQ-STATIC)−R(MQ-FLOW)`；次要实用性对比是`R(PM16)−R(MQ-FLOW)`。MQ-FLOW必须面对前者，不能只超过较旧的模型就将收益归给速率联动。

本轮不检验全网Mamba不可替代性，不添加新的Attention/GRU骨干臂。两新臂都使用相同Mamba，均与相同解析Flow联合训练。

### 当前证据与未证明假设

已知PM16的初态路径为：历史token→mean/last→128→40→16→tanh。跨记录token的64维表示已经包含位置与历史上下文，因此不能宣称公共池化一定丢失全部位置关系。

假设：先由早期全局概况提出预测时间尺度，再据该尺度读取不同历史证据，可能比每个模式固定查询更适合构造可演化状态。

尚未证明：mean/last是主要性能瓶颈；16维对应16种物理退化；快模式应只看最近记录；慢模式应只看最早记录；速率是可辨识物理参数。本轮不把这些命题作为事实。

## 1. 最近邻文献与贡献边界

### CATS（NeurIPS 2024）

Kim等，*Are Self-Attentions Effective for Time Series Forecasting?*。

- 已核对原文4.2节：使用预测位置相关的学习查询，历史序列作为key/value，并进行跨预测位置参数共享。
- 官方入口：https://proceedings.neurips.cc/paper_files/paper/2024/hash/cf66f995883298c4db2f0dcba28fb211-Abstract-Conference.html
- 正文：https://arxiv.org/html/2405.16877v3
- 本轮不是“首次未来查询历史”。区别在于查询索引是固定16个潜在演化坐标，而不是每个未来输出位置；样本相关的Flow速率参与初态读取，再由同一Flow生成任意已知query。是否有独立价值由MQ-FLOW对MQ-STATIC检验。
- 注意另有ICML 2024同名缩写CATS，主题为辅助时间序列；本任务引用的是上述NeurIPS论文。

### HiPPO（NeurIPS 2020）

Gu等，*HiPPO: Recurrent Memory with Optimal Polynomial Projections*。

- 官方入口：https://proceedings.neurips.cc/paper_files/paper/2020/hash/102f0bb6efb3a6128a3c750dd16729be-Abstract.html
- 作者说明：https://hazyresearch.stanford.edu/blog/2020-12-05-hippo
- 它支持“先定义记忆要保留什么，再定义压缩操作”的方法论。它证明的是特定历史函数近似，不是本任务的Bayes充分性、速率对应或泛化保证。本轮不改成HiPPO，也不套用其最优投影结论。

### 已有动态算子工作

Laplace Neural Operator（Nature Machine Intelligence 2024，https://www.nature.com/articles/s42256-024-00844-4）已有输入—输出极点/留数建模。当前只以公开摘要确认此边界，未以该文完整方法推导本层，也未复制其实现。因此“时间尺度组织输入输出”不能作为首次主张。

本轮暂定贡献候选：**预测参数条件化的历史状态构造**，不是cross-attention、正弦编码或指数Flow本身。即使结果为正，也不能据本轮排除普通样本条件化、优化路径、窄查询函数等解释。

## 2. 冻结任务合同

### 2.1 部署输入和坐标

- `raw`: `[B,100,2,150,3]`，最后一维依次为V/I/Q。
- `point_mask`: `[B,100,2,150]`，bool。
- 主要评价`K=100`；原BOTH训练辅助K依次40/60/80。
- 所有源SOH仅用于原监督；真实SOH100、metadata、dataset ID、teacher code均不得进入forward。
- 时间是provided-record坐标，不能声明已认证为物理循环时间。
- 15个局部patch及已有输入编码保持；不新增SOC归一化、温度推断、曲线配准、参考电池或跨样本输入。
- 上游phase mask包含静态容量阈值的历史限制如实披露。当前比较复用既有加工合同，不将共同处理风险称为自动消失。

### 2.2 划分与评分

- 外层四目标：HUST、RWTH、ISU_ILCC、MATR。
- 每折source池仍为其余九个原来源，原训练/验证电池名单、物理身份规则、scaler与合法监督mask保持。
- 未来查询沿用`round(linspace(101,5000,128))`，原合法query监督和dense重建评分，不按真实寿命归一化时间。
- 主结果：每块电池先算风险，同电池两种子风险平均，再域内电池等权、四域等权。
- Native SOH=`0.8+0.2*encoded`只在评分或已登记诊断使用。训练未来/anchor损失均为encoded。
- 四个目标域已有历史研发曝光。新branch、新锁或新模型不创造独立盲测。

## 3. 唯一结构改动：替换初态映射

### 3.1 公共的原PM16部分

保留以下模块及其认证的未训练初值：

`frontend`, `local`, `cycle_projection`, `condition_blocks`, `condition_norm`, `condition_pool`, `generator_f`, `anchor_head`, `decoder`, 原position和query buffers。

历史token与全局概况：

\[
H=E_\theta(X_{1:K})\in\mathbb R^{B\times K\times64},\quad
h=[\mathrm{Mean}_{valid}(H),\mathrm{Last}_{valid}(H)]\in\mathbb R^{B\times128}.
\]

仍然按照原式生成：

\[
c=P_c(h)\in\mathbb R^{B\times16},\qquad
\lambda=\mathrm{softplus}(G_\lambda(c))+10^{-4},\quad
\mu=\tanh(G_\mu(c)).
\]

**不删除mean/last这条条件路径。**本轮只绕过原初态路径中的公共池化，并不宣称消除了所有信息瓶颈。

### 3.2 移除原state_projection，不增加残差旁路

原`128→40→16`的`state_projection`有5816参数。两个新模型必须真的删除它，不能保留一个不参与前向的副本，也不能与新state_reader相加。

新state_reader接受：

- 历史token `H`: `[B,K,64]`；
- 有效记录 `valid`: `[B,K]`；
- 当前前缀生成的速率`lambda`: `[B,16]`。

它输出16维初态`s`。所有未来查询共享这一初态；预测位置n不能参与state_reader。

### 3.3 公共key、value和状态读出

- `W_key`: 64→32，**无bias**。给key加同一个bias在softmax中会抵消，不注册这种永久无用参数。
- `W_value`: 64→32，无bias。
- 学习查询 `e`: `[16,32]`，两臂相同。
- 逐模式状态读出权重`w`: `[16,32]`和bias`b`: `[16]`，两臂相同。
- 单层单组cross-attention，16个查询，不另加self-attention、FFN、LayerNorm、attention dropout或query masking。

\[
k_t=W_{key}H_t,\quad v_t=W_{value}H_t,
\]
\[
\alpha_{j,t}=\operatorname{softmax}_{t\in valid}
\left(\frac{q_j^\top k_t}{\sqrt{32}}\right),\quad
m_j=\sum_t\alpha_{j,t}v_t,
\]
\[
s_j=\tanh(w_j^\top m_j+b_j).
\]

STATIC的“静态”只表示查询参数不随电池改变；key/value随电池变化，所以STATIC的注意力和初态不是跨电池常数。

### 3.4 MQ-STATIC：普通可学习模式查询

\[
q_j=e_j.
\]

16个查询全部由预测损失学习。没有死分支、固定随机输出或降低训练预算。

### 3.5 MQ-FLOW：对应Flow速率条件查询

不另加可学习速率MLP，避免模型容量差异。使用固定32维连续编码：

\[
\omega_l=2^{-l/4},\quad l=0,\ldots,15,
\]
\[
\phi(\ell)=\big[\sin(\omega_0\ell),\ldots,\sin(\omega_{15}\ell),
\cos(\omega_0\ell),\ldots,\cos(\omega_{15}\ell)\big],
\]
\[
\boxed{q_{i,j}=e_j+\phi(\log\lambda_{i,j})-\phi(\log\lambda_j^{init}).}
\]

`lambda_init`来自认证的**未训练PM16**生成器：`softplus(generator_f.net[-1].bias[:16])+1e-4`。其速率行的weight必须为0，这与当前基座初始化一致。

该buffer不是从训练、验证或目标数据估计的统计。两臂均注册相同buffer。它不作为外部信息，也不新增参数。

- 同模式索引j对应同一个Flow状态、速率与平衡位置。**不按速率排序**，不进行top-k路由，不将模式名物理化。
- 编码权重固定1、频率固定上述值，不搜索。
- 这是一种具体工程参数化，不是理论最优编码；正弦编码可能有表达与优化局限，报告须披露。
- 不将“大lambda”强行限制为只看近期历史。记忆选择由内容、已继承的位置编码和查询共同学习。
- 不对lambda或其查询特征detach。Flow直接路径和新增历史读取路径都接受梯度。

### 3.6 无环计算图及梯度解释

```
VIQ -> H -> mean/last -> c -> lambda, mu
        |                       |
        +---- key/value <-------+ (lambda只进入MQ-FLOW的query)
                   |
                   s
             /           
       anchor(s,c)     Flow(s,lambda,mu) -> decoder difference
             \           /
                  prediction
```

不会先读取未来再决定过去。`lambda`一次性由已知前缀得到，`s`不回流重算lambda；不存在固定点迭代。

MQ-STATIC已有lambda→未来Flow的梯度路径；MQ-FLOW额外有lambda→query→s→预测的路径。两臂梯度因此可以不同，但均为标准一阶自动微分，不使用二阶优化器或teacher。

### 3.7 原学习起点和Flow方程保持

\[
\hat a_K=\mathrm{anchor\_head}([s,c]),
\]
\[
s(n)=\mu+e^{-\lambda(n-K)/1000}\odot(s-\mu),
\]
\[
\hat y(n)=\hat a_K+D(s(n))-D(s).
\]

学习起点**函数及初值**不变，但它读取的s改变，且各臂端到端训练，因此不能声称数值anchor、lambda或训练后的编码器被固定。

`n=K`必须精确返回本模型anchor。不输入实测SOH100，不对预测强制单调或事后夹逼成有利曲线。

## 4. 参数、初始化与可计算性质

### 4.1 活跃参数数目

|部件|参数数|
|---|---:|
|W_key 64×32|2048|
|W_value 64×32|2048|
|查询表16×32|512|
|逐模式读出16×32|512|
|逐模式bias16|16|
|新state_reader合计|5136|
|被移除state_projection|5816|
|PM16原总数|100525|
|MQ-STATIC总数|99845|
|MQ-FLOW总数|99845|

这两新臂精确同容量，比PM16少680个参数。不得保留无用state_projection来凑参数。与PM16的比较仍有函数类和初始化差异；主要机制比较是两新臂之间。

### 4.2 新模块初始化

- 使用隔离CPU RNG，tag固定`pcsa_mode_query_flow_v1_reader`，不重置训练dropout RNG。
- key/value：Xavier uniform；query：Normal(0,1)；mode_readout：Normal(0,1/sqrt32)；bias：0。
- 两臂同seed所有learned tensors与buffers逐位相同；公共PM16初值均来自原认证未训练归档，不能从selected微调。
- 基座未训练速率与lambda_init相同，因此两新臂首次前向相同（同平台同eval/mask）。但对lambda的梯度可不同，这是预期，不要求梯度相同。
- 不要求MQ初始输出等于PM16：它是替换初态映射，不是zero residual adapter。

### 4.3 数学性质与不能据此推断的结论

1. 有效attention非负且和为1；状态读取在value凸包中，再经过逐模式标量投影和tanh。无法据此推出预测精度提高。
2. 无效token不进入key/value/softmax；全部无效时attention和s严格为0，随后保留原模型的无信息anchor行为，不删除该电池。
3. phi对log-rate是连续可导的：
   `||phi(l1)-phi(l2)|| <= sqrt(sum_l omega_l^2)*|l1-l2|`。
   查询差不是不连续的排序/路由。这个局部性质不是跨域鲁棒性定理。
4. 给定固定lambda/mu，原Flow的半群关系不变；改变预测query子集不改变s、lambda或mu。
5. 对平方风险，压缩表示T(H)与完整H的理想风险差为：
   `E||E[Y|H]-E[Y|T(H)]||²`（需固定支持/评价分布）。这解释为何应关注预测信息保留，但**不证明新T比旧T更充分**。
6. 新增读取计算随K为O(16*K*32)，参数不随预测长度增长。原历史Mamba的dense实现复杂度没有改变；不得声称整网使用官方fused线性scan。

## 5. 固定16个训练任务与16个复用单元

新训练：MQ-STATIC / MQ-FLOW × HUST/RWTH/ISU_ILCC/MATR × seeds 3407/2024。

- 新训练16；每个≤4000成功更新；总≤64000。
- 主基线PM16-FLOW 8个selected：来自`results/common_flow_linux_confirmation_v1`内认证全Linux的PM16单元，或当前四格/FSD报告引用的同一身份链；禁止取旧Windows PM16。
- 竞争参考PA16-QUERY 8个selected：来自`results/backbone_flow_factorial_closure_v1`内已有A-Q。不得用A-F代替。
- 核心主对照为MQ两臂与PM16，共24个；加入A-Q参考后总32个评价单元。
- 不重训旧基线，不添加seed42。缺失复用工件时先查原manifest与现有私有归档，不凭文件名伪造路径或重算更有利的控制。不擅自把复用失败转成新训练授权。

## 6. 训练合同：只换state_reader

保持原已认证PM16循环：

- AdamW lr=3e-4，weight_decay=.01，betas=(.9,.999)，eps=1e-8，无scheduler。
- 有效batch32，microbatch8，FP32，global grad clip=1。
- 每100次成功更新source验证；1500前重置patience，随后10次不改善停止；最多4000成功更新。初始状态不能被选为最佳。
- 按原K100完整native点加权MAPE选择checkpoint，不修改成宏MAPE或新aux指标。
- 原batch合法query/anchor分母：分母在完整effective batch固定，不能改成microbatch均值之和。
- `L = L_future100 + L_anchor100 + .25*(L_futureK + L_anchorK)`，K40/60/80沿原序列轮换；标签实际query索引不移动。
- 无teacher/蒸馏、COORD、BAL、META、PG、CT、QSR、EPO或新一致性正则。
- 原Mamba dropout保留，新读取层不加dropout。
- 沿用已记录Linux/RTX A6000/Python3.11.9/Torch2.9.1+cu128环境类；逐job记录实际版本、设备及计算设置。不能把一臂固定在Windows、另一臂固定在Linux。
- 每张物理GPU同时最多1个本轮训练worker；并发只影响调度，不增加预算。
- 完成16个source selected与source恢复后，统一开启新target评价。target在训练中不可用于选层、调宽、调频率、选seed或提前终止。

### 工程恢复

基础规格和分析规格在首个正式更新前封存。训练中允许记录明确的工程恢复，不允许另起新随机轨迹挑成绩；resume必须恢复参数、优化器、RNG、数据游标和成功更新计数。

浮点恢复检查先在P0固定：新模型FP32绝对容差2e-6、相对1e-5；旧固定数组的指标复算独立检查。不能因末位差反复重放并挑通过的一次，也不能把容差通过称为逐位相同。

出现真实非有限优化中止时保留失败，区分工程故障与模型数值失败；不能更改模型/权重后沿用同一科学run名称。

## 7. P0有限验收后直接训练

本包参考代码在本地CPU合成环境已通过25项测试；它没有访问PCSA私有数据或真实checkpoint，也未执行优化器更新。Codex应在固定checkout与GPU完成集成验证，不能把包内CPU结果当成仓库验收。

至少核验：

1. 原共同模块身份、删除5816参数、两臂5136参数、总99845，无闲置模块。
2. 同seed两臂初始参数/buffer逐位同一，eval初始输出一致；PM16预测不要求相等。
3. K40/60/80/100截断：截断后raw改NaN/极大值不影响输出；合法可见非有限值必须报错。
4. key mask概率为0，有效行和为1，全缺失状态为0；last/mean和原PM16一致。
5. 只改变某模式的query输入速率时，只改变该模式的reader query/state；经过共享decoder后允许影响整个预测。
6. STATIC没有lambda→reader路径；FLOW有该路径，且generator、encoder、query/key/value/readout均有有限的合法梯度。
7. n=K精确anchor，query置换、分批query、分批电池、不同cutoff接口一致。
8. 未训练lambda_ref不能用selected重新估计；两臂初值不得被warm-start选中权重替换。
9. 一个source-train batch的正反向有限性和目标完整batch分母检查，0 optimizer.step。

**P0不是要求随机初值先提高source预测。**不得用训练前的随机注意力图或随机增益决定取消哪一臂。有限工程验收完成后，连续执行16次训练和完整报告，不停在文献/缓存/初始化阶段。

## 8. 机制作用量：不只报告注意力热图

全部为source-validation、固定selected、零额外优化更新。先完成并封存source诊断，再目标评分。保留四个cutoff；按每个fold/seed保存电池级摘要，公开仅聚合。

### 8.1 是否有实际速率条件作用

对MQ-FLOW记录每模式：

- lambda跨电池及跨cutoff分位数、log(lambda/lambda_init)分位数；
- `||rate_query_delta|| / max(||e||,eps)`；
- attention熵、有效历史记录数、不同模式attention两两余弦/Jensen–Shannon距离；
- s饱和比例、模式输出敏感度、训练首2步和每100步的分组梯度范数。

模式相似不能通过额外diversity loss修复；记录后照原合同完成。

### 8.2 冻结模型的两个预定干预

仅改变reader中的速率输入，不改变实际Flow传播使用的lambda、mu或原encoder token：

1. `QUERY_REF`：reader速率改为该模式lambda_init（取消样本速率调制）。
2. `QUERY_ROLL1`：reader速率向量按模式固定循环移位1位（破坏同索引配对），真实Flow速率仍保留原对应关系。

根据新的s正常重算原anchor；记录anchor、future residual、完整预测分别变化。不能声称只改了残差或保持anchor数值。

报告attention变化、state变化、预测RMS和source误差变化。它们是依赖性检验，不是重新训练的STATIC对照，也不是物理因果证据。不能通过target筛选干预幅度或有利电池。

### 8.3 梯度耦合检查

在固定source小批次上，局部冻结H/c以及Flow直接输入，仅将reader收到的lambda作为叶节点求导，确认query路径的预测敏感度；另给完整网络路径的正常梯度记录。两者不混为一个因果贡献比例。

查询路径没有被使用时，应报告机制未建立，而不是追加条件网络、频率、温度、门控或新loss。

## 9. 统计、评价和结论

### 主次比较

唯一主要比较：`MQ-STATIC − MQ-FLOW`的四域宏MAPE。

关键实用性次比较：`PM16 − MQ-FLOW`的MAPE与native MAE。
其他：`PM16 − MQ-STATIC`、A-Q竞争参考、每域每seed、近101–200/远501–1000共同支持、电池等权、四次固定删一域、level与centered MSE、运行开销。

固定四域同电池配对bootstrap10000次，seed20261106。先同电池平均已拟合两种子风险，共用抽样计算各臂。只为主比较做主要95%条件区间，其余探索性。不把337电池×2 seed当674独立电池，不把source重复context当独立电池。

两seed的配对差单独报告；不以条件电池区间替代训练随机性。四域全部保留，无dataset路由、选择性删域、按模型重定义支持或改变主指标。

### 不采用单一“晋级”标签掩盖结果

将以下三件事分别结论化：

1. **实用性**：两新模型是否超过原PM16，代价在哪些域/时距？
2. **联动增量**：MQ-FLOW是否超过同容量STATIC，两个seed方向是否一致，效应量/区间怎样？
3. **机制作用**：查询速率输入是否确实改变历史读取，并进入真实预测，而不只是函数名或热图变化？

结果解释：

|结果|允许结论|
|---|---|
|FLOW超过STATIC与PM16，且方向与代价可接受|该固定速率条件化状态构造值得继续研究；非已证实物理状态或发表保证|
|STATIC与FLOW均超过PM16，但二者接近|更直接支持模式查询池化，不支持速率联动必要性|
|FLOW超过STATIC但都不如PM16|机制条件比较有信号，整体方法没有替换价值|
|STATIC更好|接受普通模式查询控制，不为保住“Flow联动”改配置|
|仅一个来源拉低均值|限定来源，不删除反例、不按名称选择模型|
|查询/状态干预几乎不改变预测|联动未形成可用作用；不自动增幅或扩宽救结果|

不得要求所有数据集/种子/点都完胜才承认任何正效应，也不得只超过一个弱控制就升级方法。预留资源不触发任何新训练：本轮16次即结束；进一步研究必须另有用户授权。

## 10. 必须交付的工件

最少包括：

- `MODEL_SPEC.md`、`LITERATURE_AND_BOUNDARY.md`、`EXPERIMENT_LOCK.json`。
- `INITIALIZER_AUTHENTICATION.json`、`INPUT_REUSE_AUTHENTICATION.json`、`P0_ACCEPTANCE.json`。
- `TRAINING_LEDGER.csv`、`COMPUTE_COST.csv`、`SOURCE_SELECTIONS_COMPLETE.json`。
- `PRIMARY_RESULTS.csv`、`PER_SEED.csv`、`PER_DOMAIN.csv`、`DOMAIN_WINDOW_RISKS.csv`、`NEAR_FAR_SAME_CELL.csv`、`LEAVE_ONE_DOMAIN_SENSITIVITY.csv`。
- `QUERY_ACTIVATION.csv`、`QUERY_INTERVENTIONS.csv`、`QUERY_GRADIENT_PATHS.json`。
- `INDEPENDENT_REPLAY.json`、`FINAL_RESEARCH_ANSWER.md`、`FINAL_EVIDENCE_REVIEW.md`、`COMPLETE.json`。

原始VIQ、教师历史工件、完整权重/优化器/RNG、scaler、逐电池预测/标签/mask、详细attention只保存在授权私有目录；公开仓库只发布允许的源码、配置、测试、聚合结果、脱敏运行身份。

报告优先解释科学结果，不用大量哈希/恢复日志替代误差与机制分析。恢复细节放附录。模型、预算、实际完成数和所有负结果必须清楚。

## 11. 参考代码使用说明和已执行检查

包内模块没有完整数据控制器：Codex应复用原PM16训练/评价框架，而不是另写一套评分口径。

- `mode_query.py`：5136参数的两种模式读取器。
- `repository_adapter.py`：接入认证PM16的构造、infer、原Flow读出；公共源文件必须保持原SHA。
- `test_mode_query.py`：25项CPU合成测试，无optimizer、无私有数据；adapter测试使用玩具前端，不能替代真实Mamba验收。
- `REFERENCE_TEST_RESULT.json`：本地执行环境和结果。
- `RUN_UNITS.csv`：明确16个新训练和16个认证复用单元。

建议集成后命令接口：

```bash
python -m scripts.mode_query_flow.acceptance --spec configs/mode_query_flow_v1.json
python -m scripts.mode_query_flow.controller --spec configs/mode_query_flow_v1.json
python -m scripts.mode_query_flow.report --spec configs/mode_query_flow_v1.json
```

这些controller/acceptance/report由Codex按原repo框架集成；不得声称本包已经在真实PCSA跑过上述命令。整个任务是“实现并完成训练”，不是“只实现控制器然后等待确认”。

## 给Codex的短指令

从固定commit建立独立分支，执行本任务与JSON。只替换PM16的state_projection，新增MQ-STATIC/MQ-FLOW各8次训练，复用PM16/A-Q各8个selected。封存后连续完成P0、16条source训练、source恢复与机制诊断、统一target评分及完整报告。不更换任务、不加入额外输入、教师、观测器、损失或补种子。不因为首个seed不利停剩余任务，也不根据目标结果调查询宽度或速率编码。完成后推送允许的源码与聚合工件到PCSA新分支。
