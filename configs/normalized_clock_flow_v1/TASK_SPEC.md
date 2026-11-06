# PCSA：归一化非自治时钟 Flow V1——完整执行任务

**状态：新模型候选；本文件授权24次正式新训练，不是零训练评审。**

- 仓库：`fallenplum/PCSA`
- 固定基点：`28e7fc8ab8280394260d0fb93e26deb2d5756d99`
- 新建分支：`codex/normalized-clock-flow-v1`
- 正式新模型：`NC-RATE`、`NC-GLOBAL`、`NC-COND`
- 新训练：3模型 × 4固定LODO × 2既定种子 = **24次**
- 每次最多4000个成功AdamW更新；总上限 **96,000**
- 固定复用：原Linux PM16与Attention–Query各8个selected；总评价40单元。
- 合成数学模块已通过23项CPU测试，但尚未在PCSA私有数据/权重和GPU上集成。本任务必须完成有限GPU验收和真实训练。

## 0. 一句话任务与结束条件

在不改历史Mamba、mean/last池化、r16初态、原BOTH监督或输入预算的情况下，检验：**用早期VIQ预测一个起点速度归一、可加速也可减速的未来潜在时钟，是否优于相同新增容量的恒定速率修正，以及只学习一套全局时钟。**

这次修改未来状态演化，而不是继续修改历史查询或梯度。完成有限验收后，连续执行全部24次source训练、选模封存、有限source机制诊断、统一target评价和最终报告。不要停在代码、缓存、文献或测试阶段。

允许因数值不有限、身份不符、标签权限或真实运行故障暂停并修复；禁止因为某个早期分数不好就取消尚未完成的臂、折或种子。工程修复不得改变科学配置，保留旧锁、错误日志与修复差异。没有得分驱动的自动超参搜索、第四网络或补seed42。

## 1. 为什么提出这个问题，以及不能怎样解释

原PM16的未来状态为

\[
z(\tau)=\mu+e^{-\lambda\tau}\odot(s-\mu),\quad
\hat y=\hat a+D(z(\tau))-D(s).
\]

每块电池的lambda/mu由其VIQ前缀生成，之后在全部未来查询中保持固定。本轮考虑只改变推进坐标，令

\[
z(\tau)=\mu+e^{-\lambda T(\tau)}\odot(s-\mu).
\]

拟检验的是“未来潜在进程能否在不同阶段改变速度”这一函数参数化，而不是预设某一来源失败由饱和造成。

必须保留以下边界：

1. 原PM16有非线性D，能够输出有曲率甚至局部回升的SOH。不能说旧模型只能预测单指数、不能表达拐点或必然完全饱和。
2. 新时钟不增加对未来工况的信息。不能恢复任意未知未来使用情境的唯一退化轨迹。
3. 这个标量时钟是预测坐标，不是认证的电化学损伤、物理寿命、SOC或真实老化时间。
4. 不以“Mamba必须不可替代”为前提。先检验当前Mamba基座上的具体未来算子。
5. 时间重参数化、sigmoid阶段变化和Neural Flow都有直接先例；本轮不是已完成原创性论证的论文方法。
6. 保持所有旧正负实验不变。不要启动MQ/SG、CT、观测器、FSD、PG、EPO、Carry、META或BAL的延伸。

## 2. 不变的数据与信息合同

- 部署输入：`raw[B,100,2,150,3]`，通道V/I/Q；布尔`point_mask[B,100,2,150]`；允许的前缀截断K与查询记录坐标。
- 部署禁止输入：真实SOH前缀/真实SOH100、材料、温度、倍率、协议、dataset ID、未来VIQ、真实寿命、未来有效长度、future mask、teacher code。
- 训练监督：原合法source未来SOH与source起点标签。原encoded/native转换保持。
- provided records不冒称已认证物理循环或等间隔仪器时间。上游phase mask静态容量阈值的历史限制继续披露。
- 外层目标：HUST、RWTH、ISU_ILCC、MATR。每次训练source仍是其余九个原来源，不是只在这四个来源中轮换。
- 种子：3407、2024。原cell split、train-only scaler、mask、缓存和评价支持哈希复用，不重抽、不换归一化。
- 查询：`round(linspace(101,5000,128))`；主评价仍用原固定query插值到原合法dense支持。不把无标签尾部补真值。
- K100主任务，K40/60/80原辅助任务；辅助query仍是原真实记录坐标，`tau=(query-K)/1000`。不能移位label或把K后输入暴露给模型。
- 四域已有历史开发曝光，冻结新配置不会将它们变成新的盲测。

## 3. 模型结构与精确公式

### 3.1 原PM16模块全部保留

使用`common_flow_state_encoder_factorial.model.build('PM16',...)`恢复认证的**未训练**PM16，不以MQ、FSD或训练selected作为初始化。

保留：frontend、local、cycle_projection、condition_blocks、condition_norm、condition_pool、state_projection、generator_f、anchor_head、decoder、record_position、query_records。

原路径为：

\[
H\in\mathbb R^{B\times K\times64},\quad
h=[\mathrm{mean}(H),\mathrm{last}(H)]\in\mathbb R^{B\times128},
\]
\[
c=\mathrm{condition\_pool}(h)\in\mathbb R^{B\times16},\quad
s=\tanh(\mathrm{state\_projection}(h)),\quad
(\lambda,\mu)=\mathrm{generator\_f}(c),
\]
\[
\hat a=\mathrm{anchor\_head}([s,c]).
\]

不能再删除state_projection或插入mode reader。

### 3.2 个体时钟的三个参数

`NC-COND`增加`Linear(16,16) -> GELU -> Linear(16,3)`，输出r0,r1,r2。含bias，共323参数。没有新dropout或辅助损失。

\[
\gamma=3.75[\sigma(r_0+\operatorname{logit}0.2)-0.2]\in(-0.75,3),
\]
\[
c_t=0.05+4.85\sigma\bigl(r_1+\operatorname{logit}((1-0.05)/4.85)\bigr),
\]
\[
w=0.05+1.95\sigma\bigl(r_2+\operatorname{logit}((0.25-0.05)/1.95)\bigr).
\]

注意`c_t`是时钟过渡中心，和16维condition c不是同一变量。其范围分别为：c_t∈(.05,4.9)，w∈(.05,2)，单位是tau坐标。对应50–4900与50–2000个provided-record跨度，这是覆盖固定预测范围的工程界，不是物理先验常数，不搜索边界。

初值r=0时gamma=0，c_t=1，w=.25。实现中gamma采用同设备同dtype的两个sigmoid结果相减，使零原始输出精确得到gamma=0。

### 3.3 起点速度归一的时钟

定义

\[
p_0=\sigma(-c_t/w),\qquad
I(\tau)=w\left[\operatorname{softplus}((\tau-c_t)/w)-\operatorname{softplus}(-c_t/w)\right],
\]
\[
\boxed{T(\tau)=\tau+\frac{\gamma[I(\tau)-p_0\tau]}{1+\gamma p_0}}.
\]

对应速度：

\[
v(\tau)=T'(\tau)=\frac{1+\gamma\sigma((\tau-c_t)/w)}{1+\gamma p_0}.
\]

所有16个潜在通道共享同一块电池同一前缀的时钟；不输出16个独立时钟，不扩大参数空间。

Future:

\[
z(\tau)=\mu+\exp[-\lambda T(\tau)]\odot(s-\mu).
\]

继续沿用原exp/expm1数值实现和原state-only读出差分。Anchor函数不接收时钟参数；端到端训练后公共编码器和anchor的数值可以改变，不能声称与旧selected固定相同。

输入时钟不含请求query集合的统计量、future mask、真实长度或真实knee。每个query独立计算，无数值积分和逐未来循环自回归。前缀K改变后重新只用该前缀计算condition和时钟参数，不要求不同信息集合产生相同参数。

### 3.4 另外两个必要控制

**NC-RATE：同容量恒定速率修正。** 使用完全相同的16→16→3网络和同初值，仍用T=tau。令x_j是认证初始log(lambda_j)在[-1,1]上的线性坐标，固定

\[
P_j=[1,x_j,(3x_j^2-1)/2],
\]
\[
\lambda_j^{\mathrm{eff}}=\lambda_j\exp\left[\frac{\log4}{3}P_j\tanh(r)\right].
\]

P是冻结buffer，不重排模式，不用任何标签生成；三个输出都具有实际作用。速率倍率∈[.25,4]，在一块电池的整个未来区间固定。该臂提供一样的新增容量和前缀条件化，但不提供随未来跨度变化的时钟。

这是比一个共同线性时间倍数更强的控制：它允许改变不同模式的恒定速率。主比较隔离的是两种动态参数化在近似相同工程约束下的差异，不夸称严格只改变一个数学基函数。

**NC-GLOBAL：全局非线性时钟。** 使用相同T公式，但仅学习三个全局raw参数，所有source电池共享；不同外层fold独立训练。无新增条件网络，不复制闲置参数凑容量。它回答个体前缀条件化是否必要。其参数量低于COND，不能称精确等容量的个体化消融。

### 3.5 参数账目

|方法|新增参数|总参数|
|---|---:|---:|
|NC-RATE|323|100848|
|NC-GLOBAL|3|100528|
|NC-COND|323|100848|
|原PM16|0|100525|

RATE/COND的新增网络张量逐位相同。GLOBAL的3个raw参数初始化零。公共PM16张量从同seed未训练归档恢复，使用隔离CPU RNG初始化新增网络，不能重置训练dropout RNG。

新网络最后一层权重和bias均为0；原网络预测在初始化时应被全部新臂恢复。在gamma=0时，c_t/w的梯度暂时为0是参数化的预期性质，不是接线错误；gamma变化后检查它们能否实际参与学习。其初始梯度与RATE不要求一致。

## 4. 可证明性质与必须限制的主张

### 4.1 起点不变、初始速率尺度不变

\[T(0)=0,\quad T'(0)=1.\]

原点归一避免任意共同时间倍数与lambda之间的简单尺度混淆。若T=a tau，则可完全吸收入lambda'=a lambda；这不是新的未来形状机制。所以必须检查真实学习到的T是否非仿射。

这不保证所有参数可辨识：gamma=0时c_t,w无效；有限观测支持内多个参数仍可能产生接近的曲线。

### 4.2 正速度与状态界

由于gamma∈(-.75,3)、c_t>0、w>0且tau>=0，可得

\[1/4\leq T'(\tau)\leq4,\qquad \tau/4\leq T(\tau)\leq4\tau.\]

lambda>0时，潜在状态仍是初态s与mu的逐维凸组合。原s/mu在[-1,1]内，则未来潜在状态也在该区间内。

不因此保证SOH单调或精度。D仍非线性，保留容量回升的表达可能；不能将正速度解释为观测SOH必须下降。

### 4.3 新的曲率来源

\[
\dot z=-\lambda v(\tau)(z-\mu),
\]
\[
\ddot z=[\lambda^2v(\tau)^2-\lambda v'(\tau)](z-\mu).
\]

相对恒定推进，新增的是v'项，能在潜在状态层改变加速/减速结构，不仅改变平均速率。该结论限定于潜在状态；原非线性D本来就可能产生复杂SOH曲率，不以此证明其无法表示knee。

### 4.4 两时间转移，而非错误的平移半群

固定同一前缀的全部参数、且保持原时钟原点，

\[
\Psi_{t_2,t_1}(z)=\mu+e^{-\lambda[T(t_2)-T(t_1)]}(z-\mu)
\]

满足两时间组合。一般不能用T(t2-t1)重置时钟，也不能宣称Phi(t1+t2)=Phi(t2)Phi(t1)的时间平移不变半群。代码验收必须分别验证正确组合与非恒定时钟的重启反例。

## 5. 文献依据与原创性边界

1. **Neural Flows: Efficient Alternative to Neural ODEs, NeurIPS2021**。
   方法和附录A.6说明直接学习解映射以及自治/非自治Flow的区别。
   官方入口：https://proceedings.neurips.cc/paper_files/paper/2021/hash/b21f9f98829dea9a48fd8aaddc1f159d-Abstract.html
   原文HTML：https://arxiv.org/html/2110.13040
   不把解析演化、初值一致性、ODE解映射当成首次提出。
2. **Li et al., Coupling a capacity fade model with machine learning for early prediction of the battery capacity trajectory, Applied Energy389(2025)125703**。
   方法3.4使用power-law与sigmoid结合，4.4端到端预测经验退化参数；也说明某些数据不呈现明显knee，其形式非通用。
   DOI：10.1016/j.apenergy.2025.125703；作者稿：https://wzy.ece.iastate.edu/CV/c230.pdf
   本次核对方法解析文字；网页截图因文件大小失败，不声称逐图完整复核。其Ah-throughput与早期特征、协议不同，不把其数字横比当前LODO。
3. **StretchTime: Adaptive Time Series Forecasting via Symplectic Attention, ICML2026**。
   官方页：https://proceedings.mlr.press/v306/kim26bk.html
   官方摘要已有输入条件时间warping与注意力位置编码。本次未完整获取全文PDF，只用于明确“可学习时间变换不是空白”，不迁移其证明或结论。
4. **Review—Knees in Lithium-Ion Battery Aging Trajectories, JES2022**。
   https://arxiv.org/abs/2201.02891
   说明不同内部变化轨迹可能产生knee，不支持“所有当前数据都需要knee模型”。

本轮拟争取的区别是：严格早期VIQ条件下，起点速度归一的非线性时钟与紧凑解析Flow组合，并用全局时钟和同容量恒定速率控制，检验个体阶段推进的预测价值。它目前是具体候选，不是已经确认的论文原创贡献。

## 6. 训练、预算与复用

三臂×HUST/RWTH/ISU_ILCC/MATR×3407/2024 =24次。逐单元名见JSON。

原PM16及PA16-QUERY各8个selected复用，优先复用既有封存评价数组和认证记录。不重新训练基线，不用平均种子权重或测试时集成。

训练保持：AdamW lr3e-4、weight_decay .01、betas(.9,.999)、eps1e-8；无scheduler；FP32；global gradient clip1；有效batch32、microbatch8；每100成功更新验证；原FAIR早停(1500后重置，再10次无改善，最早2500)，最多4000；初值不参与checkpoint选择。

loss保持原encoded未来MSE+encoded anchor MSE，以及0.25倍独立K40/60/80辅助前向。query与anchor分母均使用完整effective batch的合法数量，不改为每microbatch平均，不变为域等权或电池等权训练。

选模仍用原K100 full native point-weighted MAPE。目标宏MAPE仍按先电池/seed再域内、四域等权汇总。不得同时修改选择器或用target决定最佳checkpoint。

运行环境保持原Linux/RTX A6000/Python3.11.9/Torch2.9.1+cu128环境类，逐job登记实际版本、driver及GPU；不跨Windows/Linux续训。共享卡计时不等于独占速度或FLOPs。

不对模型性能设置跨单元中途取消条件。全部source选模封存后，再做source机制诊断，最后统一打开target做新模型评分。旧target曾曝光的事实始终保留。

## 7. P0有限验收与source前置证据

### 数学和接口

运行包内23项CPU测试；在实际GPU补：共同初值哈希、所有新臂初始预测恢复PM16、cutoff之后NaN隔离、全缺失/局部缺失、query置换/分批、起点精确一致、所有合法梯度、实际参数数量、损失分母、状态字典无teacher/metadata，以及极端参数FP32有限。

参考integration文件依赖实际PCSA。可为运行器字段、导入路径做兼容修复，但不改变公式和科学配置；先用一个source microbatch完成无优化前反向验收，再启动controller，避免空dispatch或初值身份错误后又偷偷重采样。

### source-only形态描述，不拟合新模型

使用原source-train合法标签和记录坐标，一次遍历记录101–200、201–500、501–1000、1001–5000各窗口的逐电池最小二乘斜率及支持数量。每窗口至少5个不同合法记录，否则NA；优先使用原有dense合法标签，只有query数据时如实记录支持不足，不额外补齐标签。

它只说明source轨迹中是否有可见的阶段变化，不证明旧PM16无法表达这些变化；也不是膝点监督、teacher或新增曲线拟合模型。不同LODO上下文的重复电池不得当独立样本。不得据此搜索时钟边界、改变组网或门槛。

这项描述与训练连续完成，不单独交付“分析完成等待下一轮”。除数值/权限/身份问题外，继续全部24次正式训练。

## 8. 机制作用量：训练后不要只看一个总分

首两步及每100个真实更新记录原BOTH各项、controller各输出行梯度、公共模型梯度、gamma/c_t/w分布及selected update。不得为了记录而进行额外优化更新。

每个新selected在标准source恢复时一次完整前缀编码，缓存该批次s、mu、lambda、anchor及clock raw，以相同缓存进行如下只读诊断：

1. 原模型时间推进。
2. 两个clock模型强制T=tau，保持该selected其他全部参数不变。
3. 同一clock模型替换为T=k*tau，其中k在原固定128个已知query坐标上最小二乘拟合T：k=sum(tau*T)/sum(tau^2)。只用模型预测时钟和已知query，不读取未来长度或标签；这是冻结读出诊断，不是正式部署模型或再训练控制。
4. 对RATE臂，记录三系数、各模式实际倍率及固定倍率恢复1的读出。

记录以下量并分开解释：

- 时钟参数、速度、T/tau、过渡落在已评分支持内的程度；
- 全固定网格的nonaffinity = ||T-k*tau||/max(||T||,1e-12)；
- 原未来128网格和合法评分支持下的变化量分开报告；无标签位置的变化不能当预测误差；
- 原SOH风险及冻结干预风险；它们不能替代重新训练的主比较；
- 确认gamma非零不等于非仿射作用已足够，过渡若不在有效支持范围内，时钟仍可能近似恒定缩放；
- 近远端、曲线水平与去均值残余误差分别保留；更平滑或更像sigmoid不自动算更好。

不增加目标域干预、target拟合knee、在线更新、路由或额外拟合。诊断只用source，不更改训练锁。

## 9. 统计与判定

唯一主比较：R(NC-RATE)-R(NC-COND) 的四域宏MAPE。关键次比较为GLOBAL−COND、PM16−COND，A-Q为竞争参考。按固定域内电池配对bootstrap10000次，seed20261107；同电池两个已拟合种子的风险先平均，所有臂共用抽样。主95%区间，次比较明确探索性。

保留每seed、每domain、MAPE/MAE/RMSE、电池等权、逐电池胜负、原六窗口、近远同电池交集和全部四种删一域敏感性。删域只是描述，不替换正式队列。不能把337块电池当674个独立样本；source重复上下文也不能当新增独立电池。区间不覆盖完整训练随机性、历史开发搜索或未知来源。

判定分三层，而不是一个晋级标签：

- **运算是否发生：**个体非线性时钟是否有实际作用量？
- **机制是否有相对增量：**COND是否超过同容量RATE和GLOBAL？
- **工作模型是否改善：**COND是否实际超过PM16和有竞争力的A-Q，代价是否集中于少数来源/时距？

无需“每块电池每个位置都赢”才承认正信号；也不能只选一个好seed，或者只超过比较差的控制就宣布新算法成立。

若COND只超过RATE却不超过PM16，报告局部机制线索、不替换基座。若GLOBAL相近或更好，不宣称电池个体条件化必要。若RATE已得到相同改善，不把收益归于非线性推进。若时钟数学性质成立而预测不改善，明确接受当前假设未获支持，不自动继续调范围和宽度。

## 10. 必需交付

公开/可分享：模型、controller、训练与评价脚本、JSON规格、数学测试、版本/初值/数据身份、RUN_REGISTRY、FIT_LEDGER、执行时序、聚合结果、近远端、机制作用量、文献边界、FINAL_RESEARCH_ANSWER和独立证据复核。

私有：数据、scaler细节、checkpoint、resume/optimizer/RNG、逐电池预测标签mask、学习clock与梯度数组。禁止把源数据、下载授权token、用户私有路径或权重发布到公开文件。

代码至少形成`scripts/normalized_clock_flow/`；结果与报告分别放`results/normalized_clock_flow_v1/`、`report/normalized_clock_flow_v1/`。命令入口和运行器字段由实际仓库接口实现，本包没有虚构一个可直接远程训练的工具。

最后的COMPLETE必须区分真实训练、恢复物化、工程失败尝试、诊断前向与新优化次数。报告执行失败的事实，不用最终任务成功掩盖尝试错误；修复发生在target开启后的，额外记录时间与未改科学配置证据。

## 11. 开始执行的指令

> 从指定基点建立新分支。保留原PM16池化结构，实现NC-RATE、NC-GLOBAL、NC-COND三个候选。先恢复公共未训练初值，做有限数学/GPU验收和一次source形态描述，然后连续完成24次新训练、选模封存、source作用量、统一target评分和研究报告。不是零训练分析；不等待后续授权才运行已登记单元。不重启已关闭分支，不改变VIQ-only任务或四域协议，也不根据target调gamma、过渡位置、宽度、模型或预算。

**当前交付只是可执行研究规格和已测试的独立参考模块，尚无本候选在真实电池上的任何精度结果。**
