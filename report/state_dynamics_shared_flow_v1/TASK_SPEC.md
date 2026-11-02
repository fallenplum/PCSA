# PCSA：状态—动力学联合编码与共享 Flow 完整验证方案 V1

## 0. 执行摘要与授权范围

工作名：**SD-Flow（State–Dynamics Coupled Flow）**。这是候选方法，不是已确认原创的算法名称。

固定研究任务：仅使用最早100条提供记录的V/I/Q及既有观测支持，预测后续SOH轨迹；不输入实测SOH、SOH100、温度、材料、额定容量、倍率、协议、来源ID或未来长度。主评价为HUST、RWTH、ISU_ILCC、MATR四个历史困难域LODO。每折source池仍为其余九来源。

待验证主张：**让用于解释前缀观测的状态传播算子与未来生成算子共享，而不是仅把一个编码向量交给独立的Flow，是否具有可重复的预测增量？**

本任务不是再启动一轮全库审计，也不是强行证明Mamba不可替代。保留EPO、Carry、QSR既有负结果，不自动恢复。仅局部实现测试后进入正式训练，按以下source-only规则连续完成获准阶段并交付报告。

### 基点和旧任务衔接

- 仓库：`fallenplum/PCSA`。
- 默认基点：`a492c08627033b9ba93e6f8a15930e69d4a844fc`。
- 建议新分支：`codex/state-dynamics-shared-flow-v1`。
- 代码参考：`scripts/signal_only_4lodo_epo/model.py`、`scripts/mamba_flow_fair_confirmation/`。
- 必须读取：`report/mamba_flow_fair_confirmation_v1/IMPLEMENTATION_CLARIFICATIONS.md`、`EXECUTION_PROTOCOL.md`、`FAIR_COMPARISON_LOCK.json`，以及现有输入/标签支持receipt。
- 本次远端分支检索未返回factorial命名分支；这不证明本地从未执行旧2×2任务。执行端先查本地ledger。**旧factorial尚未启动时，由本任务替代，不另加12次旧任务。**已经完成的结果保留为参考；只有完全同函数、同输入、同损失、同训练身份才可替代新单元。已经在运行的旧单元保留完整断点与成本，不抹除，不重复计数。
- 不修改旧分支、旧预测、旧聚合表。没有读取本地私有权重的对话侧不声称完成新实验。

### 训练预算

| 阶段 | 内容 | 新训练数 |
|---|---|---:|
| P0 | 合成代数/接口测试、既有工件身份检查 | 0 |
| P1 | 5个方法×4折×2种子=40个比较单元，其中原B0 seed42四单元可复用 | 正常36；复用确实不可用时最多40 |
| P2 | 2项角色消融、2项状态维度、2项多前缀训练对照，各4折seed42 | 条件式24 |
| P3 | 选定S*/对应U*/B0的第三seed12次；CP/BMF各补2seed共16次 | 条件式28 |
| 总计 | 不包括已经完成的历史训练 | 正常上限88；预授权复用失败重建后硬上限92 |

每条新正式轨迹最多4000次成功优化更新，因此正常上限352000、硬上限368000次成功更新。失败的实际计算、恢复物化和AMP跳过另行如实登记，不借失败无限重试。P2、P3只按预登记source规则触发；未触发不算失败，也不临时改为其他模块。没有GPU时交付代码、测试和精确阻塞，不虚构训练完成。

P1两个种子均为必执行，不能根据第一个种子是否好看决定是否跑第二个。P1无论方向如何，最终都必须交付明确的正/负结果。

## 1. 文献定位和创新边界

已检索并核对的最近邻原始工作：

1. Recurrent Kalman Networks，ICML2019：学习特征空间中的预测/观测更新。https://proceedings.mlr.press/v97/becker19a.html
2. Latent ODE / ODE-RNN，NeurIPS2019：观测时更新、观测间连续演化。https://proceedings.neurips.cc/paper/2019/hash/42a6845a557bef704ad8ac9cb4461d43-Abstract.html
3. Longhorn，ICLR2025：从在线优化目标推导SSM递推。https://proceedings.iclr.cc/paper_files/paper/2025/hash/ee0e45ff4de76cbfdf07015a7839f339-Abstract-Conference.html
4. KOSS：Kalman/innovation驱动选择性状态空间；含状态依赖选择与并行扫描的权衡。https://arxiv.org/html/2512.16723v1 ，期刊DOI入口 https://www.sciencedirect.com/science/article/pii/S002002552600352X
5. Li等，Applied Energy2025：早期特征预测经验容量轨迹参数并联合优化。https://doi.org/10.1016/j.apenergy.2025.125703
6. Mamba-2 / SSD，ICML2024：https://proceedings.mlr.press/v235/dao24a.html

已有工作已经包含观测器、共享动力学、端到端参数辨识和SSM。因此不能把“首次编码器+ODE”“首次Kalman门控”“首次从早期特征预测退化参数”写成本方法创新。

本轮检验的较窄命题是：在严格电化学前缀任务中，**具有同一坐标和同一参数的前缀观测推断—未来生成联动**，是否比同架构的非共享版本和已有pooled Flow更有效；是否在不同条件编码骨干上成立。它是候选学习约束，尚不是已证明的物理辨识或原创理论。

C-MU/C-AU是本项目的非共享神经观测器对照，不可伪称完整复现RKN/KOSS。论文阶段若要主张超过这些原方法，应另行给出其忠实同任务适配；本任务不借用这些名称包装自建简化版。

## 2. 不变的数据与评价合同

部署签名：`forward(raw, point_mask, query_records, cutoff=100)`。

- `raw`：`[B,100,2,150,3]`，按既有fold source-train scaler处理后的V/I/Q。
- `point_mask`：`[B,100,2,150]`。
- 仍是provided record坐标，不宣称已认证100个仪器物理循环。
- 继承现有上游相位mask含静态额定容量阈值的限制：网络不读取该数值，不宣称全上游处理链无元数据。
- 固定前缀、原目标值、投影后的合法容量mask、合法起点mask、真实电池名单、scaler及source/target身份。
- 预测不读取真实EOL；`query_records = rint(linspace(101,5000,128))`。
- 主评分继续将128个预测query线性插值至原合法dense支持；不新增标签，不补无观测尾段。
- 数据集名称仅用于划分与聚合，不进入模型，也不用来选不同预测器。
- 所有新增模型从初始化训练，不在其他折权重上继续；每折scaler仅用该折source-train。

| target | train电池 | val电池 | target电池 |
|---|---:|---:|---:|
| HUST | 480 | 52 | 44 |
| RWTH | 477 | 51 | 48 |
| ISU_ILCC | 392 | 42 | 142 |
| MATR | 427 | 46 | 103 |

source-val的191次出现来自56个不同提供ID，不能当191块独立样本。target337个条目是历史已曝光队列，不是新盲测。四域结果不代表十域均值，也不单独识别跨材料/温度效应。

尺度锁：所有模型返回encoded，`native = 0.8 + 0.2 * encoded`只在评分转换。禁止重复转换、native/encoded辅助损失混用、预测裁剪或按域平移。

## 3. 模型：两个角色，不是两种物理机理

公共局部编码器输出`e:[B,K,64]`；动力学条件通路输出`c:[B,16]`；观测器状态为`s:[B,r]`，默认`r=16`。

`d_enc=64`是沿用宽度，`d_cond=16`和`r=16`是预登记工程容量，不是电化学定理。P2检查r=8、64；不按target选r，也不将潜在维度称真实老化模式数。

### 3.1 公共局部前端

沿用B0严格VIQ前端，不使用路径签名/EPO：

1. 每相位150点分15个10点patch；30个VIQ值与10个mask值组成40维输入。
2. `Linear(40,64) -> GELU -> LayerNorm(64)`，原相位和patch位置编码。
3. 复用原循环内`StandardBlock(local=True)`，各臂同结构、同公共初始权重。
4. 相位合法token均值池化，两个64维向量+2个相位有效性+2个VIQ路径长度统计，经原`Linear(132,64)`得到`e_k`。
5. `e_k`在状态观测通路中不额外加入记录位置编码；动力学条件通路中加入原100位置编码。
6. 无效数据在投影/减法/平方之前`torch.where`屏蔽；NaN×0不视为屏蔽。

局部Mamba在M/A所有新臂中共同保留。因此A只代表**动力学条件通路的跨记录注意力替换**，不是全网无Mamba。

### 3.2 动力学条件通路

M版本：两层原`StandardBlock(local=False)`，d_model64、expand2、state16、headdim16、dropout0.1。

A版本：两层PreNorm因果注意力块，d_model64、4head、attention概率dropout0、残差dropout0.1、FFN64→88→64，GELU；两个LayerNorm；合法query只读取j≤k的合法记录，空行用零占位后再清零。按旧源码每块约28312参数，M约28216；以实际计数验证，不为追分改宽度。

两版本共同：最终LayerNorm64；有效均值和末有效token拼接128维；`Linear128→64,GELU,Linear64→16`生成c。全缺失时使用有限的零汇聚后映射，不产生NaN。

动力学生成器：`Linear16→32,GELU,Linear32→(2r)`；输出raw_lambda和raw_mu。

- `lambda=softplus(raw_lambda)+1e-4`。
- `mu=tanh(raw_mu)`。
- 固定初始化：lambda初值按r个对数均匀位置覆盖[0.3,30]，单位为每1000条记录；最后一层lambda权重为0，bias使用softplus逆；mu最后层权重N(0,1e-3)、bias0。
- 这不是由物理常数推得的速率区间，也不是训练时对lambda裁剪；后续自由学习，所有臂规则相同。

定义

`Phi(delta,s;lambda,mu) = exp(-lambda*delta)*s + (-expm1(-lambda*delta))*mu`。

这是对角仿射ODE `ds/dtau=-lambda*(s-mu)` 的解析解。无显式矩阵求逆。时间单位为记录偏移/1000，不是秒。

### 3.3 状态观测通路

观测映射：`m_k=tanh(Linear64→r(e_k))`。

支持量：`rho_k = mean(point_mask[k], over 2 phases and 150 points)`，只是可见比例，不是噪声方差概率。

修正率网络：拼接`[e_k,c,rho_charge,rho_discharge]`共82维；`Linear82→32,GELU,Linear32→r`，`kappa=softplus(raw_kappa)+1e-4`。最后层权重N(0,1e-3)，bias对应kappa≈10。

每条记录`delta=0.001`，包括显式缺失槽；第0条状态固定`s_0=0`，第1条之前同样先走一次delta。不压缩缺失记录的时间坐标。

`g_k = -expm1(-kappa_k * rho_k * delta)`。

不使用默认sigmoid≈0.5的快速覆盖：在delta=.001时，这会使每次观测校正远强于历史先验传播，可能在结构上弱化共享Flow。当前rate形式是预先固定的设计选择，不在看到成绩后重标定；是否真正被使用必须测量。

逐记录更新：

```
s_prior = Phi(delta, s_previous, theta_history)
s_post  = s_prior + g_k * (m_k - s_prior)
```

完全缺失记录rho=0，g=0，只进行先验演化。这与旧B0的缺失identity更新不同，属于新模型的结构；同一共享/非共享对照保持此规则相同。

条件c由整个允许前缀1:K计算，再做观测器扫描，因此是**给定完整前缀的离线状态推断**，不是声称k<K的状态仅使用1:k。任何K较小的训练/诊断必须截断所有输入通路到K，不能借K之后的信息算c。

### 3.4 共享与非共享

S（Shared）：同一个生成器对象G(c)提供历史和未来的lambda、mu。禁止copy后detach、每次只同步数值、周期性拷贝权重冒充共享。两个路径梯度必须累加到同一Parameter。

U（Untied）：分别G_H(c)和G_F(c)；结构一致，初始化数值逐位相同，但训练时独立。历史使用G_H，未来使用G_F。

除这一约束之外，S/U共同前端、条件编码器、m网络、g网络、起点头、读出、初始化、batch次序、损失和预算一致。

U多一个生成器的活跃参数；默认r16约1600参数。不能称完全等参数消融，也不添加死参数凑数。共享函数类是非共享的受约束子类，检验的正是这种跨阶段参数约束的价值。

### 3.5 学习起点与未来读出

`s_K`是最后一条已知记录后的后验状态。

- `anchor = MLP([s_K,c])`：`(r+16)→32→1`，GELU；默认PyTorch线性初始化，无真实SOH输入。
- `D(s)`：`r→64→1`，GELU，最终bias=False，最终权重N(0,0.01)，避免所有未来梯度在初始化被零头挡住。
- `s_n=Phi((n-K)/1000,s_K;theta_future)`。
- `pred_encoded(n)=anchor + D(s_n)-D(s_K)`。

主候选D不读取n、tau、log tau、lambda、mu或c；未来变化必须经s_n。anchor仅为与未来时间无关的可学习标量。

这消除了显式时间/参数到输出的直接旁路，不等于证明隐藏状态就是物理状态。模型仍可用隐状态编码其他预测信息。

同一c固定时Flow满足组合性质；重算不同K的c后，不要求后验状态与旧先验完全相同。增加观测导致修正是正常现象。

### 3.6 主要计算图伪代码

```python
# 输入先截断；末端之后所有原值不可影响任何一条分支。
e, valid, rho = local_encode(mask_to_cutoff(raw, point_mask, K))
c = condition_encoder(e[:, :K], valid[:, :K])
theta_h = generator_history(c)
theta_f = theta_h if shared else generator_future(c)
m = observation_map(e[:, :K])
kappa = update_rate(e[:, :K], c, rho[:, :K])
s = zeros(batch, r)
for k in range(K):
    prior = flow(s, 0.001, theta_h)
    gain = -expm1(-kappa[:, k] * rho[:, k, None] * 0.001)
    s = prior + gain * (m[:, k] - prior)
a = anchor_head(cat(s, c))
future = flow(s[:, None], (query_records - K)/1000., theta_f)
y = a[:, None] + decoder(future) - decoder(s)[:, None]
```

不得在未来query循环中读取真实VIQ；不得根据目标实际寿命截断传入网络的query列表。

## 4. 数学依据与可证明边界

### 4.1 给定二次目标的最优校正

给定逐维0<g<1，令R=1、P=g/(1-g)。最小化

`0.5 ||s-s_prior||^2_(P^-1) + 0.5 ||s-m||^2_(R^-1)`

得到`s_post=(1-g)*s_prior+g*m`。当前gate对应`P=expm1(kappa*rho*delta)`；实现不必计算可能溢出的P，直接用稳定gate。g=0或1取相应极限。

这只说明给定正权重的二次目标有上述解，**不证明P/R是真实协方差，也不宣称真实电池的最优Kalman滤波**。

### 4.2 条件收缩与有界性

固定同一c、m、g和输入，两个先验初始状态的差：

`Delta s_k=(1-g_k)*exp(-lambda_H*delta)*Delta s_(k-1)`。

所以对应条件递推不扩张；因为mu,m在[-1,1]、s0=0、更新为凸组合，所有s保持在[-1,1]^r。

这个界不覆盖改变输入同时改变c/lambda/g的跨域扰动，更不等价于SOH误差界、SOH单调性或物理健康状态识别。

### 4.3 仿射scan

`alpha=(1-g)*exp(-lambda_H*delta)`，
`beta=(1-g)*(1-exp(-lambda_H*delta))*mu_H + g*m`。

`s_k=alpha_k*s_(k-1)+beta_k`，仿射组合满足结合律。

当前alpha/beta由整个允许前缀与当前token预计算，不依赖待算s_previous，因此可扫描。首版使用透明的100步循环并验证scan等价，不为速度额外开发新kernel；局部/条件Mamba仍可能用仓库dense SSD，不宣称整网线性硬件加速。

### 4.4 预测误差的角色分解

只在假定真实参考系统与拟合系统处于同一收缩类、同一状态坐标、读出L-Lipschitz且向量场偏差有界时，状态误差界可分为初态项`exp(-alpha*t)*eps_s`与动力学项`(1-exp(-alpha*t))*eps_f/alpha`。

对本模型的起点差分读出，输出误差还包含初态在减项中的影响，约束形式为

`eps_anchor + L*(1+exp(-alpha*t))*eps_s + L*(1-exp(-alpha*t))*eps_f/alpha + eps_readout`。

它说明为何需要区分状态估计与动力学误差；不证明真实电池服从该模型，不提供跨域性能改善定理。

## 5. P1：必须完成的主实验

| ID | 方法 | 条件编码骨干 | 历史/未来动力学 | r | seed |
|---|---|---|---|---:|---|
| C0 | 旧B0-FAIR pooled Mamba+Flow | 原Mamba | 旧独立末端Flow | 原64 | 42复用、3407新增 |
| C-MU | 观测器+非共享Flow | Mamba | G_H和G_F独立 | 16 | 42、3407 |
| C-MS | 观测器+共享Flow | Mamba | 同一G | 16 | 42、3407 |
| C-AU | 观测器+非共享Flow | Attention | G_H和G_F独立 | 16 | 42、3407 |
| C-AS | 观测器+共享Flow | Attention | 同一G | 16 | 42、3407 |

所有方法跑四折。C0与新方法的差异是整个候选结构，不作单层因果解释；C-MS/C-MU、C-AS/C-AU才是直接共享作用比较。

**主要机制对比**：

`Delta_M = R(C-MU)-R(C-MS)`；`Delta_A = R(C-AU)-R(C-AS)`。

`Interaction = Delta_M-Delta_A`只衡量共享作用是否随条件编码骨干变化。正interaction不能单独证明Mamba更强：同时报告四个绝对风险、C-MS对C-AS以及它们对C0。

C0 seed42只复用四个完全同合同B0-FAIR；不根据新模型再选旧checkpoint。无法复用时已预授权最多补4次C0，从头、同seed；记录具体身份原因，不以轻微浮点不同盲目重跑。没有不等价旧权重混入主表。

两个种子都完成之前不提前读取新target结果，也不能只补“更有希望”的臂。

## 6. P1后的source-only自动选择与继续条件

本条件是资源决策规则，不是统计显著性或成功概率。

对M与A分别计算：同一backbone S对U的source等域、等context、种子平均结果。

进入P2要求：

1. 四context平均MAPE相对改善≥2%，native MAE平均下降≥0.0005。
2. 两个种子各自的context平均MAPE与MAE改善均为正。
3. seed平均后至少3/4 context的MAPE改善为正，无context相对MAPE恶化超过5%。
4. 同电池近端/远端MAE的汇总恶化均不超过5%；空窗口不记零。
5. S的source全程宏MAE不高于C0两个种子对应平均，宏MAPE不高于C0。否则仅报告“共享相对弱控制有效但方法无竞争力”，不再自动扩展。
6. 没有部署泄漏、输出尺度错误或共享梯度接线缺陷。

两种backbone都过时，用source宏MAE较低的S确定S*，差≤1e-5时比较source宏MAPE，仍相同时选注册参数更少者；再平局选M。只按该固定规则选择，不能看target。对应非共享方法记U*。

若均不过：完成P1统一评分与负结果报告，P2/P3标NOT_TRIGGERED；不返回EPO、不扩状态数、不更改lambda范围、不追加种子搜索。

若仅Attention过，也正常继续；结果不能被写成Mamba专属贡献。

## 7. P2：固定的角色、维度和额外监督验证

仅对source选定S*及U*，seed42、四折。核心r16不因为敏感性实验成绩改变。

| ID | 相对S*或U*的唯一主要变化 | 新fit数 | 回答的问题 |
|---|---|---:|---|
| A-GLOBAL | lambda/mu为source训练共享可学习全局向量；不再由c生成 | 4 | 电池相关动力学参数是否有增量？ |
| A-FIXEDGAIN | kappa为全局可学习r维向量，仍乘同rho和delta | 4 | 观测内容条件化修正是否有增量？ |
| D-R8 | S*状态维度改8，编码器与c宽度不变 | 4 | 默认r16是否过度参数化？ |
| D-R64 | S*状态维度改64，编码器与c宽度不变 | 4 | 更高状态阶数是否必要？ |
| T-MULTI-S | S*增加合法早期cutoff训练 | 4 | 同一候选能否利用多起点训练？ |
| T-MULTI-U | U*增加完全相同的多起点训练 | 4 | 共享作用能否与额外监督分开？ |

GLOBAL不把整个c分支置零：c仍用于gain和anchor，只有动力学改全局。FIXEDGAIN只移除内容条件化，缺失支持规则不变。减少的活跃参数如实报告，不伪称等容量。两消融是候选内部计算角色检验，不声称物理机制因果发现。

维度8/64仅作敏感性，不按target选择新的r或替代主r16结果；同时报告容量、时间、有效状态敏感度秩。

### 多起点训练的严格信息边界

主矩阵P1全部只用K=100，先排除“增加监督才涨点”。P2多起点每次仍保留K100主损失，并另加一个K_aux∈{40,60,80}，按成功update索引固定轮换：

`L_multi = L_K100 + 0.25 * L_Kaux`。

两项内仍future/anchor各权重1。辅助未来query继续使用原101–5000的128个位置，不新增可用标签；起点标签为旧目标第K_aux条、只在已投影capacity支持合法时监督。这部分新增的历史起点标签使用必须披露，非多起点方法没有该训练信息。

从进入前端之前，将记录>K_aux的raw和mask完全屏蔽；所有局部编码、条件c、lambda/mu、观测器、anchor均重新基于1:K_aux计算。不能先算c_100再使用较短s_K。全局scaler仍为原source-train统计，不对每个cutoff重拟合，也不读取target统计。

不强制“短前缀Flow推演状态=长前缀重新观测后的后验状态”；后者有新证据，合理修正不应被惩罚。主评分仍K100；其他cutoff只为预登记辅助评价，不能替换K100主结果。

额外前向和输入呈现量单列；相同4000更新不代表相同FLOPs。多起点不能通过给S更多观察而不给U来制造协同。

## 8. P3：第三种子与成熟方法确认

只有P1主机制/可用性规则已通过、P2未发现使主结论失效的实现问题，才启动。P2不是搜索器：r与主候选始终不改，多前缀胜出也不取代主K100版本。

- C0、S*、U*分别补seed2024、四折：12个fit。这样所选主机制有42/3407/2024三种子；另一骨干仍是双种子，不能将交互写成三种子结论。
- CPTransformer-VIQ-FAIR与BatteryMFormer-VIQ-FAIR分别补3407和2024、四折：16个fit；seed42复用旧FAIR。
- CP/BMF沿用其FAIR适配、方法自有优化设置和辅助目标，公共future/anchor encoded尺度、batch32与4000更新上限不变。它们不是本轮共享作用的结构控制；是同部署信息下端到端强对照。
- 不重训历史六模型完整十折；其余四模型结果作为不同合同历史参考，不冒充严格VIQ下新结果。获得候选正证据之后，论文声称覆盖更多方法需另立预算，不能在此偷偷追加。

P3是否改善不再引发自动救援。第三种子或强对照反例必须保留。

## 9. 训练、损失和选模锁

除CP/BMF确认沿用其FAIR自有设置外，所有新核心/消融臂和C0使用：

- FP32，AdamW，lr3e-4，weight_decay0.01，无scheduler，梯度裁剪1。
- 有效batch32；microbatch由合成显存测试决定。所有公共损失用完整有效batch的合法支持分母累积，不能平均微批均值。
- 同seed、同fold、同epoch的电池顺序相同。公共模块初始化由稳定的名字派生seed，构造不改变其他模块随机流。
- 上限4000成功update，验证每100成功update。update1500验证后清空patience计数，此后10次无改善停止；best可来自update100起，不抹掉早期最好点。
- 选checkpoint使用继承的source-validation全未来点加权native MAPE；主报告用电池/域宏指标，两者不得混称。
- 改善容差继承1e-12，平局保留更早候选。无输出裁剪、后验bias修正、寿命归一时间或domain router。

主损失：

`L = sum(mask_query * (pred_encoded-y_encoded)^2)/count(mask_query)
   + sum(mask_anchor * (a_encoded-y100_encoded)^2)/count(mask_anchor)`。

先清洗无支持值，再减法平方；无合法anchor时该项是可微零，不删除电池。预测目标未来可以作为source监督，但绝不进入部署编码器。

不增加单调、latent equality、对比、域分类、MINE、谱正则、Kalman似然或不确定性校准loss。理论优化解释并不授权新增未登记目标。

## 10. 不新增优化的机制诊断

主要诊断在source-validation进行；全部source选择与扩展决定封存后才对历史target作描述性复算。

1. **共享真实接线**：历史与未来调用同一Parameter；相同数值点上，S的共享生成器梯度等于U的历史/未来两份生成器梯度之和（限定其他权重/随机操作相同的合成测试）。
2. **状态时间依赖**：冻结模型把未来Phi换成恒等，保持anchor与D不变。主候选输出应退化为anchor常数；比较输出变化和风险，不把固定移除当作重新训练消融。
3. **历史动力学贡献**：仅在历史阶段把Phi改identity，未来保持正常；只作冻结依赖诊断，不能用此target结果决定新网络。
4. **真实数值作用量**：记录`||s_prior-s_previous||`、`||g*(m-s_prior)||`、lambda/kappa分布、mean/quantile gate、各窗口状态变化。报告有效细胞数；token不是独立样本。
5. **参数个体性**：在source-validation同来源内预固定置换theta，分别做(a)固定sK只换未来theta，(b)同theta同时重算历史和未来。两个结果分开；第一项可能产生不相容状态，均不称物理因果实验。
6. **状态阶数**：对固定模型取未来残差关于sK的Jacobian，保持theta、c和anchor独立项固定；对相同source支持的query记录奇异值与参与率`(sum sigma²)^2/sum sigma⁴`。它是预测敏感度秩，不是真实电化学阶数。默认每个source来源最多2块由ID哈希预选，不按误差挑样本。
7. **局部缺测**：K100内预固定随机10%完整记录失效及40–59整段失效，保留第100条、坐标与标签；raw和mask都一致屏蔽。只模拟输入不可见性，不声称改变真实倍率或温度。所有模型同一失效掩码。先source，后target只报告。
8. **Query一致性**：批量/逐个query预测相同；固定参数下Phi组合关系成立。主评分仍原128-query插值，不能选择更好直接dense预测取代主表。

每项推理/梯度调用记录成本，禁止将其算成训练seed或独立电池样本。不通过可视化相似度给状态命名LLI/LAM。

## 11. 评价、统计和结果门槛

### 主报告

- 固定四域等权逐电池MAPE及native MAE；RMSE为逐电池RMSE再域平均。
- 每域、每seed、所有context；电池等权为敏感性，不改主指标。
- 近端101–200、中端201–500、远端501–1000、全剩余支持；同时做近远端共同电池交集。
- 合法点数、支持电池数、每query source支持；不删监督稀疏尾部制造成功。
- 改善电池数和最差域风险；四次删一域敏感性并列，不按结果删域。
- 相同函数的多seed风险平均，不将seed输出平均偷偷变成集成模型。
- 时间/显存/参数分活跃与注册、样本呈现量、成功/尝试更新、预算到限和恢复事件。

### 统计

target区间：在固定四域内重采样电池，保持方法和seed配对，再域等权；10000次bootstrap，固定bootstrap seed。先平均同电池seed风险，不将重复seed当新电池。四个域本身不构成任意未来来源的代表性抽样，区间只条件于当前队列和训练方案。

source区间若报告，必须按56个不同ID聚类，同一ID的各context/seed出现一起重采样；不能对191次出现做独立bootstrap。小来源空样本的处理规则先固定，无法可靠计算则不报告区间，不伪造精度。

两个主要机制对比Delta_M/Delta_A同时报告，若要作确认性声明采用每项97.5%区间以控制这两个对比的家族覆盖；交互与其他消融95%区间标探索性。历史target已多次曝光，即使区间不跨零也不称新盲测。

### 最终科学判据（不用于事后改实验）

1. **共享机制受支持**：S对同backbone U在多seed、至少3/4域改善，四域相对MAPE下降≥2%、native MAE下降≥0.0005，且不出现>5%的域/同电池窗口系统恶化；区间与个体覆盖并列。阈值是研究投入标准，不是自然定律。
2. **方法有实际竞争力**：S还需超过C0及成熟同信息强对照，而不只是击败自己的U；若仅共享有效但整体不强，明确区分。
3. **Mamba特有结论**：除M内部共享收益，还要同读出C-MS对C-AS稳定有利；仅交互为正不够。如果A也一样有效，应定位为通用联动机制。
4. **角色成立**：GLOBAL/FIXEDGAIN的重新训练对照与冻结诊断支持相应作用。消融不变就不能宣称该支路必要；可保留简化候选为未来工作，但本轮不自动重训新的最终组合。
5. **额外监督不是主因**：多起点S/U都获得同样source标签访问；没有这个对照不能将新增监督收益归为共享机制。
6. **不能靠权重掩盖风险**：固定域等权仍主指标，但电池等权反转和删域反转必须写明。不按dataset名称挑模型。

## 12. P0有限验收清单

全部为合成数据/既有身份核验；不新增真实电池debug训练，不从target试模型。

- 四折manifest、scaler、input cache、label/mask及query与FAIR相同。
- C0复用的模型/初始化/训练身份一致，合法sample输出等价；仅必要检查，不重做全数据审计。
- K以后数据任意改变、增加SOH/metadata字段，不影响部署输出；K_aux重新算c与theta。
- Shared/Untied初始化前向一致（两生成器数值克隆），共享梯度等于非共享两路梯度之和。
- g、rho、lambda的合法性，缺失rho=0只传播；全缺失输出有限。
- 固定theta的Phi半群、解析解、batch query一致性。
- 状态有界测试及串行递推/仿射组合输出和梯度一致。
- 非零初始化读出下，真实的lambda变化和观察变化会影响输出，避免零头伪测试。
- 不给D独立时间/c/theta快捷通路；检查实际forward参数签名。
- 编码/native等价、NaN先mask、公共loss分母、微批累积可加性。
- 所有活跃参数梯度可达，Untied的两生成器都获得梯度；不要求每一步每个参数数值都非零。
- 参数数、d=64/r=16/c=16分开记录，G1/G2等旧组内协议不混入四LODO。

正确性测试失败才修局部bug；不得依据真实预测好坏改初始化、gate幅度或lambda范围。

## 13. 工件、复现与交付

建议目录：

```
scripts/state_dynamics_shared_flow/
    model.py   train.py   evaluate.py   diagnostics.py   registry.py
    stage_driver.py
configs/state_dynamics_shared_flow_v1.json
tests/test_state_dynamics_shared_flow.py
report/state_dynamics_shared_flow_v1/
results/state_dynamics_shared_flow_v1/
```

必须输出：

- EXPERIMENT_LOCK.json：冻结输入、代码、权重初值、方法矩阵、参数、预算、规则。
- RUN_REGISTRY.json：每一单元身份、old复用/新增、阶段条件、预算。
- ARCHITECTURE_AND_PRIOR_ART.md：逐层映射、近邻方法差异与理论限制。
- TRAINING_LEDGER：成功更新/AMP尝试、验证、early stop、实际预算到限、计算量。
- SOURCE_SELECTIONS_SEALED.json：完整source结果、S*选择、P2/P3触发依据；不得只存PASS字符串。
- COMPLETE.json与独立复算记录：从保存预测重算评分，复核原始计数，不用同一聚合函数自证。
- PRIMARY_RESULTS、PER_DOMAIN、PER_SEED、INTERACTION、NEAR_FAR_SAME_CELL、STATE_ROLE_DIAGNOSTICS、CAPACITY_SENSITIVITY、MULTICUTOFF_CONTROLS。
- FINAL_RESEARCH_DECISION.md：分别回答“共享是否有效”“角色是否成立”“是否依赖Mamba”“是否超过强预测器”“在哪些域失败”“当前能写的创新边界”。

原始数据、逐电池标签/预测/权重继续本地私有保存；推送代码、配置、聚合、哈希和报告。不能把生成报告当作已跑实验，也不能把读取到的摘要当独立训练复算。

执行过程中持久化checkpoint、优化器、RNG、batch/update游标，避免Windows中断后重复已提交更新。当前授权仅研究规划；将本任务交给Codex后由其实际执行，不暗示本对话已连接GPU启动。

## 14. 优势、风险和结束条件

优势：直接检验两个功能通路和跨阶段共享；以同结构Untied排除普通双分支增容解释；两个条件骨干不预设Mamba不可替换；把64维编码宽度与动力学阶数分开；主矩阵不加入额外历史监督，后续额外监督有匹配对照。

风险：对角自治Flow可能不适合真实阶段转换；前缀100条不足以辨识长期参数；全前缀条件化是离线推断而非在线因果状态；lambda/mu和状态坐标非物理唯一；门控/共享收益可能只是正则化；数据历史曝光和4域样本限制仍存在。固定负结果不代表所有神经观测器无用。

若P1不支持共享，关闭这一个设计，不自动上新骨干/更多时间尺度/更复杂ODE。若共享成立但Mamba不独优，按通用状态—动力学联动研究；若只在Mamba成立，也先给出交互、角色和第二seed证据，不将名字当机制。若平均改善而域风险仍反转，保留为受限证据，不再通过换权重追求胜利。

本任务的完成标准是得到可复核的判定，不是无论如何造出正结果。理论验收、实现正确、预测增益、原创性是四个不同条件。

## 15. 可直接发给Codex的指令

从上述PCSA基点创建独立分支，执行本文件。固定严格VIQ-only、四域LODO和encoded公共目标。先完成有限合成验收，再连续完成P1全部双种子主实验；只按source规则自动进入P2/P3，直到本轮结果报告完整。不在实现或准备完成时停下来等用户再次授权。未启动旧factorial由本计划替代；已有结果按严格身份条件复用。无权扩大硬预算、引入元数据、复活EPO/Carry/QSR、按target换维度/模型/域或变更评价加权。完整保留正负结果与运行成本并推送新分支。
