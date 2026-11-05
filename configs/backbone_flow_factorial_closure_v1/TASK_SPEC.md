# 补齐跨记录骨干 × 未来预测头的最后一格

**状态：拟议接续任务，尚未执行。登记日期：2026-11-05。**

仓库 `fallenplum/PCSA`。从 `b0ea97380183c8a6b0ca50b7fbdd12317d50bd3e` 建立独立分支 `codex/backbone-flow-factorial-closure-v1`。
本文件与同名配套JSON一起冻结。只新增8次PA16-QUERY训练，复用24个已完成单元，形成32单元矩阵；不重做已有模型，不改变任务，不自动增加结构或权重搜索。

## 0. 证据与目的

最新PM16对共享Query的比较完成8次新增训练。两个目标种子和两个source种子的宏指标方向均有利于Flow：目标四域MAPE为9.160728%对9.943346%，native MAE为0.085486674对0.092307073。总体信号支持保留该具体结构化预测头，不意味着所有电池、所有时距改善。RWTH贡献约76.89%的宏MAPE胜幅；MATR全程及远端、ISU部分共同窗口存在明确反例。

已完成的共同未来端四臂试验是“观测器/池化 × Mamba/Attention”，不是本轮“Flow/Query × Mamba/Attention”。当前正好有三个合法单元族：M-F、M-Q、A-F，缺A-Q。不重复那一轮四臂训练，不把旧观测器交互当作本轮预测头交互。

唯一新增研究问题：**同信息、同池化状态接口和同BOTH训练条件下，Flow相对共享时间Query的收益是否依赖跨记录条件编码器？**

文献背景：Neural Flows（NeurIPS 2021）已有直接建模ODE解映射的思想；Mamba-2/SSD（ICML 2024）建立SSM与特定注意力的结构联系；N-BEATS（ICLR 2020）已有结构化预测函数/基展开。它们不证明本项目中某个骨干与Flow必然协同。本轮是贡献归因，不宣称新的算法或首次使用Flow。

## 1. 固定合同与明确不做的事

- 部署输入为前100条provided records的VIQ和point_mask。源SOH只作训练标签，不把真实SOH100、材料、温度、倍率、协议、dataset ID或未来长度输入模型。
- 四个outer target仍为HUST、RWTH、ISU_ILCC、MATR，每折source仍为其余九来源。原身份名单、scaler、合法future/anchor支持不变。
- 原128个101–5000整数query、dense插值、原native转换 `0.8+0.2*encoded` 全部不变。记录索引不冒称已经认证的物理循环数。
- 既有静态额定容量阈值参与上游phase mask的限制继续披露；不得将部署网络的VIQ-only扩写为全加工链完全无元数据。
- 仅seeds3407/2024。四目标已开发曝光；新封存和新增随机种子不恢复盲测身份。
- 保留原点权encoded MSE和BOTH多前缀训练，不采用BAL、COORD、硬共享、观测器、EPO、Carry、QSR、域路由或生成式Flow Matching。
- 不扫描状态维度、query隐藏宽度、时间特征、额外loss或第三个seed。不选择目标域上更好的旧/新平台工件拼表。

## 2. 矩阵、复用身份与唯一预算

|简称|公共池化状态|跨记录条件骨干|未来头|操作|
|---|---|---|---|---|
|M-F|r16|Mamba2|原指数Flow|复用8个Linux PM16|
|M-Q|r16|Mamba2|已完成50→22→1共享Query|复用最新PM16-QUERY 8个|
|A-F|r16|因果Attention|原指数Flow|复用8个Linux PA16|
|A-Q|r16|因果Attention|完全同定义的共享Query|新增8个PA16-QUERY|

新增8次、每次最多4000次成功更新，合计最多32000次；核心评价32个。已完成模型不用重新初始化或训练。

复用：
- M-F与A-F来自 `6e08b59ff1d58267c68c5c781343dd33de604a53` / `results/common_flow_linux_confirmation_v1` 的固定身份，或当前基点里经同一SHA绑定的等价引用。
- M-Q来自当前基点的 `results/pm16_flow_vs_query_v1`。
- 复用selected、初始化证明、scaler、query、支持及输出定义，不只复制报告小数。必要权重不可恢复时明确列缺口，不擅自超预算补训或猜测结果。

四臂都保留同一个循环内局部Mamba前端。这里是跨记录条件骨干比较，不是全网Mamba与全网无Mamba比较。

## 3. 新臂的准确构造

以 `scripts/common_flow_state_encoder_factorial/model.py` 的 `build('PA16', seed, require_canonical=True)` 创建**认证未训练**PA16，不从selected微调。

沿用模块：`frontend/local/cycle_projection/condition_blocks/condition_norm/condition_pool/state_projection/generator_f/anchor_head` 以及全部公共buffer。

沿用状态接口：

\[
s_K,c_K,\lambda_K,\mu_K\in\mathbb R^{16},\quad
\lambda_K=\operatorname{softplus}(r_K)+10^{-4},\quad \mu_K=\tanh(m_K).
\]

沿用学习起点 `anchor_head([s_K,c_K])`。池化状态映射和未来参数生成器均保持活跃，不添加observer，也不修改Attention层。

可以复用 `scripts/pm16_flow_vs_query/model.py:SharedTimeQuery` 的数学实现，将认证的PA16容器传入；新增builder放在新目录，避免改动已有训练源码身份。当前Query类采纳传入公共模块，不需要重新训练或重新构造这些公共张量。

只替换decoder：

\[
u(\tau)=[s_K,\mu_K,\log(1+\lambda_K),\tau,\log(1+\tau)]\in\mathbb R^{50},
\quad\tau=(n-K)/1000,
\]
\[
\hat y_Q(n)=\hat a_K+q_\psi(u(\tau))-q_\psi(u(0)).
\]

`q = Linear(50,22,bias=True) -> GELU -> Linear(22,1,bias=False)`。头参数1144；原Flow读出1152，新A-Q总参数必须等于实际认证PA16总参数减8，不硬套M版本的总数。

query头初始化标签严格沿用 `pm16_shared_query_50_22_v1`，最后层Normal(0,0.01)。同seed的新A-Q与已完成M-Q的**未训练query头**应同张量；不能复制训练后query头。优先恢复其认证未训练张量；若由原isolated CPU seed重建，必须在固定环境按原算法生成并保留初值身份，不用selected推测原初值。

A-Q公共初值与同seed认证PA16逐位相同。注意：公共初值一致并不意味着两个预测头在训练过程中得到相同的编码器权重，未来loss会共同影响编码器。

Flow参照：
\[
s_F(\tau)=\mu+e^{-\lambda\tau}\odot(s_K-\mu),\quad
\hat y_F(n)=\hat a_K+D(s_F(\tau))-D(s_K).
\]

不把普通Query说成不连续或不共享时间参数。比较是两种结构化函数类及其端到端优化的总效应；近等参数不保证等表达能力、等FLOPs或等优化难度。

## 4. 训练与环境

严格沿用最新head对照的 `B0-FAIR` 训练合同：AdamW(lr=3e-4, wd=0.01, betas=(0.9,0.999), eps=1e-8)，FP32，effective batch32，microbatch8，clip1，无scheduler，原dropout。每100成功更新验证，1500前不累计后段patience，随后10次未改善停止，上限4000。source选模仍是K100完整轨迹native点加权MAPE，不更换为宏指标或最差域准则。

\[
\mathcal L=\mathcal L^{F}_{100}+\mathcal L^{A}_{100}
+0.25(\mathcal L^{F}_K+\mathcal L^{A}_K),\quad K=40,60,80\text{按原成功update轮换}.
\]

主辅独立随机前向、完整effective batch合法分母、梯度累积、shuffle顺序与原代码一致。辅助前缀不能看K之后的VIQ；实际query、标签索引不移动，不提供实际寿命。

只使用已认证Linux/RTX A6000/Python3.11.9/Torch2.9.1+cu128/CUDA12.8环境类，不安排Windows训练或跨平台续训。记录实际驱动、cuDNN、TF32/SDPA设置；不将环境类一致声称为所有历史kernel逐位相同。每张物理卡至多一个本轮训练worker，避免无关资源争抢。使用已有耐久checkpoint流程，不重构基础设施。

全部8个source selected封存，完成source侧复用身份核验及下节固定诊断后，再统一评价新target。全部8个单元按登记计划执行，不根据中途target、首个seed或首个fold结果缩减/扩展。

## 5. 有限验收

只针对新增builder与Query复用接口验收，不重新审计整库：

1. A-F/A-Q的公共未训练张量和buffer相同；A-Q/M-Q同seed query初值相同；所有1144头参数及保留生成器路径有合法梯度。
2. r16、condition16、头输入50维、宽22、总参数差−8正确；无闲置或detach模块。
3. cutoff=40/60/80/100后不可见位置的NaN/大值不会影响输出，合法输入非有限则明确失败。
4. n=K输出精确为本次预测anchor；query重排只重排输出，分批/整批按原容差一致。
5. 输出只在评分时转native，原128query/插值/mask不改。
6. 原M-F、M-Q、A-F的selected及历史报告不改写；不从已训练头初始化A-Q。
7. 数值接口测试不进行真实训练数据试训或合成optimizer更新，不拿验收跑数选择架构。

## 6. 随任务完成的有界source时间尺度诊断（0次优化更新）

目的：为后续可能的模型设计提供实际参数作用量，而不是从远端误差反推“指数一定饱和”。该诊断不门控本轮训练、不产生新超参数。

只用16个固定M-F/A-F selected，source-validation，K100，原128query。每个selected只完成一次按原microbatch的有界遍历。禁止读取target来决定诊断位置或新阈值，禁止oracle拟合。

保存各fold/seed的聚合：
- 学到的lambda分位数和 `1000/lambda` 的特征记录尺度。它们不是物理时间或退化机制数。
- 实际source合法query上 `exp(-lambda*tau)` 分布；`<0.01` 仅为预登记描述阈值，不作为剪枝/学习门控。
- 固定s、mu、anchor时，预测对lambda的偏导敏感度：
\[
\frac{\partial\hat y}{\partial\lambda_j}
= -\tau e^{-\lambda_j\tau}(s_j-\mu_j)\,\partial_jD(s_F(\tau)).
\]
  这是局部计算图偏导，不是网络参数总梯度、因果辨识或真实参数误差。若记录native敏感度需乘0.2，单位必须列明。
- 近/中/远/尾段的聚合预测变化率和误差描述，并给实际电池/点支持。空窗口N/A，不以输出平滑等同正确。

理论上固定lambda>0时state趋于mu；不能据此断言当前501–1000窗口已经饱和，也不能称此模型不能出现非线性拐点。非线性D可以改变曲线形状。只有实际source诊断支持时才将时间尺度问题列为候选动机；不据此自动改rate范围、增加分支或新loss。

若旧selected无法恢复，这个单元诊断标NA并说明；不得为了补诊断新增训练。它不阻断能够合法完成的主对照。

## 7. 评价、主比较与统计解释

记四个风险为R_MF、R_MQ、R_AF、R_AQ。统一重新聚合相同电池、同种子的风险，不能将已四舍五入的宏表相减作为统计检验。

\[
G_M=R_{MQ}-R_{MF},\quad G_A=R_{AQ}-R_{AF},\quad I=G_M-G_A.
\]

新登记的两项主MAPE比较为G_A与I，各报告97.5%条件配对区间，固定四域内按电池配对重采样10000次，seed20261105。同一bootstrap抽样同时用于四臂，先平均同电池seed风险。两项名义95%家族控制只针对固定队列和指定比较，不补偿此前全部研发搜索。

G_M原95%结果作为历史已知证据单列；完整矩阵中重算核对。MAE、RMSE、骨干效应 `R_AF−R_MF` 和 `R_AQ−R_MQ`、窗口、计时为探索性。报告两seed各自I和风险、每域I及绝对风险。

主指标仍为四目标域等权逐电池MAPE，辅以native MAE/RMSE、电池等权、胜负数量、最差域、完整删一域敏感性、近远同电池交集（预计288，按原mask核对）及主全程337块。source191次context出现不当作191独立电池（历史仅56个提供ID）。不进行source191次独立bootstrap。

I>0仅表示在本矩阵中Flow的增量随编码器改变，不能把一个很弱的A-Q/M-Q对照导致的大I包装成协同成功。需同时看：M-F是否优于A-F、source方向、两seed方向、四域和近远端代价。区间跨零不等于证明无交互或严格等价。两seed没有新增独立测试电池。

## 8. 预先写明的研究出口

- 两骨干下Flow均获益且I不明确：保留通用结构化Flow作为预测头，不追求“Mamba不可替代”的叙事。
- M下增量更大且I、绝对风险、source与两个seed有一致支持：保留条件依赖线索，下一阶段才研究编码状态与预测时间尺度的匹配；不声称现有实验已构成新算法。
- Attention下也有更大Flow收益：如实承认，不能为了保住Mamba名称忽略它。
- I仅由单个来源或较差控制支撑：报告范围，不修改折名单、部署路由或宽度。
- Flow总体好但source时间尺度诊断不支持饱和：不以MATR远端错误为理由直接设计“抗饱和”模块。

本轮完成后关闭这套四格基线的缺口，不自动回到另一轮骨干、头宽度、loss或种子搜索。随后任何新结构必须明确其最近邻文献、要解决的source证据、数学接口及可反证对照。既有PM16正结果不因某项专属性主张不成立而撤销。

## 9. 交付、成本与保护

交付EXPERIMENT_LOCK、复用与初值身份、8条训练台账、32单元统一主表、每seed/每域/同电池窗口、PA_HEAD_EFFECT、四臂INTERACTION、SOURCE_FLOW_TIMESCALES、计算成本、最终研究判断。

不提交RAW、标签、逐电池完整预测、权重、token或服务器敏感路径；按现有方式存入授权私有工件并发布脱敏哈希。原报告和负结果保留。没有执行诊断的项目标NA，不用0替代。

共享GPU墙时不冒充独占速度，近参数数不冒充相同FLOPs。按次记录梯度跳过和恢复物化成本，不把恢复当新随机初始化。

**直接连续完成：有限接口验收 → 8次source训练 → 固定source诊断及封存 → 统一目标评价 → 最终研究结论。没有执行新训练时必须明确说尚未执行。**

## 10. 原始文献与仓库证据

- 当前结果与实现：`report/pm16_flow_vs_query_v1/FINAL_EVIDENCE_REVIEW.md`、`results/pm16_flow_vs_query_v1/PRIMARY_RESULTS.csv`、`scripts/pm16_flow_vs_query/model.py`，固定基点见文首。
- A-F/M-F：`results/common_flow_linux_confirmation_v1/PRIMARY_RESULTS.csv`，固定Linux参照commit为`6e08b59ff1d58267c68c5c781343dd33de604a53`。
- Neural Flows: Efficient Alternative to Neural ODEs，NeurIPS 2021： https://proceedings.neurips.cc/paper/2021/hash/b21f9f98829dea9a48fd8aaddc1f159d-Abstract.html
- Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality，ICML 2024： https://proceedings.mlr.press/v235/dao24a.html
- N-BEATS: Neural basis expansion analysis for interpretable time series forecasting，ICLR 2020： https://arxiv.org/html/1905.10437v4
