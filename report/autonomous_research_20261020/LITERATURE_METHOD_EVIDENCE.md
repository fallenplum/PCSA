# 方法文献精读与迁移边界

核查日期：2026-10-20。下列四篇均有已核实的正式顶会记录。已读原文方法及所列官方核心代码，未运行论文仓库、未复现其 benchmark。GitHub链接为核查时main/master页面，未固定commit或归档源码SHA，因此只能说明已读路径和当时实现，不能称版本锁定的严格复现。每篇概括控制在约200英文词等量内；公式用本文记号表达，不是原文引语。它们提供可检验的方法依据，不证明本项目已有新颖机制。

## 1. FITS：直接函数参考

**Xu、Zeng、Xu，ICLR 2024**，*FITS: Modeling Time Series with 10k Parameters*。

- [正式论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/701251e1db4a2e4dd2ef23f5265d5936-Paper-Conference.pdf)；[官方模型](https://github.com/VEWOXIC/FITS/blob/main/models/FITS.py)；[训练与选模](https://github.com/VEWOXIC/FITS/blob/main/exp/exp_main_F.py)。
- 已读：方法3.1–3.3；模型完整前向；runner的train/validation/test路径。实例归一后保留低频，复线性映射、补零与irFFT生成历史加未来，再恢复尺度。前向只接收历史，频域“插值”不等于利用未来标签的时域插值。
- 核心：`output = mean + scale * length_ratio * irFFT(pad(W_complex * retained_rFFT))`。
- 默认训练可同时监督历史重建与未来，官方循环每epoch还打印test loss，早停使用validation。本项目只迁移核心、固定8频率、仅future masked MSE和source-validation MAE选模，不搬入test监控；名称为FITS-core adaptation。
- 价值是检验简单平滑函数是否足够，不是提出新的频域机制。频率结构不能担保未观察膝点、未来协议或100→5000超长外推有效。

## 2. TimeBridge：相对匹配和绝对值传递分开

**Liu等，ICML 2025**，*TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting*。

- [正式记录](https://proceedings.mlr.press/v267/liu25cb.html)；[原文方法](https://arxiv.org/html/2410.04442v3)；[官方attention](https://github.com/Hank0626/TimeBridge/blob/main/layers/Transformer_EncDec.py)；[模型](https://github.com/Hank0626/TimeBridge/blob/main/model/TimeBridge.py)。
- 已读：3.1–3.5；PatchEmbed、IntAttention、PatchSampling、CointAttention、预测前向及forecast runner。
- 核心：`P' = P − moving_average(P)`；`attention(Q=P', K=P', V=P)`。随后降采样、跨变量attention。预测从历史产生，未向模型提供未来真值。
- 官方IntAttention对PeriodNorm使用no_grad；当前代码对嵌入token末维做移动均值，不能直称在物理循环轴上差分。V保留原水平，启发的是信息路径划分，不是“差分必优”。
- 电池V/I/Q的存储坐标、异质测量协议与论文跨变量协整假设并不等价。未经检验，不能将存储区间叫作真实SOC、将attention权重叫作已识别协整强度，也不能由此再堆叠reference attention。

## 3. Zero-Shot Transfer of Neural ODEs：局部适配不保证远期可迁移

**Ingebrand、Thorpe、Topcu，NeurIPS 2024**，*Zero-Shot Transfer of Neural ODEs*。

- [正式论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/7ce9df1d14adc2806df18c8e168d7ef9-Paper-Conference.pdf)；[递推代码](https://github.com/tyler-ingebrand/NeuralODEFunctionEncoder/blob/master/src/Predictors/FE_NeuralODE.py)；[评估](https://github.com/tyler-ingebrand/NeuralODEFunctionEncoder/blob/master/src/evaluate_predictors.py)。
- 已读：2–3、限制、Appendix B/C/F；FE_NeuralODE、Residuals、evaluate_predictors。以已观察状态转移与神经ODE基函数内积估计个体系数，再组合局部转移递推；默认RK4，另有平均动力学残差版本。
- 简写：`c_k ≈ mean <observed_increment, basis_increment_k>`；`next_state = state + sum_k c_k * basis_increment_k`。
- 官方长预测逐步接收未来action，适配支持从同测试环境多条轨迹随机抽样，非单条序列前缀。它在原任务中合法，但不符合本项目未知未来工况的预算。论文也承认支持覆盖与离开已训练状态区域的风险。
- 与N46的主要差别是状态转移及递推对象，不是将GLS换成ODE名称。早期支持误差下降仍不能担保未来收益，函数编码理论也不是当前电池外推保证。

## 4. DCL：系统识别不能冒充无未来信息的模式预测

**González Laiz、Schmidt、Schneider，ICLR 2025**，*Self-supervised contrastive learning performs non-linear system identification*。

- [正式论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/9ba53f77e348bce55aedffa16d344824-Paper-Conference.pdf)；[solver](https://github.com/dynamical-inference/dcl/blob/main/dcl/solver/contrastive_solver.py)；[模式选择](https://github.com/dynamical-inference/dcl/blob/main/dcl/models/dynamics/switching_dynamics.py)。
- 已读：2–4、Theorem1、Appendix F/H/J/M；criterion、solver、SLDS与switching路径。利用`−||dynamics(encoder(current))−encoder(next)||²`的对比分数联合学习表征和转移。
- 识别理论要求可逆转移、可注入观测、指定噪声与充分样本/优化，潜态仍有仿射坐标不确定性。不能据此把网络维度命名为LLI/LAM。
- 官方SLDS评估把下一状态embedding传给MSESwitchingModel，再按各mode的真实下一状态误差选模式。这是允许相邻观测的识别路径，不能照搬为只看前缀的未来膝点路由。普通线性动力学路径没有这一特定问题，不能据此否定整个DCL。
- 可迁移的是严格区分状态识别、事后模式推断和未来预测的验收标准，当前不登记DCL电池候选。

## 与旧PCSA方法的关系

|既有工作|本轮必须保留的差别|
|---|---|
|N5/N5R/N5P|低维可表示、历史系数可预测、严格前缀远期可迁移是不同证据；最初N5为INVALID_PROTOCOL，不能合并写成功。|
|N6|已比较寿命、8维形状及首未来水平分解，四折两正两负；再次命名level/shape不是新方案。|
|SAED0|自参考没有胜过同容量global reference；物理因子及operator阶段未执行，不能伪造已验证或已否定。|
|N43|简单容量/SOH历史参考必须保留；前缀更短并未自动产生曲线/OT稳定跨域增量。|
|N45|前缀检索未来残差已有支持、错配、均值控制；换成attention memory不自动改变迁移假设。|
|N46|辅助训练已解释主要增益；支持拟合下降没有产生相应独立未来收益，不重启FE/GLS adapter主张。|
|近期reference readout|条件attention相对普通池化的必要性未获充分支持；其主要MSE收益对应全未来平均偏差，不能写成稳定形状改进。|

旧N36及相关结果属于旧L合同；本轮C-v1/source-only资格试验不与其直接排名，也不能解释旧L收益。C代理与实验室SOH不混称。模块本身来自顶会不等于领域迁移具有新颖性。

## 检索深度、失败与决策

OpenReview直接PDF遇验证页后改读正式ICLR论文集；DCL的arXiv新版HTML失败后使用正式38页PDF核对。部分GitHub目录/API及NeuralODE快速版本链接未成功读取，因此不声称审完全部分支或运行链路。Time-SSM未核实顶会接收及官方实现，不列作顶会证据；未用未经核实的2026名称充当创新依据。

当前只把FITS核心列为固定的直接函数参考，不正式立项新ODE、协整或attention组合。下一机制须先超越同信息容量历史函数，并说明可观测前缀为何支持所预测的未来；最小反证需覆盖直接函数、共享动力学与个体条件的必要差别，不能只与弱主干比较。

**优势：**实际核对训练/推理边界及关键源码，排除以识别、插值或已知控制冒充本任务外推。**风险：**未运行官方仓库，参考机制在电池上的有效性仍需匹配实验；本轮强基线不能证明RAW无增量。**置信度：**论文身份及已读路径为高，当前电池迁移与机制新颖性为低、待验证。
