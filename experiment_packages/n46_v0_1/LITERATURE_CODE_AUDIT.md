# 本轮文献精读与代码核对

**日期：2026-10-17。以下“已读”指本轮支持方案的核心方法、相关附录与指定源码，不表示复现了论文全部结果，也不表示穷尽了该主题的全部文献。**

公开论文通过网页/PDF文本及必要截图读取；官方源码通过GitHub连接器读取。容器下载尝试因网络解析失败，没有把失败下载记录当作已获取的论文副本。本包不保存第三方全文。

## 1. 阅读与取舍总表

| 工作 | 已核对内容 | 对N46的具体影响 |
|---|---|---|
| Function Encoders, ICML2025 | §3 LS系数与训练，Appendix E残差方法；官方compute_representation/predict | **直接算法来源与最接近对照**；均值＋残差、解析适配已有，不能首创化 |
| DynaInfer, NeurIPS2025 | 环境推断/模型学习交替；ei.py实际train/infer分支 | 从合法历史预测误差而非输入外观中识别上下文；不照搬离散环境枚举 |
| NCF, ICLR2025 | context Taylor自调制、训练与适配区别、官方JVP示例 | 共享/个体函数参数化背景；v0.1不叠加ODE/JVP |
| UniCA, ICLR2026 | tokenizer/encoder/predictor分界、past/future融合；官方forward | 确认条件的可用性与接入位置；不引入未来工况或新基础模型 |
| ALPaCA, 2018 | Bayesian线性末层、先验和解析更新的假设 | 阻止将ridge矩阵当作无条件校准后验；重要历史先例 |
| LANP, RESS2025，方法核对2024预印本 | §3推断、prefix context采样与电池案例 | “个体化电池轨迹”已有；前缀不可区分的未来不能靠命名latent解决 |

## 2. Function Encoders：最直接的来源，也最需要承认重叠

正式来源：
- https://proceedings.mlr.press/v267/ingebrand25a.html
- https://arxiv.org/html/2501.18373v2
- https://arxiv.org/pdf/2501.18373

已核对官方实现：
`tyler-ingebrand/FunctionEncoder/FunctionEncoder/Model/FunctionEncoder.py`

Git blob：`3fab84441253def894524e5a7e231913486c53cd`。读取ref为main，blob标识是文件内容身份，**不是commit SHA**。

关键实现对应：
- `compute_representation`：basis→Gram→ridge系数；含average_function时，在no_grad内从例子标签减去mean。
- `predict`：在query处计算basis并与个体系数线性组合，再加mean。
- 当前核对代码使用显式`gram_reg.inverse()`；N46改用Cholesky solve，属于数值实现选择，不是理论新算法。
- `compute_representation(..., lambd=1e-3)` 与构造器 `regularization_parameter` 不同：前者用于系数ridge，后者涉及basis训练正则。不能混为一个超参数。
- Appendix E已经明确提出共享平均函数、残差空间、c=0回退。因此这些不是N46创新。

**迁移变化：** 将函数输入明确为“合法截断的历史状态＋时距”，用其在前缀内已发生的预测误差识别系数；以原轨迹任务训练短响应到长预测的映射；额外检验锚点观测拓扑的GLS。原论文近似定理不证明早期电池前缀能识别后期退化，也不保证跨数据域分布变化下成立。

**直接控制：** P_IID以及独立的FE-ANCHOR。没有这两类控制，即使超过SADT也不足以区别“普通FE迁移”与拟议增量。

## 3. DynaInfer：预测响应与上下文识别

正式来源：
- https://proceedings.neurips.cc/paper_files/paper/2025/hash/f00649987484cba88e5a3699249df65c-Abstract-Conference.html
- https://proceedings.neurips.cc/paper_files/paper/2025/file/f00649987484cba88e5a3699249df65c-Paper-Conference.pdf

官方实现：`shixuanliu-andy/DynaInfer/ei.py`。
Git blob：`22974be69fb34281b9d15945454997350deaa48f`。

`EIModule.train`的普通路径逐环境运行预测，计算轨迹MSE并argmin；`infer`先切到`test_ei_timestep`，再评价各环境。注释中的连续softmax优化不能误当作当前活动路径。Oracle、随机分配和CoDA有不同分支，应分别看。

**迁移变化：** N46不提供环境真值，不枚举dataset身份，不以测试future计算分配。使用同电池前50/75圈的真实预测回合，观察前100圈内的结果，然后解析估计连续函数坐标。

**不迁移部分：** 原动力学网络、离散环境数、特定环境分类及原适配流程。不声称N46复现DynaInfer整套算法。

## 4. NCF：为何不直接把JVP移植进本模型

来源：
- https://arxiv.org/html/2405.02154v6 （2025-09-29版本）
- https://openreview.net/forum?id=8vzMLo8LDN （本轮页面出现浏览器挑战；不声称从该页取得全文）

官方PyTorch示例：`ddrous/ncflow-torch/examples/lotka/main.py`。
Git blob：`6836e3542f350e4f2e8dbf1bc7ee170ecc33336b`。

该示例state/context分别经64维MLP，再拼接共享MLP。`SelfModulatedVectorField`用JVP实现context的一、二阶展开。loss同时计算了context项，但该示例实际返回 `loss_val=term1`，不能把被注释的正则宣称已启用。正文的meta-training与adaptation不同；后者冻结共享权重、优化新context，关闭训练时的跨context Taylor扩展。

**取舍理由：** N46的输出对c是仿射的，在固定Φ下，一阶Taylor已经精确等于原函数，再加一套JVP不增加这个函数族。要完整迁移NCF，需要改成非线性context/动力学模型，既增加计算又引入新假设；不与本轮最小检验混做。

因此NCF是问题和参数化背景，不把它列成N46已经实现的模块。其物理可辨识性结论也不自动适用于未测到全部内部状态的电池数据。

## 5. UniCA：信息接口比“加入cross-attention”重要

正式来源：
- https://proceedings.iclr.cc/paper_files/paper/2026/hash/0b5eb45a22ff33956c043dd271f244ea-Abstract-Conference.html
- https://proceedings.iclr.cc/paper_files/paper/2026/file/0b5eb45a22ff33956c043dd271f244ea-Paper-Conference.pdf

官方实现：`hanlu-nju/UniCA/models/adapter/unica/module.py`。
Git blob：`2b272f784fa1b3ac4910170e31d64ace587a4453`。

核对构造和forward：基础模型冻结；协变量通过独立投影/变量选择与tokenizer对齐；past的pre/post位置，以及future self-attention融合是显式配置。`get_future_fused_token`拼接past/future并取回past部分。不能因为同一接口存在future特征，就假定PCSA拥有这些特征。

**本轮取舍：** 只保留“合法条件与目标编码分开核对”的设计原则，不导入新TSFM、不用未来工况，不新增covariate attention。冻结基础权重只限制参数变化，不等于最终预测必然不劣。

## 6. ALPaCA：解析个体更新不是新概念

来源：https://arxiv.org/pdf/1807.08912

核对§3–4的线性高斯末层推断、共享神经特征与学习先验。其解析posterior在指定的likelihood/prior模型下成立。N46只用ridge点估计和工作R，不学习/验证完整概率模型，所以不输出“校准过的95%个体置信区间”。

本轮读取方法正文和公式，未逐行审计ALPaCA官方实现，也没有完成其原始基准复现。把这一阅读层级与前四项源码核对分开。

## 7. LANP：直接领域先例与不可辨识边界

来源：
- https://seokhyun-chung.github.io/ （作者记录2025年RESS接收，发表题名为Real-time Adaptation for Time-series Signal Prediction using Label-aware Neural Processes）
- https://arxiv.org/pdf/2403.16377 （本轮可读取的是2024-03-25 v1预印本，题名含Condition Monitoring；不与最终排版逐字等同）

核对§3：条件神经过程利用context及可能缺失的类别标签，前缀式context采样避免把全曲线随机上下文直接冒充在线外推；其电池案例用于容量轨迹与资格类别预测。

**对本方案的限制：** 个体化电池轨迹预测和前缀context本身已有研究。某些后期差异在早期没有可见信号，附加类别信息能够改变任务条件；N46没有这种额外标签，不能承诺把不可观测的差异识别出来。也不能将dataset名称伪装成资格/机理标签。

本轮核对方法及案例文字，不复制其数值、图表或宣称独立复现，未取得其最终期刊排版全文进行比对。

## 8. 与PCSA旧实现的区别

| 旧路线 | 本轮避免的重复 | 新检验的限定差异 |
|---|---|---|
| HyperLowRankExtrapolation | prefix摘要→路由专家→latent残差，不能改名再提 | 系数必须解释合法历史预测响应，而非自由router输出 |
| N13/N22趋势或history-horizon field | 不能只给MLP加趋势再说个性化 | C_RESP直接检验普通响应特征是否足够 |
| N6未来形状/PCA因子 | 不能把低秩未来表示自身当新颖性 | 测试电池系数只用≤100观测响应，不用future形状标签推断 |
| N45检索混合 | 不重复source future bank、key近邻或错误value混合 | 没有测试时bank，每电池独立解析运算 |
| N40/N41异质decoder | 不再靠双分支较大容量叙述协同 | 主干不变，参数活动数量近似匹配，必要特异性对照明确 |
| M0–M8 | 不把换Mamba当贡献 | 首轮不改history backbone |

核对的私有代码：
- `src/models/hyper_degradation_batterymformer/model.py`，blob `fe349fe9e33b9f48e4666e31b50ac2612aa20726`。
- `src/models/n1_history_query/model.py`，blob `29f2c39a7a482e36041b2095b0b24cdc11710094`。
- `scripts/n35_common.py`，blob `de90a19d0e626db3eb8e70970ac3140d4f09b3b8`。
- `scripts/run_n1_candidate_screen.py`，blob `765211cf3e465e9f42780348c3aad58b4dd66df0`。
- `scripts/run_n32_local_cycle_attribution.py`，blob `c97feeaa715527a0fb2d946a44015f506764b951`。

## 9. 新颖性与有效性分开验收

就目前阅读，最容易被质疑的是“N46只是在Function Encoder上加入一个工作GLS”。这是实质风险，不能靠命名解决。只有正确响应对应、GLS相对IID、矩阵推断相对普通响应MLP都有独立收益，且能够通过跨域/跨种子/强模型验证，才有理由进一步凝练方法贡献。

若仅P_IID或普通C_RESP表现好，应保留响应有用的观察，但不要继续声称GLS机制成立。若前缀拟合变好而未来不改善，则短—长迁移假设没有证据，不能以支持集重建误差代替未来主指标。

本轮没有搜索到完全相同实现，不等于已证明原创。正式投稿前仍需补做系统性nearest-prior检索和完整NP/FE/适配方法比较；本文已提供可执行首轮，不为避免不确定性而暂停验证，也不提前写SOTA或录用结论。
