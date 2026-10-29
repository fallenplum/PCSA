# QSR 方法、先例与研究主张边界

日期与文献截断：2026-10-29。本文为本轮训练前的方法说明及定向先例核实，不是结果报告。唯一候选是任务书规定的 Query-Selective Readout（QSR）；不依据新 test 选择结构、超参数或新增臂。

## 研究问题及旧证据

本轮检验的是：在同一前 100 条 provided records 的 VIQ、SOH、mask 与自身 SOH100 锚点条件下，末层 Mamba2 状态中原固定 C100 不可见的方向，能否通过合法查询时间条件的读出提供预测增量。它不是“动态 C 是否首次提出”，也不是电化学状态辨识实验。

保留 [V2 最终结论](../mamba_flow_v2/FINAL_MECHANISM_SYNTHESIS.md)：旧 Flow 的通用预测头收益得到有限支持，Carry/Bypass 未建立真实状态延续的稳定独立价值；V2 MATR P3 因 source-validation gate 未获授权，新增 MATR 训练为 0。本轮是针对固定 C 接口的可证伪新实验，不倒改该结论。

沿用 [V2 支持审计](../mamba_flow_v2/SOURCE_SUPPORT_VS_FAILURE.md)，不重跑旧 P0：MATR 原 128 个 query 中 72 个 source 无监督节点，但原 test 实际评分点均处于 source dense 观测支持与最近受训 query 覆盖内，超出最大受训 query 的原评分点为 0。因此不能把“72 个无监督节点”直接作为旧 MATR 失败的已证原因。新旧 all/B_joint 与近中远人口的区别仍须报告。

## 输入、模块与三臂

| 层位 | 本轮固定内容 | 解释边界 |
| --- | --- | --- |
| 观测前端 | 复用 V2 VIQ 局部编码、SOH、跨记录 Mamba2、mask、pooling | 不更改观测阶段 Δ/B/C、卷积、门控或缺失 slot 内部递推语义 |
| 真实状态 | 最后跨记录层实际 S100[8,16,16]、C100[16]、A_log[8]、z[64] | 真实 SSD 缓存不等于唯一可识别的物理退化状态 |
| 状态 driver | 原 rank-1 P(z)、Sinf(z)、正 Lambda(z) | 自由正校准与 A_log 的乘积不识别物理时间常数 |
| 查询读向量 | Cq=C100+0.25‖C100‖(v U1⊥+v² U2⊥)，v=τ/(1+τ)，τ=(query−100)/1000 | 新增两个固定时间 basis；不读取未来实测 VIQ、SOH、寿命或未来有效长度 |
| U 生成 | Linear([z,M],256)，每 head 两个 16 维方向；A 的 M 槽内部置零 | B 仅在此处使用预测时已知 plan metadata；V2 其他路径仍按 A |
| 预测 | 三基底收缩、复用 tied out_proj128→64、原 g 及单次自身锚定 | 无新独立绝对 RAW 分支、无 clipping、无损失/标签更换 |

ISU 的 M2 槽使新 Linear 为 66→256，新增注册参数 17,152，注册总参数 170,768。A 保留同参数图，但 metadata 输入列在前向中不活跃，不能宣称与 B 有效信息或有效容量完全相同。实际注册/梯度与初值 hash 以正式工程验收和执行锁为准。

FULL 使用 P+S100；PROJECTED 使用 P+Sparallel；BYPASS 使用 P。三者的模块、参数数量与初值相同，差别在显式状态接口。PROJECTED 保留每个 head/channel 的 S100·C100；BYPASS 仍保留完整观测 SSM 递推及其 z/C100，不能称为“无 Mamba”。

FULL_CFIX 仅对选中 FULL 权重将额外读向量恰置零，新增训练为 0。它在统一选择与封存后描述 source-validation/test 敏感性，不参与准入，不等同于独立训练的固定 C 对照；该干预使 U 的有效自由度失活。

严格投影、零 C 退化、同权重等价与最多 384 项的直接状态可观测上界，见 [数学证明](OBSERVABILITY_AND_EQUIVALENCE.md)。部署采用三个基底的预收缩，不为每个 query 展开完整 2048 项状态。

## 定向先例对照

以下只核对与本问题有关的原论文及官方实现，不宣称穷尽 2024—2026 文献。链接、核查范围及 UNKNOWN 字段另存 [来源清单](../../results/mamba_query_observability_20261029/PRIOR_ART_SOURCES.json)。

| 先例 | 已核实的方法/信息边界 | 本轮实质区别及仍需比较之处 |
| --- | --- | --- |
| Mamba2 / SSD，ICML 2024 | 官方实现由当前 token 的 xBC 切分出 B、C，逐 token 动态 C 已是原生结构；官方 step 读出实际缓存 S·C。见 [论文](https://proceedings.mlr.press/v235/dao24a.html)、[源码](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py) | QSR 不发明动态 C；它只在没有未来实测 token 时，从固定前缀生成受限查询读向量，并匹配检验 C100 正交接口 |
| RC-Mamba，Frontiers in Artificial Intelligence，2026-09-23 | 金融概率多步预测；HMM 后验参与 Δ/B/C 生成，末后验经 Markov 转移支持未来状态条件，无需未来宏观实测；另含已知日历与身份输入。见 [原文 §3.1、§3.2.4、§3.3.4](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1903497/full) | 这是未来条件化 C 的直接先例；QSR 不引入 HMM、不修改观测递推，仅测试低维正交查询接口。认证作者代码 UNKNOWN，不能宣称不存在 |
| PhyMamba，2026-08-28 预印本 | 两阶段 aging 特征条件化第二 Mamba 的 Δ；滚动 100 条历史→固定多步预测，cell-wise split。见 [原文 §III—IV](https://arxiv.org/html/2608.27978v1) | 不是固定最早 100 条→全部未来的本合同；本轮不使用其物理特征命名或 Δ 修改。作者代码与已确认会议接收均 UNKNOWN |
| Mamba-3，ICLR 2026 | 从离散化、复数状态和 MIMO 改进状态追踪。见 [论文](https://arxiv.org/html/2603.15569v1) | QSR 仍为 Mamba2 实数、每 head 标量指数算子；两个 U 方向不等于 Mamba-3 MIMO，不迁移其精度或效率结论 |
| Latent ODE，NeurIPS 2019 | 观测编码到隐初态，再以 ODE 支持非均匀时刻重建/预测。见 [论文](https://arxiv.org/html/1907.03907v1)、[作者代码](https://github.com/YuliaRubanova/latent_ode) | “初态→连续时间未来”已有先例；本轮是显式仿射流与受限查询读出，不是通用 Neural ODE，也无物理辨识保证 |
| BatteryMFormer，KDD 2026 | 双视图编码、aging-condition query/attention、退化模式记忆。见 [原文](https://arxiv.org/html/2605.27044v1)、[官方代码](https://github.com/Ruifeng-Tan/BatteryMFormer) | 条件查询与早期轨迹预测已有电池领域先例；本轮没有在统一 V1.1/A 预算重新训练该方法，不能声称已优于它 |
| Li 等，Applied Energy 2025，125703 | 早期特征端到端估计经验容量衰减函数参数；作者档案含 Ah-throughput 轨迹坐标。见 [作者代码](https://github.com/tingkai-li/empirical_early_prediction)、[出版社记录](https://www.sciencedirect.com/science/article/pii/S0306261925004337) | 函数参数预测已有直接基线；不能将未来 Ah-throughput 无条件当作本轮已知 record 坐标，不能凭网络较新而略去同信息简单函数/Ridge 比较 |

RC-Mamba 的准确书目信息为 Waleed Soliman、Zhiyuan Chen、Colin Johnson、Sabrina Wong，DOI 10.3389/frai.2026.1903497，Frontiers in Artificial Intelligence 9:1903497。本文只借其作为先例，不将该文的金融实验证据迁移为电池有效性证明。

## 检索的真实范围

本轮采用精确标题/DOI/作者与代码关键词的有限定向检索，直接读出版社、arXiv、官方 proceedings 及作者仓库。正常访问 Google 搜索 URL「RC-Mamba 1903497 github」返回工具不可访问；未读取 Google/Google Scholar 结果页，未绕过验证。其他网页检索与原始站点访问成功，不能将其冒称为完成 Google 检索。

对 RC-Mamba，标题、作者、日期、任务和动态 C 已核实，未发现认证作者代码链接；UNKNOWN 表示本次有限检索不能确认。官方 Mamba2 在线 main 可核动态 C，但它不是本轮冻结实现的版本身份；本轮可复现身份由本地冻结源码及执行锁承担。继承上一轮 prior-art 报告，不重跑大范围文献矩阵。

## 优势、风险与证据等级

优势是额外状态接口有明确零假设、严格可观测分量控制、同参数初始化和 source-validation-only 条件预算；负结果也能关闭具体结构假设。

风险包括：独立训练的编码器/读出共同适配；欧氏正交依赖学习到的坐标；同一已暴露 G1/G2 反复开发；ISU/MATR 支持与条件差异；小样本下更大读出优化不稳；暂态正交接口未必对应主要远期误差。不得预先选择其中任何一项为结果的唯一根因。

| 可写结论 | 所需证据及当前地位 |
| --- | --- |
| 代码访问了额外 C100 正交方向 | 数学等式与真实梯度/数值验收；属工程问题，不是精度结果 |
| 该接口提供稳定预测增量 | 必须看 FULL 对 PROJECTED/BYPASS 的完整训练、源验证和统一评分，当前方法说明不预判 |
| Mamba 特有且值得下一阶段 | 还须超过最强同信息 pooled Mamba、GRU、RAW/S Ridge，保留 all/B_joint、近远端、域/种子反例及条件复验 |
| 新颖电化学机制或独立泛化 | 本轮不具备该证据；动态 C/连续状态/条件查询的基础思想均已有先例 |

书目身份与动态 C 先例判断的置信度为**高**；“QSR 是否有效、是否有足够方法新颖性”的状态为**待实验与更完整相关方法比较**。本轮若不满足任务书主要判据，应关闭该架构假设；不得事后追加 basis、谱、损失、seed、G3 或联合微调救援。
