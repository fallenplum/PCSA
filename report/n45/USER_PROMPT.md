# N45：文献驱动的 Forecast-Space Retrieval Memory 验证（Codex 执行 Prompt）

你是一名严格执行预注册实验的深度学习研究员。基于 PCSA 分支 `codex/n44-mechanism-followup` 开展 N45；不可覆盖 N1–N44 原始结果。**先完成真正的检索证据验证，只有通过 Gate A 才训练新的网络。**目标是检验：将 BatteryMFormer 的 MDPM“学习槽→小幅 latent 融合”替换为 RAFT 启发的“源训练集 Key–Future-Value 检索→预测空间融合”，是否能在完整 SOH 轨迹跨域任务下获得可归因的独立收益。**不是声称提出 RAFT、对比学习或梯度手术新算法。**

## 1. 文献与起点

必须阅读并核查原文/官方代码，并在报告中记录论文的实际机制、迁移差异及新颖性边界：
- BatteryMFormer，KDD 2026：https://arxiv.org/abs/2605.27044；https://github.com/Ruifeng-Tan/BatteryMFormer；核对 `models/BatteryMFormer.py` 的 MDPM、Future Trajectory Encoder、Alignment、Gated Fusion。
- RAFT，ICML 2025：https://proceedings.mlr.press/v267/han25d.html；https://github.com/archon159/RAFT；核对 `layers/Retrieval.py` 的 key/value 检索、Pearson、top-m、训练时防自检索、未来片段融合。
- RKD，CVPR 2019：https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html，属于备选表征对齐，不提前实现。
- VICReg，ICLR 2022：https://openreview.net/pdf?id=xm6YD62D1Ub，用于理解表示塌缩，不将少数 Memory Slots 的高使用率等同于表示塌缩。
- PCGrad，NeurIPS 2020：https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html；CAGrad，NeurIPS 2021：https://proceedings.neurips.cc/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html。特别审计 N44M：recovery–alignment 负余弦主要发生于 Teacher，prediction–alignment 在预测 Encoder 上并非稳定负向，因此**不得不加区分地对全部参数套 PCGrad/CAGrad**。

N44M 已有证据：Stanford_2 M0=4.5145% vs SOH-MLP=2.9665%，M0 的未来 SOH 系统性低估；同权重关闭 MDPM 仅变化 +0.00241pp；Top1 常集中1–2槽，gated memory/direct 范数比约2.4%–4.6%；Teacher rec–align 共享梯度余弦为负；SourceNorm/采样坐标不等于真实 SOC。它们是需要解释的现象，不是已证实的根因。

## 2. 冻结协议与严防泄漏

沿用 N44-BMF：Li-ion 576 batteries、K=100、前100圈 V/I/Q 与合法 SOH、SOH100 锚定、原 real-SOH MAPE、4个既有 source-internal tasks（ISU_ILCC、MATR、Stanford_2、Tongji）、seed2024，source-validation 选模型；无权限使用 outer 目标域的任何标签/未来信息做模型选择。数据集身份不可作为预测输入；所有标准化与 Key/Value Bank 都要按**各 task 的 source-train**独立构造。禁止将 source-validation / inner-holdout / outer-test 的未来标签、未来掩码、寿命/EOL 作为检索数据。训练查询不得检索自身、同物理电池重复文件、或者等价重复样本；保存查询及候选 ID 审计回执。

**特别处理长度不同的未来 SOH：** 对每个 source-train 电池 `j` 存储未来 `Y_j(t)`、合法 mask `m_j(t)`、观察锚点 `SOH_j(100)`；仅在 `m_j(t)=1` 位置使用真实标签，不得在 EOL 后做填零、持平、推断 EOL 或插值造标签；有效参考不足时回退到无 Memory 主模型。所有出图、每个 horizon 统计保留支持数，避免 survival/coverage 偏差。

## 3. Gate A：先做不训练新预测网络的 RAFT-style 检索验证

建立 source-only Key–Value Memory：`key_j = history(SOH_1:100)`（保留终点 SOH、变化率/形态；用 source-train 拟合标准化），`value_j(t) = Y_j(t)-SOH_j(100)`；候选 Top-m=5，初始使用固定可审计的组合相似度（SOH水平/变化幅度/形状）和固定 softmax 温度，不查看 inner 结果选超参；同时实现 RAFT 的 Pearson 版本作为正式文献对照。**必须明确二者不等价于 RAFT 官方完整多周期版本。**

对目标电池 i：

`w_ij = softmax(sim(key_i,key_j)/temperature)`，只针对 source-train 候选；

`r_i(t)=sum_j w_ij*m_j(t)*[Y_j(t)-SOH_j(100)] / max(sum_j w_ij*m_j(t),eps)`；

`Yret_i(t)=SOH_i(100)+r_i(t)`，t=100 严格保持 SOH100；有效候选不足的 t 标记 retrieval_invalid。

先用简单 `SOH-only Ridge`（同协议拟合）和 N44 的 `M4`（无MDPM）预测做对照。N44未保存 neural checkpoint，需复用已验证的精确重放机制；若重放 hash 不符，停止网络归因。Gate A 对照至少包括：
- A0：Ridge、历史SOH-only MLP、M4、原M0；不同训练协议的历史项须标注不能严格直接比较；
- A1：只用 source-train 未来值的 SOH-key 检索结果；
- A2：M4 与 A1 的**事先固定小比例**预测空间混合（`alpha=0.25`，相同有效 mask 规则；仅训练集/源验证统计可另做 source-only 校准，不用 inner 选比例）；
- A3：同候选规则但 source-train 的 future values 固定置乱；
- A4：source-train 未来均值轨迹（相同有效 mask）；
- A5：RAFT Pearson-key 对照；若希望用深 RAW 嵌入检索，作为独立扩展，不能偷换主实验。

必须报告四域配对 MAPE / MAE / bias、有效支持占比、Top-m key 相似度与真实未来误差关联、原型覆盖、未来分段（101–200、201–500、501–1000、1001+；无标签的分段标NA）、数据集构成、逐电池 M4+retrieval 增益，重点分析 Stanford 的系统性偏差是否改善。不能通过使用 inner 真实未来来重新定权或挑选超参。

**预注册 Gate A：** A2 相比 M4 平均至少改善0.03pp、至少3/4内部域正向、最坏单域损失≤0.20pp；A2 需比 A3 和 A4 在至少3/4域更好，且有效未来标签支持覆盖足够（按预先登记的支持阈值；阈值来自源训练统计）。若失败，停止 N45 架构训练，输出“不支持直接 future-value retrieval 的当前版本”。检索价值可能不适合未见域，不能更换检索指标或 α 追逐内层验证结果。

## 4. Gate B：通过 A 后，唯一候选是替换 MDPM 为 Forecast-Space Retrieval Adapter

保持完整 BMF 的 SOC/Temporal/ACDecoder 和原生5000输出，不同时改其 Encoder、SOH 锚点、优化器或训练输入。**新设 B2=M8：以 N44 M4 为预测结构基座，去掉其仅训练期的 recovery Teacher 和全部辅助损失（即真正无 MDPM、无 Teacher 的预测路径），保持其 SOC/Temporal/ACDecoder、预测头及锚点不变；B2 与 B3–B7 使用相同预测损失和预算作严格对照**。N44 的 M7 是“保留 MDPM 预测路径但去掉辅助目标”，不得错当为无 Memory 模型；M0/M4/M7 只作为明确标注差异的成熟结构对照。参考上节 source-train 检索结果，在 **预测输出空间**而不是单位范数的 512D Memory 槽上执行修正：

`Ynew_i(t)=Y_M8_i(t)+gamma_theta(i)*q_i(t)*[Yret_i(t)-Y_M8_i(t)]`；

`q_i(t)` 是仅依 source-train 候选真实可用性计算的支持门，锚点处 q=0。`gamma` 从可观测前缀和检索置信度计算，首先采用**单个电池级标量**（禁止5000个独立门控），其总幅度参数零初始化，初始输出严格等于 M8；若允许负权，必须报告负值含义并在主机制断言中不将负加权解释为“利用正确检索”。不引入第二个学习型 Teacher，不再训练 `100*L_recovery +10*L_align` 的旧 MDPM 辅助支路，避免把旧 Teacher 冲突混入新机制。M4/M7 的有无辅助目标作为**分别标注的训练对照**，不得将它们混成严格单因素比较。

必要的同预算、同数据对照：B0=M0 完整BMF；B1=M4 无MDPM（仍保留recovery）；B2=新设M8，无MDPM且无辅助目标（严格同优化主基座）；B3=B2+固定真实retrieval；B4=B2+可训练小gate（唯一候选）；B5=B2+参数量匹配普通预测修正（无真实检索）；B6=B4但future values错配；B7=B4但source均值代替个体检索；B8=SOH-only Ridge/MLP；B9=N44 M7，保留Memory预测路径、关闭辅助损失；可额外纳入原SADT。训练中对每条 source-train 查询禁检索自身，严格 equal compute/optimization 与源验证选模；不得把预训练和重放成本忽略。

先四域×seed2024；B4 必须胜过 B0、B1、B2、B5、B6、B7 与强SOH-only模型，至少平均改善0.03pp、≥3/4域正向、最坏域损失≤0.20pp，方可在冻结配置后做六域×3seed；后者至少4/6域正向、≥2/3 seed宏收益正向。外层10 LODO **仅在双门槛通过后**运行，模型结构和参数不可根据 outer 结果更新。

## 5. 同时交付的「梯度/蒸馏」判定，不允许偷跑第二架构

分析为何当前不把 PCGrad、CAGrad、VICReg、RKD 作为主改法：画出 `pred`、`rec`、`align` 到各参数组的真实梯度连通图，区别 Teacher 的 rec–align 冲突与预测骨干的 pred–align 冲突，记录旧全局clip造成的潜在耦合。**不额外实现 PCGrad/CAGrad 或冻结Teacher 训练**；如果 retrieval Gate A/B 失败，先汇报，再由研究者另行决策，不得自动转新实验。

## 6. 交付

提交独立 `codex/n45-...` 分支，提供 source code/config/hash、source-only Bank ID 和mask审计、逐电池及逐horizon指标、真实参数/梯度参与数、相同预算日志、消融与门槛决定JSON，以及 `report/n45/` 主报告。必须区分作者论文事实、N44观测事实、本轮新结果与未经验证的推断；若 Gate A 失败，仍交付完整实证报告，不声称“证明检索理论无效”。

最终明确回答：检索信息本身有无增量？改进来自真实个体 value 还是source均值/参数/训练？直接预测空间融合能否消除旧MDPM 的弱贡献？在哪些域、哪些horizon失效？这个设计相对RAFT已有技术的确切新颖性边界何在？能否实证支持CCF B/A的独立结构贡献？若不能，明确STOP。
