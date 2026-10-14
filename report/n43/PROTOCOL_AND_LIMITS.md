# N43：早期预测的信息条件

本轮依照用户授权，将 K=10/25/50 与原 K=100 分开研究。使用一个模型结构分别训练各个固定 K，不采用随机 K 联合训练。原始 N1–N42、六 Baseline 及既有 SADT 结果均保留。

## 任务与三条证据路径

1. 四个既有 source-internal 任务，Ridge 和小型 MLP，分别在 K=10/25/50/100 比较最新 SOH、SOH 历史、静态曲线、曲线演化及实际条件的增量。MLP 使用 seeds 42/2024/3407；Ridge 为确定性拟合，同一 split 不把它重复三次来制造种子稳定性。
2. 根据完整归档元数据和既有逐圈观测工况包，检查温度、C-rate、材料和协议完整率及共同支持。仅在 source-train 内选择满足真实条件变化的子集，再进行同一数据集内电池划分的条件探针。材料读取归档 cathode/anode 字段，温度仅来自实际前缀记录；文件名解析的温度/倍率不作为真实观测。
3. 按 DITING 正式论文拆解“频谱分布 → Sinkhorn OT → medoid → 距离权重参考”步骤，比较均值参考、欧氏 medoid、频谱 OT 和同域错配参考。先检验预测信息和相似 SOH 电池未来轨迹分歧，再决定是否支持架构研究。本轮未训练 DITING 的层级学习 embedding 或三元耦合网络。

## 固定数据和评价

四任务为 outer_HUST/inner_ISU_ILCC、outer_ISU_ILCC/inner_MATR、outer_RWTH/inner_Stanford_2、outer_MATR/inner_Tongji。仍使用原 BatteryLife 缓存、相同 source-train/source-val/inner IDs，outer test 行在 Dataset/归一化构建前剔除。

原 trajectory_mask 将整个前100圈置为无效。K<100 时，以原 cycle_attn_mask 和有限 SOH 观测恢复 K+1:100 的监督/评价有效性；模型的输入和 scaler 只看1:K。完整未来任务同时报告：

- **完整 post-K MAPE：** 所有有效未来 cycle。
- **共同 post100 MAPE：** 各 K 都只评价 cycle101以后的相同目标支持，避免误把新增容易的近端点当成远期收益。
- **固定相对 horizon：** K+50、K+100、K+200。

仍采用128个固定 query，从数组索引 K 到4999，采用同一线性插值与真实 SOH decode `0.8+0.2*encoded`。anchor 是观测到的 SOH_K。Ridge 对各 query 使用有效训练标签；少于5条标签的尾部 query 延续最近已支持预测，尾部仍纳入评价。MLP 是 input→64→64→128、GELU、dropout0.1，零初始化输出层、masked query MSE、AdamW3e-4、weight_decay1e-4、batch32、40epochs、patience10，source-val MAPE 选 checkpoint。Ridge 在同一 source-val 上选择 alpha∈{1,10,100,1000}，所有 cells 同样四个候选。

## 特征层级

| Cell | 输入 |
|---|---|
| P0 | 最新 SOH_K |
| P1 | SOH_1:K |
| P2 | P1 + 前8圈/最后最多5圈 V/I/Q 固定区域均值 |
| P3 | P2 + 四个时间区段相对前8圈均值参考的曲线演化 |
| P4 | P2 + 四区段相对频谱 OT 加权 medoid 参考的曲线演化 |
| P5 | P2 + 四区段相对欧氏 medoid 参考的曲线演化 |
| P6 | P2 + 同 Dataset 内另一个电池的 OT 演化特征；train/val/inner 分区独立错配 |
| P7 | P4 + 当前已观察前缀的 C-rate、duration、temperature 数值均值/标准差/趋势 |

P3–P6 的输入维度与 MLP 参数量相同。P0/P1/P2/P7 的容量随输入列数变化，因此单独的 P4>P1 并不能排除容量解释；必须看 P4 对 P3/P5/P6 的比较。条件标志可能带有 dataset 代理信息，因此仅把跨域 P7 作为描述性结果；独立条件证据来自同一 Dataset 内 Q2 vs Q1/Q3。

所有曲线都沿用 canonical resampled index；15个区间是位置索引区间，未声称真实 SOC/物理时间对齐。source-train 曲线归一化仅使用该 K 内的曲线。图中“early8”属于所有 K 的实际观测范围。

## DITING 参考的实际适配

DITING §4.2 指出最初一两圈可能存在瞬态噪声，以频谱测度、Sinkhorn 距离和 medoid 加权融合构造健康模板。原模型是在学习到的多层 embedding 空间操作；N43 为避免先训练复杂网络，先在固定归一化 V/I/Q 上检验这一参考构造。使用论文披露的默认值：8参考圈、24频谱bins、50 Sinkhorn迭代、epsilon0.08、softmin温度0.15、跨通道cost0.25。

实际实现先去每条曲线的 DC 分量，rFFT沿采样索引，按24bins压缩功率谱，三个通道组成72点概率测度。ground cost为归一化频率平方距离加0.25倍通道不一致惩罚。采用 entropic transport plan 下的 expected ground cost，self-distance设0；用最小行和选medoid，再作 exp(-distance/0.15) 权重融合。**这一 cost 约定与原文完整 entropy-regularized objective 不完全等同，且未复现学习 embedding；这是机制探针，不能标注为完整 DITING 复现。** 输出 Sinkhorn marginal error、有效参考圈数、medoid位置及相对均值参考的差值。

参考权重为凸组合、参考只看当前电池早期观测，都是严格计算性质；不能由此证明参考是“健康状态”、噪声独立或真实退化被识别。DITING 的三元耦合理论假设也没有被移植为本轮的预测保证。

原始文献：[DITING ICML2026/PMLR正式论文](https://proceedings.mlr.press/v306/miao26d.html)，§4.2、Appendix D.4。PDF SHA256沿用N42已核验版本 `ca95807777913508445dee6a9d41999b0273132d63b0bf8cd242d7bc92317a04`。

## 条件子集与相似 SOH 对照

条件子集只从每个任务的 source-train 选择，字段完整≥80%、至少2个预定义条件bin、每bin≥5块、总数≥20。温度要求前 K 圈至少80%有真实记录，固定10°C bins；rate用实际前缀p95 C-rate的round(log2)；材料用真实 cathode 字段；协议用归档 charge_protocol fingerprint。按 condition bin 在同一 Dataset 中分层留出，三种子。所有 split IDs 保存。

Q0=SOH历史；Q1=SOH+OT曲线；Q2=Q1+真实条件；Q3=Q1+错配条件。材料/温度/倍率的bin用source-train类别编码；协议未核实其逐圈时间可用性，因此协议只作分层诊断，预测条件仍使用已观察的数值工况。此二级试验是同域证据，不能冒充 unseen-domain 验证。

相似 SOH pairs 在每个 inner dataset 内，只按前缀选择：最新真实 SOH差≤1pp，前缀SOH RMS差≤0.5pp，每电池最多取3个最近邻，再去重。未来标签只用于之后评分：共同post100轨迹的真实分歧、预测分歧误差及matched电池上的MAPE。pairs可能共享电池，不把它们当独立样本做显著性检验；错误相关性不能替代留出集预测增量。

## 晋级边界

每个 K 独立判断。频谱OT主张要求 P4 相对 P1/P3/P5/P6 在 Ridge 与 MLP 都平均改善至少0.03pp，至少3/4任务均值为正，MLP至少2/3种子macro为正。相似SOH电池支持和同域条件对照另外报告，不能靠选择一个有利K直接宣布论文成立。

优势是信息范围、容量对照和条件代理检查直接对应用户的三个假设。风险是小MLP在相同40轮预算下可能优化不足、原始index谱不等于物理谱、完整条件覆盖可能很小，以及四个开发任务训练集高度重叠；任何负结果只约束本轮具体信息表示/学习器，不证明不存在更好的复杂网络。
