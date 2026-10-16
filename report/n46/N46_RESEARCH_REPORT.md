# N46：Prefix-Response Function Adapter 首轮实验

## 完成状态与决定

**PARTIAL：核心完成 6/32。核心矩阵尚未齐全，不能判定候选有效或失败，也不能自动进入确认阶段。**

神经强参考完成 0/20；Ridge 完成 0/4 task，属于解析拟合，不计神经 fit。缺失记录写为 NA；不会以 selected checkpoint 或半段日志替代完成结果。

## 工程版本与旧结果复用

当前执行锁为 configs/N46_E02_EXECUTION_LOCK.json；按该锁明确登记复用的旧核心 fit 为 6 个，当前锁下新完成核心 fit 为 0 个。旧 fit 不重复计为新训练。E02 仅将 SOH-only MLP 的 forward 接口由完整 batch 改为两个合法 prefix tensor；旧接口没有把 future label 送入模型计算，但不符合严格接口合同，且旧版 SOH_MLP 从未正式训练。科学设计、模型数学、数据、预算和评价规则均未变。旧核心工件保留原 lock/source SHA，使用其已登记 Git commit 核验，不能将它们改写为新版本工件。若尚无 E02 锁，则本节复用数为零，原锁仍是唯一执行身份。

## 文献缺口 → 假设 → 架构 → 验证

[Function Encoders（ICML 2025）](https://proceedings.mlr.press/v267/ingebrand25a.html) 已包含学习函数基、最小二乘个体坐标与共享均值加残差；[DynaInfer（NeurIPS 2025）](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f00649987484cba88e5a3699249df65c-Abstract-Conference.html) 用预测误差识别环境。N46 检验的限定假设是：同一电池前 100 圈内、严格按时间截断产生的预测响应，能否约束未来个体轨迹误差；共享锚点观测拓扑启发的工作 GLS 是否优于 IID、各向同性及错配响应。

主路径仍为 RAW+SOH → 单圈 Conv → 四层 Transformer → 128-query Direct Head → SOH100 加法。三次合法 prefix forward 得到 p100/p50/p75；12 个已观测响应组成 r，支持矩阵 A 为 B×12×4，未来基 Φ 为 B×128×4；解析估计 c 后输出 μ100 + tanh(g)Φc。新增函数 head 为 7,653 参数，实际 total/active 见下表，推理成本包含三次 forward。

完整来源、固定官方 commit、FE 论文与所审源码的 query-mean 梯度差异见 [文献复核](N46_LITERATURE_VERIFICATION.md)。ALPaCA 和 LANP 是必须承认的历史及电池领域先例；没有声称最小二乘、低秩或个体化预测是新发明。

## 逐域结果

增益统一为对照 MAPE − 候选 MAPE，单位 pp；MAPE 本身为百分数。所有数值由 per-battery CSV 重新计算。

| variant | dataset | dataset_macro_mape_percent | gain_vs_B0_pp | battery_count |
| --- | --- | --- | --- | --- |
| B0_SADT | ISU_ILCC | 4.333925846485342 | 0.0 | 142 |
| B1_AUX_SADT | ISU_ILCC | 4.326384421028066 | 0.007541425457276318 | 142 |
| C_POOL | ISU_ILCC | 4.331962735733201 | 0.0019631107521407287 | 142 |
| C_RESP | ISU_ILCC | 4.33051579518729 | 0.0034100512980517195 | 142 |
| P_IID | ISU_ILCC | 4.32288742191355 | 0.01103842457179205 | 142 |
| P_ISO | ISU_ILCC | 4.313554582973077 | 0.02037126351226526 | 142 |

## 等域汇总

仅 ALL_FOUR 行可以进入完整四域比较；PARTIAL_DO_NOT_RANK 行不作架构排名。

| variant | completed_tasks | scope | domain_macro_mape_percent | battery_micro_mape_percent |
| --- | --- | --- | --- | --- |
| B0_SADT | 1 | PARTIAL_DO_NOT_RANK | 4.333925846485342 | 4.333925846485342 |
| B1_AUX_SADT | 1 | PARTIAL_DO_NOT_RANK | 4.326384421028066 | 4.326384421028066 |
| C_POOL | 1 | PARTIAL_DO_NOT_RANK | 4.331962735733201 | 4.331962735733201 |
| C_RESP | 1 | PARTIAL_DO_NOT_RANK | 4.33051579518729 | 4.33051579518729 |
| P_IID | 1 | PARTIAL_DO_NOT_RANK | 4.32288742191355 | 4.32288742191355 |
| P_ISO | 1 | PARTIAL_DO_NOT_RANK | 4.313554582973077 | 4.313554582973077 |

## 预注册 gate 与负迁移

四个主控制每个均需均值 ≥0.03pp、至少 3/4 域正向、最大单域损害 ≤0.20pp；三个特异性控制对应均值门为 ≥0.01pp，其余相同。只有 32 个核心 fit 全齐才输出 PASS/FAIL；门槛不是统计显著性。

| kind | control | mean_gain_pp | positive_domain_count | worst_domain_harm_pp | decision |
| --- | --- | --- | --- | --- | --- |
| primary | B0_SADT | NA | NA | NA | PARTIAL |
| primary | B1_AUX_SADT | NA | NA | NA | PARTIAL |
| primary | C_POOL | NA | NA | NA | PARTIAL |
| primary | C_RESP | NA | NA | NA | PARTIAL |
| specificity | P_IID | NA | NA | NA | PARTIAL |
| specificity | P_ISO | NA | NA | NA | PARTIAL |
| specificity | P_SHUFFLE | NA | NA | NA | PARTIAL |

| control | dataset | mean_gain_pp | negative_transfer | harm_exceeds_0_20pp |
| --- | --- | --- | --- | --- |

## 配对不确定性

先对同一 physical battery 的 seed 取均值，再以 domain 为外层、电池为内层配对 bootstrap：20,000 次，seed=46017。当前首轮只有 seed2024；CI 不包含完整优化随机性，也不能消除共享训练数据或历史开发选择的依赖。

| control | paired_bootstrap_mean_gain_pp | ci95_low_pp | ci95_high_pp | paired_battery_count |
| --- | --- | --- | --- | --- |

## 强参考与公平性边界

FE 的四种配置必须全部完成，然后每个 task 只按 source-validation MAPE 选取；inner 分数不参与选择。SOH-only 与 FE 是本轮强参考。历史 N44 M0 保留完整 BatteryMFormer、原生 dense prediction loss 和辅助监督；虽然同为最大 300 epoch / patience30，其 AdamW 学习率、weight decay、dense loss 及辅助目标与本轮不同，**不是 optimizer/loss-matched 因果对照**。身份未完全核验的历史行明确标注，不纳入 gate。

| variant | dataset | mape_percent | status | selected_variant |
| --- | --- | --- | --- | --- |
| SOH_MLP | ISU_ILCC | NA | MISSING | NA |
| RIDGE | ISU_ILCC | NA | MISSING | NA |
| BatteryMFormer_N44_M0 | ISU_ILCC | 4.247721011297856 | HISTORICAL_DESCRIPTIVE_IDENTITY_VERIFIED | NA |
| SOH_MLP | MATR | NA | MISSING | NA |
| RIDGE | MATR | NA | MISSING | NA |
| BatteryMFormer_N44_M0 | MATR | 2.9034560826579923 | HISTORICAL_DESCRIPTIVE_IDENTITY_UNVERIFIED | NA |
| SOH_MLP | Stanford_2 | NA | MISSING | NA |
| RIDGE | Stanford_2 | NA | MISSING | NA |
| BatteryMFormer_N44_M0 | Stanford_2 | 4.51445818721953 | HISTORICAL_DESCRIPTIVE_IDENTITY_UNVERIFIED | NA |
| SOH_MLP | Tongji | NA | MISSING | NA |
| RIDGE | Tongji | NA | MISSING | NA |
| BatteryMFormer_N44_M0 | Tongji | 0.836630508074186 | HISTORICAL_DESCRIPTIVE_IDENTITY_UNVERIFIED | NA |

## 训练成本、参数与收敛

| variant | task | total_parameters | active_parameters | best_epoch | epochs_completed | reached_epoch_limit | training_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0_SADT | outer_HUST__inner_ISU_ILCC | 807652 | 690784 | 134 | 164 | False | 89.81896370000322 |
| B1_AUX_SADT | outer_HUST__inner_ISU_ILCC | 807652 | 690784 | 134 | 164 | False | 94.38966690000962 |
| C_POOL | outer_HUST__inner_ISU_ILCC | 815292 | 698424 | 134 | 164 | False | 140.47192229999928 |
| C_RESP | outer_HUST__inner_ISU_ILCC | 815422 | 698554 | 134 | 164 | False | 177.79641720000654 |
| P_IID | outer_HUST__inner_ISU_ILCC | 815305 | 698437 | 134 | 164 | False | 246.15546409998205 |
| P_ISO | outer_HUST__inner_ISU_ILCC | 815305 | 698437 | 134 | 164 | False | 206.34264950000215 |

触顶不等于收敛；40-epoch snapshot 仅是预算诊断，不按 inner 选择预算。训练时间以原始 run 回执为准，不把历史重放时间当新训练。

FP32 推理在同一 GPU 同步计时，B1/B32、warming=3、repeat=10；常驻显存包含已缓存输入，额外峰值另列。参考模型的调用数与主模型分别记录。

| variant | task | batch_size | prefix_forward_calls | seconds_mean | batteries_per_second | additional_peak_GPU_bytes |
| --- | --- | --- | --- | --- | --- | --- |
| B0_SADT | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.01114400000369642 | 89.73438618703375 | 2402304 |
| B0_SADT | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.013450440001906826 | 2379.104326361328 | 78316544 |
| B1_AUX_SADT | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.01313541000126861 | 76.13009414273483 | 2402304 |
| B1_AUX_SADT | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.013232010003412143 | 2418.3778573132995 | 78316544 |
| C_POOL | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.02118540999945253 | 47.202296298530065 | 2402304 |
| C_POOL | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.0254505999997491 | 1257.3377445056487 | 78316544 |
| C_RESP | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.03416278999357018 | 29.271613945705578 | 2402304 |
| C_RESP | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.03268447000300512 | 979.0582498984323 | 78316544 |
| P_IID | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.029940440005157144 | 33.39964275166808 | 2402304 |
| P_IID | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.03216888000315521 | 994.7502056913811 | 78316544 |
| P_ISO | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.04665812000457663 | 21.432496635138996 | 2402304 |
| P_ISO | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.0489531100000022 | 653.686762700032 | 78316544 |

## 分段支持

| variant | dataset | segment | dataset_macro_mape_percent | battery_count | valid_points |
| --- | --- | --- | --- | --- | --- |
| B0_SADT | ISU_ILCC | full | 4.333925846485342 | 142 | 146757 |
| B0_SADT | ISU_ILCC | 101_200 | 1.4605483115637596 | 142 | 14112 |
| B0_SADT | ISU_ILCC | 201_500 | 3.765131657322248 | 141 | 39391 |
| B0_SADT | ISU_ILCC | 501_1000 | 6.954866105123706 | 115 | 35480 |
| B0_SADT | ISU_ILCC | 1001_plus | 7.826943019324022 | 46 | 57774 |
| B1_AUX_SADT | ISU_ILCC | full | 4.326384421028066 | 142 | 146757 |
| B1_AUX_SADT | ISU_ILCC | 101_200 | 1.472541450565471 | 142 | 14112 |
| B1_AUX_SADT | ISU_ILCC | 201_500 | 3.761168933929281 | 141 | 39391 |
| B1_AUX_SADT | ISU_ILCC | 501_1000 | 6.952095235009557 | 115 | 35480 |
| B1_AUX_SADT | ISU_ILCC | 1001_plus | 7.917958194308954 | 46 | 57774 |
| C_POOL | ISU_ILCC | full | 4.331962735733201 | 142 | 146757 |
| C_POOL | ISU_ILCC | 101_200 | 1.4740047149989806 | 142 | 14112 |
| C_POOL | ISU_ILCC | 201_500 | 3.7653473995176823 | 141 | 39391 |
| C_POOL | ISU_ILCC | 501_1000 | 6.968176826105817 | 115 | 35480 |
| C_POOL | ISU_ILCC | 1001_plus | 7.926916179206708 | 46 | 57774 |
| C_RESP | ISU_ILCC | full | 4.33051579518729 | 142 | 146757 |
| C_RESP | ISU_ILCC | 101_200 | 1.4760398649459732 | 142 | 14112 |
| C_RESP | ISU_ILCC | 201_500 | 3.762226284593872 | 141 | 39391 |
| C_RESP | ISU_ILCC | 501_1000 | 6.965233540648351 | 115 | 35480 |
| C_RESP | ISU_ILCC | 1001_plus | 7.9152122058946155 | 46 | 57774 |
| P_IID | ISU_ILCC | full | 4.32288742191355 | 142 | 146757 |
| P_IID | ISU_ILCC | 101_200 | 1.470720491857386 | 142 | 14112 |
| P_IID | ISU_ILCC | 201_500 | 3.7568441674720945 | 141 | 39391 |
| P_IID | ISU_ILCC | 501_1000 | 6.9458401668816805 | 115 | 35480 |
| P_IID | ISU_ILCC | 1001_plus | 7.922616068516737 | 46 | 57774 |
| P_ISO | ISU_ILCC | full | 4.313554582973077 | 142 | 146757 |
| P_ISO | ISU_ILCC | 101_200 | 1.4637125287086925 | 142 | 14112 |
| P_ISO | ISU_ILCC | 201_500 | 3.74617788722699 | 141 | 39391 |
| P_ISO | ISU_ILCC | 501_1000 | 6.935147748774161 | 115 | 35480 |
| P_ISO | ISU_ILCC | 1001_plus | 7.92990626524324 | 46 | 57774 |

不同分段的有效电池集合会变化，不能直接解释为同一总体的纯时距效果。空窗口为 NA。

## 响应与修正行为

训练、source-validation、inner 的响应幅度、支持数、γ、系数范数、有效自由度、Gram 条件数及修正幅度汇总在 SCREEN_RESPONSE_DIAGNOSTICS.csv；同一 selected checkpoint 的共享主路径与最终输出逐电池差值见 SCREEN_SELECTED_BASE_EFFECT.csv。两者是行为诊断，不能代替重新训练的消融。未记录的支持修正后拟合误差不补造数值。

固定权重下的 γ/响应归零、同 dataset 且 SOH100 的 0.01 real-SOH 分箱内系数交换、固定幅度响应扰动见 SCREEN_FIXED_WEIGHT_INTERVENTIONS.csv。交换仅在当前评价 batch 内实施；可移动率与单例支持见 SCREEN_EXCHANGE_SUPPORT.csv，不把不可移动单例算作成功干预。

## 数学结论与经验边界

λ>0 保证 ridge 解唯一；初始 g=0 保证新增路径严格零修正；白化响应到系数的奇异值增益受 1/(2√λ) 约束。它们均不保证未来 MAPE 降低。工作 R 不是已估计的真实协方差，c 不是电化学状态。12 个相关响应不是 12 块独立电池，支持插值秩上限 4 也不等于实际可辨识秩。

**优势：** 严格时间可用性、同主干控制、解析层与错配消融可以直接复核。**风险：** 短期响应可能不迁移到长期、训练内/域外残差分布不同、三次 prefix forward 增加成本，且函数空间适配有强先例。

## 当前科研判断与下一步

核心矩阵尚未齐全，不能判定候选有效或失败，也不能自动进入确认阶段。 主候选始终是预注册 P_FULL；不因结果改 β、cutoff、ridge 或另选有利组。即使内部 gate 通过，也必须先审阅强参考和成本，再决定是否按原确认协议扩展；本轮未授权 outer/Na/Zn。现有内部域有历史开发暴露，不能称全新独立外域。

置信度仅针对已完成工件和数值复核；当前不提供录用概率或普适未知域收益保证。具体缺失项与判定见 [SCREEN_SUMMARY.json](SCREEN_SUMMARY.json)，逐电池配对见 SCREEN_PAIRED_BATTERIES.csv。

## 拓展思考

应同时检验支持拟合与未来预测：前者改善而后者不改善，意味着短响应到长轨迹的迁移假设缺少支持。

## 你可能想知道

FE-ANCHOR 是明确披露任务适配的相关方法对照；它不是四个原 benchmark 的完整复现。历史六 Baseline 未被重训、改写或与不同协议结果混排。
