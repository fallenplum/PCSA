# N46：Prefix-Response Function Adapter 首轮实验

## 完成状态与决定

**PARTIAL：核心完成 14/32。核心矩阵尚未齐全，不能判定候选有效或失败，也不能自动进入确认阶段。**

神经强参考完成 5/20；Ridge 完成 1/4 task，属于解析拟合，不计神经 fit。缺失记录写为 NA；不会以 selected checkpoint 或半段日志替代完成结果。

## 工程版本与旧结果复用

当前执行锁为 configs/N46_E02_EXECUTION_LOCK.json；按该锁明确登记复用的旧核心 fit 为 6 个，当前锁下新完成核心 fit 为 8 个。旧 fit 不重复计为新训练。E02 仅将 SOH-only MLP 的 forward 接口由完整 batch 改为两个合法 prefix tensor；旧接口没有把 future label 送入模型计算，但不符合严格接口合同，且旧版 SOH_MLP 从未正式训练。科学设计、模型数学、数据、预算和评价规则均未变。旧核心工件保留原 lock/source SHA，使用其已登记 Git commit 核验，不能将它们改写为新版本工件。若尚无 E02 锁，则本节复用数为零，原锁仍是唯一执行身份。

## 文献缺口 → 假设 → 架构 → 验证

[Function Encoders（ICML 2025）](https://proceedings.mlr.press/v267/ingebrand25a.html) 已包含学习函数基、最小二乘个体坐标与共享均值加残差；[DynaInfer（NeurIPS 2025）](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f00649987484cba88e5a3699249df65c-Abstract-Conference.html) 用预测误差识别环境。N46 检验的限定假设是：同一电池前 100 圈内、严格按时间截断产生的预测响应，能否约束未来个体轨迹误差；共享锚点观测拓扑启发的工作 GLS 是否优于 IID、各向同性及错配响应。

主路径仍为 RAW+SOH → 单圈 Conv → 四层 Transformer → 128-query Direct Head → SOH100 加法。三次合法 prefix forward 得到 p100/p50/p75；12 个已观测响应组成 r，支持矩阵 A 为 B×12×4，未来基 Φ 为 B×128×4；解析估计 c 后输出 μ100 + tanh(g)Φc。新增函数 head 为 7,653 参数，实际 total/active 见下表，推理成本包含三次 forward。

完整来源、固定官方 commit、FE 论文与所审源码的 query-mean 梯度差异见 [文献复核](N46_LITERATURE_VERIFICATION.md)。ALPaCA 和 LANP 是必须承认的历史及电池领域先例；没有声称最小二乘、低秩或个体化预测是新发明。

## 逐域结果

增益统一为对照 MAPE − 候选 MAPE，单位 pp；MAPE 本身为百分数。所有数值由 per-battery CSV 重新计算。

| variant | dataset | dataset_macro_mape_percent | gain_vs_B0_pp | battery_count |
| --- | --- | --- | --- | --- |
| B0_SADT | ISU_ILCC | 4.333925846485342 | 0.0 | 142 |
| B0_SADT | MATR | 2.6330098753921614 | 0.0 | 103 |
| B1_AUX_SADT | ISU_ILCC | 4.326384421028066 | 0.007541425457276318 | 142 |
| B1_AUX_SADT | MATR | 2.613111976895807 | 0.019897898496354482 | 103 |
| C_POOL | ISU_ILCC | 4.331962735733201 | 0.0019631107521407287 | 142 |
| C_POOL | MATR | 2.622676809833756 | 0.010333065558405519 | 103 |
| C_RESP | ISU_ILCC | 4.33051579518729 | 0.0034100512980517195 | 142 |
| C_RESP | MATR | 2.612490082177722 | 0.020519793214439197 | 103 |
| P_IID | ISU_ILCC | 4.32288742191355 | 0.01103842457179205 | 142 |
| P_IID | MATR | 2.6121426310426403 | 0.02086724434952103 | 103 |
| P_ISO | ISU_ILCC | 4.313554582973077 | 0.02037126351226526 | 142 |
| P_ISO | MATR | 2.6071306860562666 | 0.025879189335894726 | 103 |
| P_SHUFFLE | ISU_ILCC | 4.323300256633239 | 0.010625589852103268 | 142 |
| P_FULL | ISU_ILCC | 4.3217658452217425 | 0.012160001263599618 | 142 |
| SOH_MLP | ISU_ILCC | 4.594441388674658 | -0.2605155421893155 | 142 |
| FE_R4_L0.001 | ISU_ILCC | 4.121122608931971 | 0.21280323755337083 | 142 |
| FE_R4_L0.1 | ISU_ILCC | 4.032651029205815 | 0.301274817279527 | 142 |
| FE_R16_L0.001 | ISU_ILCC | 4.095748409097621 | 0.238177437387721 | 142 |
| FE_R16_L0.1 | ISU_ILCC | 4.02622863725746 | 0.30769720922788224 | 142 |

## 等域汇总

仅 ALL_FOUR 行可以进入完整四域比较；PARTIAL_DO_NOT_RANK 行不作架构排名。

| variant | completed_tasks | scope | domain_macro_mape_percent | battery_micro_mape_percent |
| --- | --- | --- | --- | --- |
| B0_SADT | 2 | PARTIAL_DO_NOT_RANK | 3.4834678609387515 | 3.6188468872094335 |
| B1_AUX_SADT | 2 | PARTIAL_DO_NOT_RANK | 3.4697481989619363 | 3.606110699617361 |
| C_POOL | 2 | PARTIAL_DO_NOT_RANK | 3.4773197727834786 | 3.613364979130577 |
| C_RESP | 2 | PARTIAL_DO_NOT_RANK | 3.471502938682506 | 3.60824376073837 |
| P_IID | 2 | PARTIAL_DO_NOT_RANK | 3.467515026478095 | 3.6036763465678203 |
| P_ISO | 2 | PARTIAL_DO_NOT_RANK | 3.4603426345146717 | 3.5961600467182544 |
| P_SHUFFLE | 1 | PARTIAL_DO_NOT_RANK | 4.323300256633239 | 4.323300256633239 |
| P_FULL | 1 | PARTIAL_DO_NOT_RANK | 4.3217658452217425 | 4.3217658452217425 |
| SOH_MLP | 1 | PARTIAL_DO_NOT_RANK | 4.594441388674658 | 4.594441388674658 |
| FE_R4_L0.001 | 1 | PARTIAL_DO_NOT_RANK | 4.121122608931971 | 4.121122608931971 |
| FE_R4_L0.1 | 1 | PARTIAL_DO_NOT_RANK | 4.032651029205815 | 4.032651029205815 |
| FE_R16_L0.001 | 1 | PARTIAL_DO_NOT_RANK | 4.095748409097621 | 4.095748409097621 |
| FE_R16_L0.1 | 1 | PARTIAL_DO_NOT_RANK | 4.02622863725746 | 4.02622863725746 |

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
| FE_ANCHOR_SELECTED | ISU_ILCC | 4.02622863725746 | COMPLETE | FE_R16_L0.1 |
| SOH_MLP | ISU_ILCC | 4.594441388674658 | COMPLETE | NA |
| RIDGE | ISU_ILCC | 6.716364061354962 | COMPLETE | NA |
| BatteryMFormer_N44_M0 | ISU_ILCC | 4.247721011297856 | HISTORICAL_DESCRIPTIVE_IDENTITY_VERIFIED | NA |
| SOH_MLP | MATR | NA | MISSING | NA |
| RIDGE | MATR | NA | MISSING | NA |
| BatteryMFormer_N44_M0 | MATR | 2.9034560826579923 | HISTORICAL_DESCRIPTIVE_IDENTITY_VERIFIED | NA |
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
| B0_SADT | outer_ISU_ILCC__inner_MATR | 807652 | 690784 | 120 | 150 | False | 85.112896000006 |
| B1_AUX_SADT | outer_HUST__inner_ISU_ILCC | 807652 | 690784 | 134 | 164 | False | 94.38966690000962 |
| B1_AUX_SADT | outer_ISU_ILCC__inner_MATR | 807652 | 690784 | 120 | 150 | False | 77.9732784999942 |
| C_POOL | outer_HUST__inner_ISU_ILCC | 815292 | 698424 | 134 | 164 | False | 140.47192229999928 |
| C_POOL | outer_ISU_ILCC__inner_MATR | 815292 | 698424 | 120 | 150 | False | 85.10524049997912 |
| C_RESP | outer_HUST__inner_ISU_ILCC | 815422 | 698554 | 134 | 164 | False | 177.79641720000654 |
| C_RESP | outer_ISU_ILCC__inner_MATR | 815422 | 698554 | 120 | 150 | False | 93.70372049999423 |
| P_IID | outer_HUST__inner_ISU_ILCC | 815305 | 698437 | 134 | 164 | False | 246.15546409998205 |
| P_IID | outer_ISU_ILCC__inner_MATR | 815305 | 698437 | 120 | 150 | False | 114.33038739999756 |
| P_ISO | outer_HUST__inner_ISU_ILCC | 815305 | 698437 | 134 | 164 | False | 206.34264950000215 |
| P_ISO | outer_ISU_ILCC__inner_MATR | 815305 | 698437 | 120 | 150 | False | 103.09759140000097 |
| P_SHUFFLE | outer_HUST__inner_ISU_ILCC | 815305 | 698437 | 134 | 164 | False | 134.76310260000173 |
| P_FULL | outer_HUST__inner_ISU_ILCC | 815305 | 698437 | 134 | 164 | False | 114.55757699999958 |
| SOH_MLP | outer_HUST__inner_ISU_ILCC | 29440 | 29440 | 237 | 267 | False | 21.262018400011584 |
| FE_R4_L0.001 | outer_HUST__inner_ISU_ILCC | 9157 | 9157 | 6 | 40 | False | 8.425373200007016 |
| FE_R4_L0.1 | outer_HUST__inner_ISU_ILCC | 9157 | 9157 | 7 | 40 | False | 8.882017700001597 |
| FE_R16_L0.001 | outer_HUST__inner_ISU_ILCC | 9937 | 9937 | 6 | 40 | False | 7.844585999991978 |
| FE_R16_L0.1 | outer_HUST__inner_ISU_ILCC | 9937 | 9937 | 7 | 40 | False | 8.79278930000146 |

触顶不等于收敛；40-epoch snapshot 仅是预算诊断，不按 inner 选择预算。训练时间以原始 run 回执为准，不把历史重放时间当新训练。

FP32 推理在同一 GPU 同步计时，B1/B32、warming=3、repeat=10；常驻显存包含已缓存输入，额外峰值另列。参考模型的调用数与主模型分别记录。

| variant | task | batch_size | prefix_forward_calls | seconds_mean | batteries_per_second | additional_peak_GPU_bytes |
| --- | --- | --- | --- | --- | --- | --- |
| B0_SADT | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.01114400000369642 | 89.73438618703375 | 2402304 |
| B0_SADT | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.013450440001906826 | 2379.104326361328 | 78316544 |
| B0_SADT | outer_ISU_ILCC__inner_MATR | 1 | 3 | 0.012603559996932745 | 79.34266193387933 | 2402304 |
| B0_SADT | outer_ISU_ILCC__inner_MATR | 32 | 3 | 0.012573820009129122 | 2544.9704208241133 | 78316544 |
| B1_AUX_SADT | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.01313541000126861 | 76.13009414273483 | 2402304 |
| B1_AUX_SADT | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.013232010003412143 | 2418.3778573132995 | 78316544 |
| B1_AUX_SADT | outer_ISU_ILCC__inner_MATR | 1 | 3 | 0.013851850002538413 | 72.19252300716118 | 2402304 |
| B1_AUX_SADT | outer_ISU_ILCC__inner_MATR | 32 | 3 | 0.012455090001458302 | 2569.230731873739 | 78316544 |
| C_POOL | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.02118540999945253 | 47.202296298530065 | 2402304 |
| C_POOL | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.0254505999997491 | 1257.3377445056487 | 78316544 |
| C_POOL | outer_ISU_ILCC__inner_MATR | 1 | 3 | 0.01663436999951955 | 60.11649374330876 | 2402304 |
| C_POOL | outer_ISU_ILCC__inner_MATR | 32 | 3 | 0.01695464999647811 | 1887.3878261507712 | 78316544 |
| C_RESP | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.03416278999357018 | 29.271613945705578 | 2402304 |
| C_RESP | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.03268447000300512 | 979.0582498984323 | 78316544 |
| C_RESP | outer_ISU_ILCC__inner_MATR | 1 | 3 | 0.018059279999579302 | 55.37319317399671 | 2402304 |
| C_RESP | outer_ISU_ILCC__inner_MATR | 32 | 3 | 0.017688390001421795 | 1809.096248863115 | 78316544 |
| P_IID | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.029940440005157144 | 33.39964275166808 | 2402304 |
| P_IID | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.03216888000315521 | 994.7502056913811 | 78316544 |
| P_IID | outer_ISU_ILCC__inner_MATR | 1 | 3 | 0.022379530002945104 | 44.68369084911085 | 2402304 |
| P_IID | outer_ISU_ILCC__inner_MATR | 32 | 3 | 0.023134109994862227 | 1383.2388627488485 | 78316544 |
| P_ISO | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.04665812000457663 | 21.432496635138996 | 2402304 |
| P_ISO | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.0489531100000022 | 653.686762700032 | 78316544 |
| P_ISO | outer_ISU_ILCC__inner_MATR | 1 | 3 | 0.01689015000301879 | 59.206105323000045 | 2402304 |
| P_ISO | outer_ISU_ILCC__inner_MATR | 32 | 3 | 0.019459520003874787 | 1644.4393280835368 | 78316544 |
| P_SHUFFLE | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.02023349000373855 | 49.423011048278354 | 2402304 |
| P_SHUFFLE | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.033985650003887716 | 941.5738700404268 | 78316544 |
| P_FULL | outer_HUST__inner_ISU_ILCC | 1 | 3 | 0.02031554999703076 | 49.22337815841344 | 2402304 |
| P_FULL | outer_HUST__inner_ISU_ILCC | 32 | 3 | 0.0197712999972282 | 1618.5076350308873 | 78316544 |
| SOH_MLP | outer_HUST__inner_ISU_ILCC | 1 | 1 | 0.00024282000376842915 | 4118.276849026297 | 1049600 |
| SOH_MLP | outer_HUST__inner_ISU_ILCC | 32 | 1 | 0.0002254000020911917 | 141969.8300936729 | 1081344 |
| FE_R4_L0.001 | outer_HUST__inner_ISU_ILCC | 1 | 1 | 0.005625519997556694 | 177.76134480622687 | 1122304 |
| FE_R4_L0.001 | outer_HUST__inner_ISU_ILCC | 32 | 1 | 0.005553779998444952 | 5761.841486151764 | 4285952 |
| FE_R4_L0.1 | outer_HUST__inner_ISU_ILCC | 1 | 1 | 0.0049919399985810745 | 200.3229206048637 | 1122304 |
| FE_R4_L0.1 | outer_HUST__inner_ISU_ILCC | 32 | 1 | 0.005644159996882081 | 5669.577052684062 | 4285952 |
| FE_R16_L0.001 | outer_HUST__inner_ISU_ILCC | 1 | 1 | 0.0059414599934825675 | 168.3087997052814 | 1126912 |
| FE_R16_L0.001 | outer_HUST__inner_ISU_ILCC | 32 | 1 | 0.005532319995108992 | 5784.191808913897 | 4450304 |
| FE_R16_L0.1 | outer_HUST__inner_ISU_ILCC | 1 | 1 | 0.00501044999982696 | 199.58287180483507 | 1126912 |
| FE_R16_L0.1 | outer_HUST__inner_ISU_ILCC | 32 | 1 | 0.00471277000324335 | 6790.061890985016 | 4450304 |

## 分段支持

| variant | dataset | segment | dataset_macro_mape_percent | battery_count | valid_points |
| --- | --- | --- | --- | --- | --- |
| B0_SADT | ISU_ILCC | full | 4.333925846485342 | 142 | 146757 |
| B0_SADT | ISU_ILCC | 101_200 | 1.4605483115637596 | 142 | 14112 |
| B0_SADT | ISU_ILCC | 201_500 | 3.765131657322248 | 141 | 39391 |
| B0_SADT | ISU_ILCC | 501_1000 | 6.954866105123706 | 115 | 35480 |
| B0_SADT | ISU_ILCC | 1001_plus | 7.826943019324022 | 46 | 57774 |
| B0_SADT | MATR | full | 2.6330098753921614 | 103 | 70865 |
| B0_SADT | MATR | 101_200 | 0.6486650398091495 | 103 | 10300 |
| B0_SADT | MATR | 201_500 | 2.2073227695180373 | 103 | 30006 |
| B0_SADT | MATR | 501_1000 | 5.0649815882889575 | 81 | 23362 |
| B0_SADT | MATR | 1001_plus | 6.2337654759176075 | 16 | 7197 |
| B1_AUX_SADT | ISU_ILCC | full | 4.326384421028066 | 142 | 146757 |
| B1_AUX_SADT | ISU_ILCC | 101_200 | 1.472541450565471 | 142 | 14112 |
| B1_AUX_SADT | ISU_ILCC | 201_500 | 3.761168933929281 | 141 | 39391 |
| B1_AUX_SADT | ISU_ILCC | 501_1000 | 6.952095235009557 | 115 | 35480 |
| B1_AUX_SADT | ISU_ILCC | 1001_plus | 7.917958194308954 | 46 | 57774 |
| B1_AUX_SADT | MATR | full | 2.613111976895807 | 103 | 70865 |
| B1_AUX_SADT | MATR | 101_200 | 0.6637028485165855 | 103 | 10300 |
| B1_AUX_SADT | MATR | 201_500 | 2.194192089158499 | 103 | 30006 |
| B1_AUX_SADT | MATR | 501_1000 | 5.038535712217843 | 81 | 23362 |
| B1_AUX_SADT | MATR | 1001_plus | 6.099363591056317 | 16 | 7197 |
| C_POOL | ISU_ILCC | full | 4.331962735733201 | 142 | 146757 |
| C_POOL | ISU_ILCC | 101_200 | 1.4740047149989806 | 142 | 14112 |
| C_POOL | ISU_ILCC | 201_500 | 3.7653473995176823 | 141 | 39391 |
| C_POOL | ISU_ILCC | 501_1000 | 6.968176826105817 | 115 | 35480 |
| C_POOL | ISU_ILCC | 1001_plus | 7.926916179206708 | 46 | 57774 |
| C_POOL | MATR | full | 2.622676809833756 | 103 | 70865 |
| C_POOL | MATR | 101_200 | 0.6749174860532133 | 103 | 10300 |
| C_POOL | MATR | 201_500 | 2.2111830170474294 | 103 | 30006 |
| C_POOL | MATR | 501_1000 | 5.028880129993698 | 81 | 23362 |
| C_POOL | MATR | 1001_plus | 6.06533691752702 | 16 | 7197 |
| C_RESP | ISU_ILCC | full | 4.33051579518729 | 142 | 146757 |
| C_RESP | ISU_ILCC | 101_200 | 1.4760398649459732 | 142 | 14112 |
| C_RESP | ISU_ILCC | 201_500 | 3.762226284593872 | 141 | 39391 |
| C_RESP | ISU_ILCC | 501_1000 | 6.965233540648351 | 115 | 35480 |
| C_RESP | ISU_ILCC | 1001_plus | 7.9152122058946155 | 46 | 57774 |
| C_RESP | MATR | full | 2.612490082177722 | 103 | 70865 |
| C_RESP | MATR | 101_200 | 0.657408201651087 | 103 | 10300 |
| C_RESP | MATR | 201_500 | 2.190323248822061 | 103 | 30006 |
| C_RESP | MATR | 501_1000 | 5.0317328377270405 | 81 | 23362 |
| C_RESP | MATR | 1001_plus | 6.07455933932215 | 16 | 7197 |
| P_IID | ISU_ILCC | full | 4.32288742191355 | 142 | 146757 |
| P_IID | ISU_ILCC | 101_200 | 1.470720491857386 | 142 | 14112 |
| P_IID | ISU_ILCC | 201_500 | 3.7568441674720945 | 141 | 39391 |
| P_IID | ISU_ILCC | 501_1000 | 6.9458401668816805 | 115 | 35480 |
| P_IID | ISU_ILCC | 1001_plus | 7.922616068516737 | 46 | 57774 |
| P_IID | MATR | full | 2.6121426310426403 | 103 | 70865 |
| P_IID | MATR | 101_200 | 0.6615945539839602 | 103 | 10300 |
| P_IID | MATR | 201_500 | 2.192915042916548 | 103 | 30006 |
| P_IID | MATR | 501_1000 | 5.038484336555372 | 81 | 23362 |
| P_IID | MATR | 1001_plus | 6.098981038667262 | 16 | 7197 |
| P_ISO | ISU_ILCC | full | 4.313554582973077 | 142 | 146757 |
| P_ISO | ISU_ILCC | 101_200 | 1.4637125287086925 | 142 | 14112 |
| P_ISO | ISU_ILCC | 201_500 | 3.74617788722699 | 141 | 39391 |
| P_ISO | ISU_ILCC | 501_1000 | 6.935147748774161 | 115 | 35480 |
| P_ISO | ISU_ILCC | 1001_plus | 7.92990626524324 | 46 | 57774 |
| P_ISO | MATR | full | 2.6071306860562666 | 103 | 70865 |
| P_ISO | MATR | 101_200 | 0.6510430436640146 | 103 | 10300 |
| P_ISO | MATR | 201_500 | 2.185772486184769 | 103 | 30006 |
| P_ISO | MATR | 501_1000 | 5.039328340165041 | 81 | 23362 |
| P_ISO | MATR | 1001_plus | 6.09905228484422 | 16 | 7197 |
| P_SHUFFLE | ISU_ILCC | full | 4.323300256633239 | 142 | 146757 |
| P_SHUFFLE | ISU_ILCC | 101_200 | 1.4711117000535499 | 142 | 14112 |
| P_SHUFFLE | ISU_ILCC | 201_500 | 3.757713315347936 | 141 | 39391 |
| P_SHUFFLE | ISU_ILCC | 501_1000 | 6.9468683769683475 | 115 | 35480 |
| P_SHUFFLE | ISU_ILCC | 1001_plus | 7.92139849787497 | 46 | 57774 |
| P_FULL | ISU_ILCC | full | 4.3217658452217425 | 142 | 146757 |
| P_FULL | ISU_ILCC | 101_200 | 1.4687831382411467 | 142 | 14112 |
| P_FULL | ISU_ILCC | 201_500 | 3.7547211377412504 | 141 | 39391 |
| P_FULL | ISU_ILCC | 501_1000 | 6.9409496280486165 | 115 | 35480 |
| P_FULL | ISU_ILCC | 1001_plus | 7.92920309037942 | 46 | 57774 |
| SOH_MLP | ISU_ILCC | full | 4.594441388674658 | 142 | 146757 |
| SOH_MLP | ISU_ILCC | 101_200 | 1.5959291758251861 | 142 | 14112 |
| SOH_MLP | ISU_ILCC | 201_500 | 4.487439090095408 | 141 | 39391 |
| SOH_MLP | ISU_ILCC | 501_1000 | 6.704825159243268 | 115 | 35480 |
| SOH_MLP | ISU_ILCC | 1001_plus | 9.007340572450472 | 46 | 57774 |
| FE_R4_L0.001 | ISU_ILCC | full | 4.121122608931971 | 142 | 146757 |
| FE_R4_L0.001 | ISU_ILCC | 101_200 | 1.2525877709546402 | 142 | 14112 |
| FE_R4_L0.001 | ISU_ILCC | 201_500 | 3.643928137640898 | 141 | 39391 |
| FE_R4_L0.001 | ISU_ILCC | 501_1000 | 7.721066679400594 | 115 | 35480 |
| FE_R4_L0.001 | ISU_ILCC | 1001_plus | 7.073925589413746 | 46 | 57774 |
| FE_R4_L0.1 | ISU_ILCC | full | 4.032651029205815 | 142 | 146757 |
| FE_R4_L0.1 | ISU_ILCC | 101_200 | 1.27086560053318 | 142 | 14112 |
| FE_R4_L0.1 | ISU_ILCC | 201_500 | 3.566127342125731 | 141 | 39391 |
| FE_R4_L0.1 | ISU_ILCC | 501_1000 | 7.634465835340645 | 115 | 35480 |
| FE_R4_L0.1 | ISU_ILCC | 1001_plus | 7.226192679904077 | 46 | 57774 |
| FE_R16_L0.001 | ISU_ILCC | full | 4.095748409097621 | 142 | 146757 |
| FE_R16_L0.001 | ISU_ILCC | 101_200 | 1.2546355615560176 | 142 | 14112 |
| FE_R16_L0.001 | ISU_ILCC | 201_500 | 3.625593014418128 | 141 | 39391 |
| FE_R16_L0.001 | ISU_ILCC | 501_1000 | 7.697939518434198 | 115 | 35480 |
| FE_R16_L0.001 | ISU_ILCC | 1001_plus | 7.068446140898311 | 46 | 57774 |
| FE_R16_L0.1 | ISU_ILCC | full | 4.02622863725746 | 142 | 146757 |
| FE_R16_L0.1 | ISU_ILCC | 101_200 | 1.2722384073922384 | 142 | 14112 |
| FE_R16_L0.1 | ISU_ILCC | 201_500 | 3.561739107686366 | 141 | 39391 |
| FE_R16_L0.1 | ISU_ILCC | 501_1000 | 7.624368629134867 | 115 | 35480 |
| FE_R16_L0.1 | ISU_ILCC | 1001_plus | 7.22315848764518 | 46 | 57774 |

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
