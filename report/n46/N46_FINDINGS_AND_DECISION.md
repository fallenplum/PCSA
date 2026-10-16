# N46 独立结果解释与停止决定

**结论：STOP_PRIMARY。主候选 P_FULL 未通过额外辅助训练控制，也未通过三个特异性控制。停止自动扩展，不进入六域三种子或 outer/Na/Zn。**

本报告是 S 完成后的独立 CSV/JSON 复算；不改冻结训练源码、旧结果、阈值或主候选。范围仅四个既有 source-internal task、seed2024；共 32 个核心神经 fit、20 个神经强参考 fit、16 个 Ridge task/alpha 解析拟合，inner 合计 415 块物理电池。不是三种子结果或完整 outer LODO。

## 复算与证据身份

本脚本独立读取原始每电池 CSV 重算域均值、七组配对 gate、FE source-validation 配置选择与共同 epoch 主干哈希；与生成的 [SCREEN_SUMMARY.json](SCREEN_SUMMARY.json)、[SCREEN_GATE_COMPARISONS.csv](SCREEN_GATE_COMPARISONS.csv) 逐项一致。每个输入 SHA 绑定于 [N46_INDEPENDENT_REVIEW.json](N46_INDEPENDENT_REVIEW.json)。主表由脚本生成，没有人工填写分数。

| kind | control | mean_gain_pp | positive_domains | worst_harm_pp | gate |
| --- | --- | --- | --- | --- | --- |
| primary | B0_SADT | 0.183912 | 3 | 0.136526 | PASS |
| primary | B1_AUX_SADT | 0.001952 | 3 | 0.000907 | FAIL |
| primary | C_POOL | 0.012720 | 4 | 0.000000 | FAIL |
| primary | C_RESP | 0.010436 | 4 | 0.000000 | FAIL |
| specificity | P_IID | 0.000917 | 3 | 0.001057 | FAIL |
| specificity | P_ISO | -0.003210 | 0 | 0.008211 | FAIL |
| specificity | P_SHUFFLE | 0.000810 | 3 | 0.000890 | FAIL |

配对 bootstrap 的来源为 [SCREEN_PAIRED_BOOTSTRAP.csv](SCREEN_PAIRED_BOOTSTRAP.csv)：当前仅一个 seed，区间是条件于现有训练结果的 domain/battery 重采样，不能代表优化稳定性或普适未知域保证。gate 是研究预算规则，不能与显著性混淆。

## 1. 增益是否超出额外前缀辅助训练？

**没有达到预定的独立增益门槛。** P_FULL 对 B0 的四域平均改善为 0.183912pp；B1 的辅助训练相对 B0 已改善 0.181960pp；P_FULL 相对 B1 仅改善 0.001952pp，低于冻结的 0.03pp 门槛。这是差值分解，不能把总体增益都归功于新适配器。

| dataset | B0_MAPE | B1_MAPE | P_FULL_MAPE | B0_minus_B1_pp | B1_minus_P_FULL_pp |
| --- | --- | --- | --- | --- | --- |
| ISU_ILCC | 4.333926 | 4.326384 | 4.321766 | 0.007541 | 0.004619 |
| MATR | 2.633010 | 2.613112 | 2.610625 | 0.019898 | 0.002487 |
| Stanford_2 | 6.028151 | 5.192131 | 5.190522 | 0.836020 | 0.001609 |
| Tongji | 0.873845 | 1.009465 | 1.010371 | -0.135620 | -0.000907 |

四个 task 中 P_FULL 同一 selected checkpoint 的 base 预测与 B1 每电池 MAPE 完全一致；七个 AUX 组的公共 epoch base hash 也逐项一致，见独立 JSON 的 common_base_paths。B0 没有辅助损失，不要求与它们训练后相同。**因此主干被额外训练目标改变，是本次主要可观察差异；新增修正只有很小的净效果。** 这不证明辅助训练跨 seed 稳定，也不授权把 B1 改名为新主候选。

## 2. 解析上下文是否优于同容量普通响应 MLP？

P_FULL 对 C_RESP 四域方向为正，但均值没有达到主 gate 的 0.03pp；C_POOL 同样未通过。可以报告这个单 seed 下的小幅配对差异，不能说矩阵解析推断已构成独立、实用且稳定的算法收益。具体值及最坏域损害见上表与 [SCREEN_PAIRED_BATTERIES.csv](SCREEN_PAIRED_BATTERIES.csv)。

## 3. 固定锚点相关结构是否超出 IID FE？

**当前不支持。** P_FULL 对 P_IID 的均值未达到 0.01pp 特异性门槛。P_FULL 对 P_ISO 在四域都未胜出；完整各向异性 Gram 解没有表现出比同参数各向同性控制更好的预测价值。不能将工作 R 写成已验证的真实测量协方差，也不能将 GLS 工具本身包装成新算法。

## 4. 正确响应对应是否有独立收益？

**没有达到预定证据标准。** P_FULL 对每个 cutoff 内 roll1 响应的 P_SHUFFLE 差异未达特异性门槛。此控制破坏响应与支持位置对应，不是新的独立电池或随机种子；其结果不能推出电化学因果。

固定权重干预仅供行为解释，不替代上述重新训练消融：

| intervention | macro_MAPE | change_vs_actual_P_FULL_pp |
| --- | --- | --- |
| gamma_zero_and_zero_response | 3.285273 | 0.001952 |
| response_cosine_0.001_encoded | 3.283260 | -0.000061 |
| same_domain_SOH_bin_coeff_exchange | 3.283321 | -0.000000 |

系数交换在同 dataset、0.01 real-SOH100 分箱、当前 batch 内进行；单例不能交换，可移动率见 [SCREEN_EXCHANGE_SUPPORT.csv](SCREEN_EXCHANGE_SUPPORT.csv)。

## 5. 早期支持误差与未来主指标是否一致？

**不一致，不能用支持拟合代替未来预测。** 下表使用原始 P_FULL inner diagnostics 的白化 encoded-SOH MSE：after_fit 是未乘 γ 的解析系数重建，after_deployed_gamma 才是实际幅度。两者必须区分。

| dataset | support_mse_before | support_mse_after_fit | support_mse_after_deployed_gamma | gamma | future_gain_vs_B1_pp |
| --- | --- | --- | --- | --- | --- |
| ISU_ILCC | 0.002349 | 0.001535 | 0.002307 | 0.036049 | 0.004619 |
| MATR | 0.000184 | 0.000042 | 0.000179 | 0.018790 | 0.002487 |
| Stanford_2 | 0.000346 | 0.000326 | 0.000347 | -0.060102 | 0.001609 |
| Tongji | 0.000143 | 0.000065 | 0.000146 | -0.023576 | -0.000907 |

未缩放解析拟合在四域平均都降低支持误差，但并未对应实用未来增益。Stanford_2 的负 γ 使部署后的支持 MSE 略高于 before，未来 MAPE 却略有改善；Tongji 的部署支持误差与未来 MAPE 均变差。这说明“支持回合最小二乘能拟合”不能推出“同一方向在长未来有用”。本结论只针对当前回合、函数族和单 seed。

## 6. 哪些域、时段、电池受损，是否集中于病态支持或外推？

四域均值中 Tongji 是 P_FULL 相对 B0 和 B1 的受损域。逐电池仍须完整保留，不能只展示平均正向域：

| control | dataset | batteries | harmed | worst_battery_harm_pp |
| --- | --- | --- | --- | --- |
| B0_SADT | ISU_ILCC | 142 | 65 | 0.302302 |
| B0_SADT | MATR | 103 | 14 | 0.081715 |
| B0_SADT | Stanford_2 | 101 | 0 | 0.000000 |
| B0_SADT | Tongji | 69 | 57 | 0.322710 |
| B1_AUX_SADT | ISU_ILCC | 142 | 63 | 0.071680 |
| B1_AUX_SADT | MATR | 103 | 17 | 0.002107 |
| B1_AUX_SADT | Stanford_2 | 101 | 5 | 0.000225 |
| B1_AUX_SADT | Tongji | 69 | 49 | 0.016520 |

相对 B1 最受损的八块电池（按同一主指标差值排序，属于事后诊断）：

| dataset | battery_id | gain_pp | candidate_MAPE | observed_future_valid_points | regularized_gram_condition | effective_df |
| --- | --- | --- | --- | --- | --- | --- |
| ISU_ILCC | ISU-ILCC_G10C3.pkl | -0.071680 | 3.079255 | 480 | 3.815126 | 1.186509 |
| ISU_ILCC | ISU-ILCC_G10C2.pkl | -0.053640 | 4.503540 | 728 | 3.875564 | 1.180510 |
| ISU_ILCC | ISU-ILCC_G61C3.pkl | -0.033475 | 2.515728 | 485 | 3.917443 | 1.184810 |
| ISU_ILCC | ISU-ILCC_G13C1.pkl | -0.029120 | 2.188036 | 444 | 3.710276 | 1.181924 |
| ISU_ILCC | ISU-ILCC_G54C4.pkl | -0.027823 | 11.520994 | 2898 | 3.931022 | 1.180143 |
| ISU_ILCC | ISU-ILCC_G33C3.pkl | -0.023675 | 12.823641 | 2556 | 3.992384 | 1.171825 |
| ISU_ILCC | ISU-ILCC_G40C4.pkl | -0.022531 | 11.659438 | 2578 | 4.067152 | 1.152931 |
| ISU_ILCC | ISU-ILCC_G61C2.pkl | -0.019759 | 3.631366 | 955 | 4.059415 | 1.161308 |

逐域四时段的完整结果见 [N46_HORIZON_HARM_REVIEW.csv](N46_HORIZON_HARM_REVIEW.csv)；逐电池见 [N46_BATTERY_HARM_REVIEW.csv](N46_BATTERY_HARM_REVIEW.csv)。不同段有不同标签支持集，空段不是零误差。

| dataset | segment | batteries | valid_points | mean_gain_pp | harmed_batteries |
| --- | --- | --- | --- | --- | --- |
| ISU_ILCC | 101_200 | 142 | 14112 | 0.003758 | 61 |
| ISU_ILCC | 201_500 | 141 | 39391 | 0.006448 | 52 |
| ISU_ILCC | 501_1000 | 115 | 35480 | 0.011146 | 37 |
| ISU_ILCC | 1001_plus | 46 | 57774 | -0.011245 | 36 |
| MATR | 101_200 | 103 | 10300 | 0.005176 | 0 |
| MATR | 201_500 | 103 | 30006 | 0.003466 | 20 |
| MATR | 501_1000 | 81 | 23362 | -0.000315 | 43 |
| MATR | 1001_plus | 16 | 7197 | -0.000343 | 8 |
| Stanford_2 | 101_200 | 101 | 10100 | -0.001760 | 98 |
| Stanford_2 | 201_500 | 101 | 30160 | 0.002254 | 3 |
| Stanford_2 | 501_1000 | 96 | 21929 | 0.002097 | 9 |
| Stanford_2 | 1001_plus | 7 | 351 | -0.005847 | 7 |
| Tongji | 101_200 | 69 | 6882 | -0.001387 | 52 |
| Tongji | 201_500 | 67 | 11679 | -0.000338 | 48 |
| Tongji | 501_1000 | 1 | 80 | 0.001810 | 0 |
| Tongji | 1001_plus | 0 | 0 | NA | 0 |

正则化 Gram 条件数与有效自由度来自实际 diagnostics，而不是把 rank=4 当成四维信息已充分辨识：

| dataset | effective_df_mean | regularized_condition_min | regularized_condition_max | correction_RMS_real_SOH |
| --- | --- | --- | --- | --- |
| ISU_ILCC | 1.186108 | 3.668063 | 4.124112 | 0.000227 |
| MATR | 0.888107 | 3.375762 | 4.106140 | 0.000055 |
| Stanford_2 | 0.755162 | 3.433199 | 4.437875 | 0.000047 |
| Tongji | 0.694361 | 1.558793 | 2.545898 | 0.000052 |

本次没有证据将失败归因为数值求解崩溃。条件数、自由度、响应 RMS、未来合法标签点数与受损的域内 Spearman 关系仅列作 [事后描述性关联](N46_EXPLORATORY_ASSOCIATIONS.csv)，没有进行阈值搜索或形成确认性因果检验。未来合法点数只是支持长度代理，不等于真正 EOL 或最大外推距离；工况没有新增可识别观测，不能据 dataset 差异断言温度、倍率或化学机理造成受损。原 128-query 网格短段信息维度有限的结构风险仍在，但不能由此事后重定义成功条件。

## 7. 相对强 SOH-only、FE 和完整 BMF 是否仍有价值？

| variant | domain_macro_MAPE | gain_of_P_FULL_pp | domains_P_FULL_better | role |
| --- | --- | --- | --- | --- |
| SOH_MLP | 2.827864 | -0.455457 | 2 | current screen reference |
| FE_ANCHOR_SELECTED | 2.923247 | -0.360074 | 1 | current screen reference |
| RIDGE | 3.269711 | -0.013610 | 1 | current screen reference |
| BatteryMFormer_N44_M0 | 3.125566 | -0.157755 | 1 | historical non optimizer/loss matched |

P_FULL 没有在这轮四域均值上超过这些强参考；不能因对 B0 较好便宣布新论文模型成功。SOH-only MLP 和 FE 只需 SOH，说明本轮复杂 RAW 响应适配没有展示稳定的必要性；这不等于 RAW 在所有任务无信息。Ridge 的域间差异同样保留。

FE 四配置逐 task 仅用 source-validation 选择，本脚本已从源验证每电池 CSV 重新计算确认，未按 inner 最低分挑选：

| dataset | selected_variant | source_validation_MAPE | inner_MAPE |
| --- | --- | --- | --- |
| ISU_ILCC | FE_R16_L0.1 | 2.488759 | 4.026229 |
| MATR | FE_R16_L0.001 | 2.416931 | 3.476847 |
| Stanford_2 | FE_R16_L0.001 | 3.195563 | 3.293764 |
| Tongji | FE_R4_L0.001 | 3.046802 | 0.896148 |

FE-ANCHOR 是公开披露的任务适配，不是原论文完整 benchmark 重现。历史 N44 M0 是完整原生 BatteryMFormer，但 optimizer、dense loss 和辅助监督与本轮不同，只作描述性强参考，不能据此作模块因果归因。六个历史 Baseline 没有在本轮全部按新预算重训。

## 8. 实际成本是否包含全部三次前缀 forward？

**包含。** P_FULL 的全部 [SCREEN_INFERENCE_COST.csv](SCREEN_INFERENCE_COST.csv) 行均记录 prefix_forward_calls=3；训练成本也保留同样的 100/50/75 顺序。新增 7,653 参数不是整体推理成本。

实际完成的 P_FULL 匹配路径成本（FP32、warmup=3、repeat=10；只代表本机测量条件）：

| dataset | batch_size | prefix_forward_calls | latency_ms | batteries_per_second |
| --- | --- | --- | --- | --- |
| ISU_ILCC | 1 | 3 | 20.315550 | 49.223378 |
| ISU_ILCC | 32 | 3 | 19.771300 | 1618.507635 |
| MATR | 1 | 3 | 19.112710 | 52.321204 |
| MATR | 32 | 3 | 16.856760 | 1898.348200 |
| Stanford_2 | 1 | 3 | 16.215040 | 61.671140 |
| Stanford_2 | 32 | 3 | 19.436190 | 1646.413212 |
| Tongji | 1 | 3 | 17.561220 | 56.943652 |
| Tongji | 32 | 3 | 17.834390 | 1794.286208 |

原表中 B0/B1/C_POOL 也执行匹配的三回合路径，不能拿这张表掩盖部署时它们只需 K100 的事实。必要部署路径与匹配路径的区别见 [资源口径附件](INFERENCE_COST_SCOPE.md)。额外“必要部署一次编码 vs 匹配三次编码”的测量被 Windows WDDM 进程守卫阻止，**必要部署延迟没有测得，不能宣称完成 64 行测量**；失败回执保留。这里只使用正式 Runner 实际完成的匹配路径成本，不虚构部署加速比；P_FULL 确实还需要额外两个支持 prefix 编码。

## 9. 是否存在训练内与未知域响应分布差异？

**有明显的描述性差异，程度随 held-out 域变化。** 下表为每电池 response RMS 的角色内均值，单位 encoded SOH，使用各角色自身所有电池；source-train/validation 的 dataset 组成与 inner 不同，不能把均值差异直接解释为因果性噪声或纯泛化误差。

| dataset | train_RMS | source_val_RMS | inner_RMS | inner_train_ratio |
| --- | --- | --- | --- | --- |
| ISU_ILCC | 0.008727 | 0.011101 | 0.043981 | 5.039470 |
| MATR | 0.008956 | 0.009797 | 0.014101 | 1.574450 |
| Stanford_2 | 0.019255 | 0.020274 | 0.013591 | 0.705844 |
| Tongji | 0.021181 | 0.020987 | 0.009999 | 0.472071 |

中位数与 90% 分位数见 [N46_RESPONSE_SHIFT_REVIEW.csv](N46_RESPONSE_SHIFT_REVIEW.csv)。它们提示响应适配面临分布迁移，不能从该事后观察直接选择新正则或宣称已找到下一模块。

## 10. 当前证据支持什么？

**支持的事实：** 工程接口/精度合同已落实、零启动与分离优化路径可复核；前缀辅助训练在本轮对部分域有明显影响；函数修正总体很小，且对当前强参考没有形成稳定必要性。

**不支持的 Claim：** 锚点 GLS 有独立实用收益、正确响应时间对应是必要机制、各向异性解析 Gram 优于同参数控制、N46 已形成跨种子/全 LODO 的新 SOTA 或 CCF B/A 算法创新。原理来源及限制见 [文献复核](N46_LITERATURE_VERIFICATION.md)：FE/ALPaCA 的函数空间与在线线性推断、LANP 的个体化电池预测均为明确先例。

**科研决定：STOP。** 不改名推广 P_ISO，不调 β/ridge/cutoff 补救，不自动扩展六域三种子/outer。保留全部负结果，向用户交付后再讨论后续研究。

## 优势、局限与置信度

**优势：** 相同信息、主干、参数控制与跨版本哈希证据能把 B0 的总体提升与新增适配净收益拆开；负控制直接否证了强机制叙事。

**局限：** 只有四个有历史开发暴露的内部域和一个 seed；小差值不能说明跨 seed 稳定性；响应统计与受损关联是事后描述，非机制因果。没有电化学辨识或未经验证的概率后验结论。

**置信度：高（工件计数、配对数值、冻结 gate 的停止决定）；对未知域、其他 seed 或全部函数适配方法的普适结论不作保证。**

## 拓展思考

这轮最有信息量的是“额外前缀任务改变主干，但解析修正及其特异性几乎不增加价值”的区分；不能把这两件事合并为适配机制成功。

## 你可能想知道

不同 selected epoch 原本可能混入模型选择差异；本轮 P_FULL selected-base 与 B1 的逐电池预测指标恰好完全相同，增强了净修正很小的判断，但仍不能替代多种子证据。
