# F1 — Future Knee Prefix Predictability Audit

## 结论

严格主分析局部 gate 通过数：**0/8**；跨域 architecture gate：**FAIL**。
本轮只运行线性分类 probe；没有训练新的 forecasting architecture。现有 H0 只重放到已锁定 selected epoch，并通过原状态 hash 核验后冻结。
- **有局部可预测信号，但没有可靠的新增信息证据**：ISU 内 SOH100-only AUROC=0.8222；完整 SOH prefix 没有提高。不能把未通过增量 gate 解释为 knee 完全不可预测。
- **RAW 的条件增量仍不确定**：PCA32 RAW+SOH100 AUROC=0.9111/0.8889（Ridge/Logistic），相对增益=0.0889/0.0667，但95%成对 group-bootstrap CI 分别为[-0.1944,0.4167]/[-0.2222,0.3464]；Logistic 的 inner OOF 增益为负。
- **没有 RAW 可读、H0 不可读的稳定差距**：完整线性 span 中 RAW 比 H0 pooled 的 AUROC 低0.0222/0.0370；PCA32 的比较在两 probe families 间不同向，所有差距 CI 均跨零。主 H0 pooled Ridge 的三个 seed 也有明显变化。
不能据 pooled 分类表现证明域内预测能力，也不能据线性 probe 差距声称 encoder 在信息论意义上丢弃了 knee 信息。

## 数据与冻结协议

- ratio=2.0；F0 标签函数、eligibility、所有阈值和原标签文件 SHA 均一致，逐个复算标签完全相同。
- cohort 仅为 HUST 开发 fold 中已经打开的 ISU source-train/source-validation 样本；没有索引任何新 outer-test row。
- 原 eligible train 121（38 knee/83 non-knee）；剔除与 validation 共享文件名 G 编号的 28 块后，训练 93（30/63），验证 14（5/9），G groups 38/13。G 编号仅用作保守依赖保护，不断言其物理含义。
- 训练/验证 group disjoint；inner 5-fold StratifiedGroupKFold，seed1729；standardization、线性 span、PCA32 在每个 inner-train 内单独拟合。
- Logistic/Ridge，各五个相同预注册正则强度，inner-fold AUROC 选强度，tie 选更强正则；验证标签不参与 probe selection。
- FULL_LINEAR_SPAN 为标准化训练 Gram 的精确非零特征空间，保留 L2 线性 predictor 的完整训练 span；非随机投影。PCA32 是提前注册的读出容量敏感性。两者必须同时报告，不能看验证后挑一种作为主结果。
- 增量敏感性另将 PCA32 RAW/H0 与显式 SOH100 拼接，两块等比例归一化；用于检查对 scalar-state baseline 的新增信息。
- 主 frozen H0 来自 ISU-held fold，原 forecasting 训练和 checkpoint selection 完全没见过 ISU future labels；其他三个 in-source encoder contexts 仅作敏感性，因为原本已使用 ISU train/val forecasting labels。
- 二分类 probe 本身用已有 ISU source-train 标签拟合，回答域内 representation readout 问题；这不是 unseen-domain zero-shot knee classifier 的验收。
- RAW/SOH 静态 probe 确定性拟合一次；三个 H0 seed 只表征冻结 encoder 的变异，不把同一批验证电池算作三份独立样本。
- 成对 2048 次 filename-G group bootstrap，各 encoder seed 共享同一次重抽样；另报 battery bootstrap 作为敏感性。没有独立 confirmation cohort，也没有对多个预注册读出做事后赢家选择。

## Dataset identity 混杂

| Source fold | Dataset-only pooled AUROC | ISU 内 AUROC |
|---|---:|---:|
| HUST | 0.9588 | 0.5000 |
| ISU_ILCC | 1.0000 | 不在 source cohort |
| RWTH | 0.9531 | 0.5000 |
| MATR | 0.9490 | 0.5000 |

dataset-only 使用 source-train 的 Laplace-smoothed label prior，在现有 source-validation 评价。ISU 内 ID 是常数，不能排序；主分析完全在同 dataset 内拟合与评价。

## 主比较：ISU-held H0，无 ISU forecasting label exposure

AUROC/AP 为三 encoder seed 的均值（静态 feature 只拟合一次）；CI 是相对 SOH100 的成对 AUROC 差，非 MAPE 或百分点。

| 输入 | 读出 | Probe | AUROC | AP | ΔAUROC vs SOH100 | G-bootstrap 95% CI | Δ inner OOF AUROC |
|---|---|---|---:|---:|---:|---|---:|
| SOH100 | FULL | Ridge | 0.8222 | 0.7433 | 0 | — | 0 |
| SOH100 | FULL | Logistic | 0.8222 | 0.7433 | 0 | — | 0 |
| SOH_prefix | FULL | Ridge | 0.8000 | 0.7342 | -0.0222 | [-0.1333, 0.0000] | 0.0058 |
| SOH_prefix | FULL | Logistic | 0.8000 | 0.7342 | -0.0222 | [-0.1333, 0.0000] | 0.0053 |
| RAW_native | FULL | Ridge | 0.7556 | 0.7833 | -0.0667 | [-0.5833, 0.3778] | 0.0444 |
| RAW_native | FULL | Logistic | 0.6889 | 0.7569 | -0.1333 | [-0.7729, 0.3704] | -0.0466 |
| H0_pooled | FULL | Ridge | 0.7778 | 0.7597 | -0.0444 | [-0.3519, 0.1778] | 0.0720 |
| H0_pooled | FULL | Logistic | 0.7259 | 0.6988 | -0.0963 | [-0.6019, 0.2778] | 0.0561 |
| H0_tokens | FULL | Ridge | 0.7778 | 0.7128 | -0.0444 | [-0.4074, 0.2407] | 0.0758 |
| H0_tokens | FULL | Logistic | 0.6963 | 0.6709 | -0.1259 | [-0.6340, 0.1990] | 0.0675 |
| SOH100 | PCA32 | Ridge | 0.8222 | 0.7433 | 0 | — | 0 |
| SOH100 | PCA32 | Logistic | 0.8222 | 0.7433 | 0 | — | 0 |
| SOH_prefix | PCA32 | Ridge | 0.8000 | 0.7342 | -0.0222 | [-0.1333, 0.0000] | 0.0058 |
| SOH_prefix | PCA32 | Logistic | 0.8000 | 0.7342 | -0.0222 | [-0.1333, 0.0000] | 0.0053 |
| RAW_native | PCA32 | Ridge | 0.8444 | 0.8333 | 0.0222 | [-0.3889, 0.3954] | 0.0333 |
| RAW_native | PCA32 | Logistic | 0.7333 | 0.7769 | -0.0889 | [-0.6667, 0.3778] | -0.0487 |
| H0_pooled | PCA32 | Ridge | 0.8667 | 0.8271 | 0.0444 | [-0.2407, 0.3333] | 0.0723 |
| H0_pooled | PCA32 | Logistic | 0.7259 | 0.6988 | -0.0963 | [-0.6019, 0.2778] | 0.0557 |
| H0_tokens | PCA32 | Ridge | 0.8074 | 0.7422 | -0.0148 | [-0.3256, 0.2519] | 0.0818 |
| H0_tokens | PCA32 | Logistic | 0.6963 | 0.6709 | -0.1259 | [-0.6340, 0.1990] | 0.0681 |

## 条件增量：PCA32 + 显式 SOH100

| 输入 | Probe | AUROC | ΔAUROC | G-bootstrap 95% CI | Δ inner OOF AUROC |
|---|---|---:|---:|---|---:|
| RAW_native + SOH100 | RidgeClassifier | 0.9111 | 0.0889 | [-0.1944, 0.4167] | 0.0212 |
| RAW_native + SOH100 | LogisticRegression | 0.8889 | 0.0667 | [-0.2222, 0.3464] | -0.0312 |
| H0_pooled + SOH100 | RidgeClassifier | 0.7481 | -0.0741 | [-0.2778, 0.0519] | 0.0422 |
| H0_pooled + SOH100 | LogisticRegression | 0.7556 | -0.0667 | [-0.2037, 0.0000] | 0.0242 |
| H0_tokens + SOH100 | RidgeClassifier | 0.7185 | -0.1037 | [-0.4253, 0.1037] | 0.0499 |
| H0_tokens + SOH100 | LogisticRegression | 0.7185 | -0.1037 | [-0.3611, 0.0361] | 0.0342 |

## RAW 与 frozen H0 差距

| 读出 | Probe | RAW − H0 pooled AUROC | G-bootstrap 95% CI |
|---|---|---:|---|
| FULL_LINEAR_SPAN | RidgeClassifier | -0.0222 | [-0.3333, 0.2438] |
| FULL_LINEAR_SPAN | LogisticRegression | -0.0370 | [-0.5987, 0.3272] |
| PCA32_LINEAR_SPAN | RidgeClassifier | -0.0222 | [-0.1944, 0.1111] |
| PCA32_LINEAR_SPAN | LogisticRegression | 0.0074 | [-0.5894, 0.4213] |

## Frozen H0 seed 稳定性

| 主 H0 seed | pooled FULL Ridge | pooled FULL Logistic | pooled PCA32 Ridge | pooled PCA32 Logistic |
|---|---:|---:|---:|---:|
| 42 | 0.6222 | 0.7111 | 0.8889 | 0.7111 |
| 2024 | 0.9111 | 0.7556 | 0.9111 | 0.7556 |
| 3407 | 0.8000 | 0.7111 | 0.8000 | 0.7111 |

## In-source encoder 敏感性

这些 encoder 曾用 ISU future labels 训练/选 checkpoint，不能用于支持 fresh-domain confirmation；仍使用完全相同 group-disjoint probe cohort 与 train-only probe selection。

| Encoder context | pooled FULL Ridge | pooled FULL Logistic | pooled PCA32 Ridge | pooled PCA32 Logistic |
|---|---:|---:|---:|---:|
| HUST | 0.8444 | 0.8000 | 0.8519 | 0.8000 |
| RWTH | 0.7407 | 0.7333 | 0.7556 | 0.7333 |
| MATR | 0.7481 | 0.7926 | 0.7407 | 0.7926 |

## 冻结 gate 与证据边界

| Gate | 检查 | 结果 |
|---|---|---|
| Broad | mixed_validation_domains_at_least_3 | FAIL |
| Broad | distinct_positive_batteries_at_least_15 | FAIL |
| Broad | local_predictability_gate_passes | FAIL |
| Broad | RAW_beats_H0_both_families | FAIL |
| Broad | RAW_H0_group_CI95_lower_positive | FAIL |
| Broad | RAW_H0_gain_all_three_encoder_seeds | FAIL |
| Broad | PCA32_capacity_sensitivity_same_positive_sign | FAIL |

详细局部每项失败原因见 `LOCAL_PREDICTABILITY_GATES.json`。同域可比较 validation 仅 ISU 一个域、5 个正例；重复 encoder seeds 不增加独立 battery/domain 数量。
冻结 knee 标签在其它 source datasets 几乎为单类；这属于 outcome support / identifiability 限制，域身份调节或更复杂的 classifier 不能补出缺少的域内对照。
F0 已用这批 validation 进行 failure-mode discovery，本轮属于 follow-up diagnostic，不能当作全新 held-out confirmation。标签还依赖 future observation endpoint，不能把 operational knee proxy 等同于真实电化学机制。

## 优势、风险与置信度

- 优势：完整冻结标签；同域 group-disjoint 对比；主 H0 没见过 ISU forecasting labels；正则只用 probe-train 内 CV；原 state hash 和输入字段可追溯。
- 风险：单域、验证正例只有5个；早期 SOH、实验条件、future observation support 仍可能有共同原因；线性可读性不是信息论可辨识性。多种读出的探索不能替代独立 confirmation。
- 高置信：本轮 engineering provenance、标签冻结、dataset-only confounding 及 gate 检查的事实；低置信：跨 domain 泛化或 encoder 丢弃了 knee 信息的机制结论。

## 复现与交付

```powershell
& D:/Anaconda/envs/tslib/python.exe scripts/run_f1_knee_prefix_predictability.py --phase all
& D:/Anaconda/envs/tslib/python.exe scripts/finalize_f1_knee_prefix_predictability.py
```

- 完成 158 个预注册线性 probe artifacts，12/12 原 H0 selected state exact recovery；没有保存新 forecasting checkpoints、native RAW 或 full-token 巨大数组。
- 保存128维 pooled features、split/label manifest、inner CV 全 trace、OOF/validation predictions、bootstrap计划、selected state/feature SHA、completion audit。
- `.gitattributes` 对本轮锁文件、正式 artifacts/report 与原 F0 label CSV 禁止自动换行转换，以保留记录时的 SHA 原始字节。原 F0 CSV 仅恢复 Git 中的原始 CRLF 字节，解析后的所有列、行、标签均不变；未改 knee definition。
- 标准化/PCA必须仅在每次训练子集拟合，见 [scikit-learn 官方防泄漏说明](https://github.com/scikit-learn/scikit-learn/blob/main/doc/common_pitfalls.rst)。RidgeClassifier 定义见 [官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeClassifier.html)。

## 拓展思考

下一步的有效增量首先是独立 mixed-regime domain 与足量正负验证电池，而非新增预测模块。本轮 gate 未通过时，不据此启动 precursor-preserving architecture。

## 你可能想知道

为什么 pooled AUROC 高还不能造网络：dataset identity 本身就能预测 operational knee prevalence；只有域内相对 SOH100 的可靠增量，才接近所需 prefix-specific evidence。
