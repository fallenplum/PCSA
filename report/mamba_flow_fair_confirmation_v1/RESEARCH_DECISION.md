# Mamba–Flow 公平确认：本轮研究决定

**12/12 个新训练轨迹完成；旧结果保留，本轮没有恢复 EPO 或增加新模型。**

## 已修正什么，尚未隔离什么

三方法从各自原 seed42 初始化，统一有效 batch32、最多4000次成功更新、每100次成功更新完整源验证。future和anchor均为encoded MSE权重1，按各自有效支持分母计算。实际旧B0原本返回encoded值，直接沿用，不重复转换。1500次更新验证清空早停计数，之后10次连续验证不改善停止；第一次100-update验证起参与选模。

保留原VIQ、原四LODO、原scaler、原V1.1标签和容量支持；无SOH100或metadata输入，无输出裁剪、偏移校准或逐域选赢家。公共预算一致不等于相同FLOPs或收敛：原Direct/Flow头、参数量、学习率、dropout、BMF训练期辅助、FP32/FP16差异仍在。这是端到端系统确认，不是attention/SSM的因果消融。

## 实际训练与预算约束

| context | 方法 | 成功更新 | 尝试 | AMP跳过 | 选中update | 停止原因 | 选中源点MAPE% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | B0-FAIR | 4000 | 4000 | 0 | 3000 | PATIENCE10_AFTER1500 | 1.745689 |
| HUST | CPTransformer-VIQ-FAIR | 3800 | 3801 | 1 | 2800 | PATIENCE10_AFTER1500 | 2.421797 |
| HUST | BatteryMFormer-VIQ-FAIR | 2600 | 2601 | 1 | 1600 | PATIENCE10_AFTER1500 | 2.270439 |
| RWTH | B0-FAIR | 4000 | 4000 | 0 | 3700 | UPDATE_CAP | 2.080069 |
| RWTH | CPTransformer-VIQ-FAIR | 3700 | 3701 | 1 | 2700 | PATIENCE10_AFTER1500 | 2.466574 |
| RWTH | BatteryMFormer-VIQ-FAIR | 2800 | 2801 | 1 | 1800 | PATIENCE10_AFTER1500 | 2.285011 |
| ISU_ILCC | B0-FAIR | 3300 | 3300 | 0 | 2300 | PATIENCE10_AFTER1500 | 1.720785 |
| ISU_ILCC | CPTransformer-VIQ-FAIR | 2800 | 2802 | 2 | 1800 | PATIENCE10_AFTER1500 | 1.944309 |
| ISU_ILCC | BatteryMFormer-VIQ-FAIR | 3300 | 3301 | 1 | 2300 | PATIENCE10_AFTER1500 | 1.590619 |
| MATR | B0-FAIR | 2600 | 2600 | 0 | 1600 | PATIENCE10_AFTER1500 | 2.170649 |
| MATR | CPTransformer-VIQ-FAIR | 3700 | 3702 | 2 | 2700 | PATIENCE10_AFTER1500 | 2.462334 |
| MATR | BatteryMFormer-VIQ-FAIR | 2900 | 2901 | 1 | 1900 | PATIENCE10_AFTER1500 | 2.161190 |

达到4000只表示预算用尽，不能称已收敛。每个单元选中点距离上限的实际差值、样本呈现量、恢复计数、耗时和显存记录见台账；恢复调用计时不冒充总墙钟。

## 统一主结果

### SOURCE_VAL_PRIMARY

| 方法 | 域/context等权MAPE% | native MAE | 电池宏RMSE | 电池/出现等权MAPE% | 电池/出现等权MAE |
| --- | --- | --- | --- | --- | --- |
| B0-FAIR | 1.953202 | 0.017276 | 0.021892 | 1.975253 | 0.017585 |
| CPTransformer-VIQ-FAIR | 2.044090 | 0.018124 | 0.023199 | 2.131844 | 0.019063 |
| BatteryMFormer-VIQ-FAIR | 1.959592 | 0.017418 | 0.022129 | 2.090428 | 0.018721 |

### TARGET_TEST_HISTORICALLY_EXPOSED

| 方法 | 域/context等权MAPE% | native MAE | 电池宏RMSE | 电池/出现等权MAPE% | 电池/出现等权MAE |
| --- | --- | --- | --- | --- | --- |
| B0-FAIR | 9.400369 | 0.087803 | 0.092847 | 10.733562 | 0.098510 |
| CPTransformer-VIQ-FAIR | 12.431064 | 0.113802 | 0.121241 | 9.385987 | 0.085570 |
| BatteryMFormer-VIQ-FAIR | 9.723604 | 0.090149 | 0.096115 | 8.705400 | 0.079933 |

源验证191次出现只来自56个不同提供ID，不能当191块独立电池。目标337块来自四个历史曝光困难来源，不能称十域平均或新盲测。主表域等权不被电池等权替换。

### 目标逐域与反向排序

| 目标来源 | 方法 | 电池数 | MAPE% | MAE | RMSE | 有符号偏差 |
| --- | --- | --- | --- | --- | --- | --- |
| HUST | B0-FAIR | 44 | 9.676999 | 0.098386 | 0.105233 | -0.096149 |
| HUST | CPTransformer-VIQ-FAIR | 44 | 17.025287 | 0.172162 | 0.184335 | -0.172035 |
| HUST | BatteryMFormer-VIQ-FAIR | 44 | 11.829905 | 0.121004 | 0.133826 | -0.118462 |
| RWTH | B0-FAIR | 48 | 1.674357 | 0.014454 | 0.017419 | 0.008393 |
| RWTH | CPTransformer-VIQ-FAIR | 48 | 22.108935 | 0.186867 | 0.189275 | 0.186867 |
| RWTH | BatteryMFormer-VIQ-FAIR | 48 | 11.168393 | 0.094925 | 0.096471 | 0.094925 |
| ISU_ILCC | B0-FAIR | 142 | 10.443360 | 0.092889 | 0.100052 | 0.001803 |
| ISU_ILCC | CPTransformer-VIQ-FAIR | 142 | 6.716991 | 0.061181 | 0.067494 | -0.022423 |
| ISU_ILCC | BatteryMFormer-VIQ-FAIR | 142 | 6.149255 | 0.055288 | 0.060380 | 0.007982 |
| MATR | B0-FAIR | 103 | 15.806760 | 0.145484 | 0.148685 | 0.145484 |
| MATR | CPTransformer-VIQ-FAIR | 103 | 3.873042 | 0.034996 | 0.043858 | 0.008927 |
| MATR | BatteryMFormer-VIQ-FAIR | 103 | 9.746863 | 0.089377 | 0.093785 | 0.087556 |

HUST/RWTH与ISU/MATR是否仍反向，必须按上表全部域判断；不因某域难而删除它。旧B0/B1和旧适配结果单列HISTORICAL_REFERENCE.csv，不代替新runner下B0-FAIR。

### SOURCE_VAL_PRIMARY：近远端与逐电池

| 方法 | 窗口 | 支持出现数 | MAPE% | MAE |
| --- | --- | --- | --- | --- |
| B0-FAIR | near | 191 | 1.185392 | 0.010941 |
| B0-FAIR | far1000 | 122 | 2.630605 | 0.022846 |
| CPTransformer-VIQ-FAIR | near | 191 | 1.355098 | 0.012562 |
| CPTransformer-VIQ-FAIR | far1000 | 122 | 3.215849 | 0.027697 |
| BatteryMFormer-VIQ-FAIR | near | 191 | 1.305856 | 0.012174 |
| BatteryMFormer-VIQ-FAIR | far1000 | 122 | 3.008833 | 0.025929 |

| context | B0-FAIR对照 | 配对电池 | B0 MAPE改善 | B0 MAE改善 | MAPE减小百分点 | MAE减小 |
| --- | --- | --- | --- | --- | --- | --- |
| HUST | CPTransformer-VIQ-FAIR | 52 | 29 | 29 | 0.215852 | 0.001874 |
| HUST | BatteryMFormer-VIQ-FAIR | 52 | 35 | 34 | 0.184170 | 0.001746 |
| RWTH | CPTransformer-VIQ-FAIR | 51 | 29 | 28 | 0.090491 | 0.000795 |
| RWTH | BatteryMFormer-VIQ-FAIR | 51 | 34 | 33 | 0.326059 | 0.002788 |
| ISU_ILCC | CPTransformer-VIQ-FAIR | 42 | 21 | 21 | 0.286917 | 0.002506 |
| ISU_ILCC | BatteryMFormer-VIQ-FAIR | 42 | 17 | 16 | -0.071144 | -0.000665 |
| MATR | CPTransformer-VIQ-FAIR | 46 | 18 | 18 | -0.229706 | -0.001782 |
| MATR | BatteryMFormer-VIQ-FAIR | 46 | 21 | 22 | -0.413521 | -0.003302 |

| context | B0-FAIR对照 | 共同支持 | 两端改善 | 近好远差 | 近差远好 | 两端恶化 | 近端MAE减小 | 远端MAE减小 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | CPTransformer-VIQ-FAIR | 33 | 11 | 6 | 10 | 6 | 0.002128 | 0.002210 |
| HUST | BatteryMFormer-VIQ-FAIR | 33 | 14 | 7 | 10 | 2 | 0.004807 | 0.004151 |
| RWTH | CPTransformer-VIQ-FAIR | 32 | 12 | 10 | 4 | 6 | 0.002414 | 0.003951 |
| RWTH | BatteryMFormer-VIQ-FAIR | 32 | 14 | 5 | 6 | 7 | 0.004559 | 0.007310 |
| ISU_ILCC | CPTransformer-VIQ-FAIR | 25 | 8 | 4 | 9 | 4 | 0.002124 | 0.006193 |
| ISU_ILCC | BatteryMFormer-VIQ-FAIR | 25 | 1 | 6 | 13 | 5 | -0.001939 | 0.000096 |
| MATR | CPTransformer-VIQ-FAIR | 32 | 14 | 7 | 8 | 3 | 0.002981 | 0.007048 |
| MATR | BatteryMFormer-VIQ-FAIR | 32 | 11 | 5 | 6 | 10 | 0.000148 | 0.000775 |

### TARGET_TEST_HISTORICALLY_EXPOSED：近远端与逐电池

| 方法 | 窗口 | 支持出现数 | MAPE% | MAE |
| --- | --- | --- | --- | --- |
| B0-FAIR | near | 337 | 8.375253 | 0.082977 |
| B0-FAIR | far1000 | 288 | 10.204466 | 0.094355 |
| CPTransformer-VIQ-FAIR | near | 337 | 9.513690 | 0.092760 |
| CPTransformer-VIQ-FAIR | far1000 | 288 | 16.058741 | 0.146318 |
| BatteryMFormer-VIQ-FAIR | near | 337 | 9.306840 | 0.090922 |
| BatteryMFormer-VIQ-FAIR | far1000 | 288 | 12.225382 | 0.112352 |

| context | B0-FAIR对照 | 配对电池 | B0 MAPE改善 | B0 MAE改善 | MAPE减小百分点 | MAE减小 |
| --- | --- | --- | --- | --- | --- | --- |
| HUST | CPTransformer-VIQ-FAIR | 44 | 44 | 44 | 7.348288 | 0.073776 |
| HUST | BatteryMFormer-VIQ-FAIR | 44 | 42 | 42 | 2.152906 | 0.022619 |
| RWTH | CPTransformer-VIQ-FAIR | 48 | 48 | 48 | 20.434578 | 0.172413 |
| RWTH | BatteryMFormer-VIQ-FAIR | 48 | 48 | 48 | 9.494036 | 0.080471 |
| ISU_ILCC | CPTransformer-VIQ-FAIR | 142 | 44 | 45 | -3.726370 | -0.031708 |
| ISU_ILCC | BatteryMFormer-VIQ-FAIR | 142 | 22 | 24 | -4.294105 | -0.037601 |
| MATR | CPTransformer-VIQ-FAIR | 103 | 4 | 4 | -11.933718 | -0.110488 |
| MATR | BatteryMFormer-VIQ-FAIR | 103 | 0 | 0 | -6.059897 | -0.056107 |

| context | B0-FAIR对照 | 共同支持 | 两端改善 | 近好远差 | 近差远好 | 两端恶化 | 近端MAE减小 | 远端MAE减小 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | CPTransformer-VIQ-FAIR | 44 | 33 | 0 | 11 | 0 | 0.026490 | 0.109952 |
| HUST | BatteryMFormer-VIQ-FAIR | 44 | 27 | 0 | 17 | 0 | 0.005444 | 0.055302 |
| RWTH | CPTransformer-VIQ-FAIR | 48 | 48 | 0 | 0 | 0 | 0.135163 | 0.221254 |
| RWTH | BatteryMFormer-VIQ-FAIR | 48 | 48 | 0 | 0 | 0 | 0.083146 | 0.095878 |
| ISU_ILCC | CPTransformer-VIQ-FAIR | 115 | 35 | 14 | 22 | 44 | -0.006646 | -0.001361 |
| ISU_ILCC | BatteryMFormer-VIQ-FAIR | 115 | 23 | 13 | 22 | 57 | -0.012653 | -0.008648 |
| MATR | CPTransformer-VIQ-FAIR | 81 | 0 | 0 | 2 | 79 | -0.114288 | -0.121995 |
| MATR | BatteryMFormer-VIQ-FAIR | 81 | 0 | 0 | 0 | 81 | -0.043755 | -0.070545 |

近端为提供记录101–200，远端501–1000，不称真实物理循环。不同窗口各自支持表不替代同电池交集，空窗口记NA。完整逐来源、far800及其他原窗口均在固定表保留。

## 四次逐域删除敏感性

| 仅描述删去的评分域 | B0-FAIR对照 | 剩余三域MAPE减小百分点 | 剩余三域MAE减小 |
| --- | --- | --- | --- |
| HUST | CPTransformer-VIQ-FAIR | 1.591497 | 0.010072 |
| HUST | BatteryMFormer-VIQ-FAIR | -0.286656 | -0.004412 |
| RWTH | CPTransformer-VIQ-FAIR | -2.770600 | -0.022806 |
| RWTH | BatteryMFormer-VIQ-FAIR | -2.733699 | -0.023697 |
| ISU_ILCC | CPTransformer-VIQ-FAIR | 5.283049 | 0.045234 |
| ISU_ILCC | BatteryMFormer-VIQ-FAIR | 1.862348 | 0.015661 |
| MATR | CPTransformer-VIQ-FAIR | 8.018832 | 0.071494 |
| MATR | BatteryMFormer-VIQ-FAIR | 2.450945 | 0.021829 |

这不是新划分或重新训练，不能依据它删除主表任何来源。

## 必须回答的研究结论

| 对照 | 源MAPE减小 | 源MAE减小 | 目标MAPE减小 | 目标MAE减小 | 目标改善域数 | 目标恶化域数 | 删除任一单域后仍有同向优势 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPTransformer-VIQ-FAIR | 0.090889 | 0.000848 | 3.030694 | 0.025998 | 2 | 2 | False |
| BatteryMFormer-VIQ-FAIR | 0.006391 | 0.000142 | 0.323235 | 0.002345 | 2 | 2 | False |

**预登记解释类别：AVERAGE_ADVANTAGE_WITH_DOMAIN_RISK_TRADEOFF。** 正数表示B0-FAIR风险较低。若优势缩小或消失，接受更正后的比较；若均值胜但交叉保留，则描述平均风险与域风险取舍；即便方向一致，也只列为有待多seed确认的整体系统优势。

哪些单元受4000上限约束、哪些按patience结束，以上逐行保留，不将预算受限结果写为全架构失败。此次同时修正batch/update与公共起点权重，不能分离二者各自贡献；也没有同前端、同头、同容量的2×2设计。因此优势仍不能全部归因于Mamba内部状态或SSM相对attention。

优势是修复已知优化量/目标尺度混杂，所有方法同一新runner确认且保存逐次验证证据。风险是单seed、历史目标曝光、剩余端到端差异、有限source长时距支持与原5000独立头监督稀疏；同成功更新不等于同计算或同最优。数值和执行事实可由保存预测核验，机制与未见来源普遍优势仍未建立，不承诺论文SOTA或CCF录用。

**本任务到此结束：不补种子、不续训、不改头、不启EPO。** 下一阶段若需要骨干/读出原因，须另立受控机制设计；这里没有提前完成或授权该实验。

独立复算1757134项通过；checkpoint、逐次验证/目标预测、标签、mask、scaler、梯度journal和RNG仅本地保存。远端仅共享代码、配置、测试、聚合报告。
