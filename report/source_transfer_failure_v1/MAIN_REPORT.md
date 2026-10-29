# 来源迁移失效与有效信息边界：完整报告

**主要决定：NO_JUSTIFIED_ARCHITECTURE_NEXT。** 先处理可观测条件与测量/任务合同、样本和协议覆盖，规划真正未暴露验证；保留Ridge/GRU/Flow，不再扩容QSR。

本轮P0→P1→P2是有限来源差异诊断，不提出新网络。所有旧报告、权重、QSR停止记录和负结果保留；来源分开，不能用跨来源均值或最佳子样本掩盖反例。

## 执行、来源身份与费用

执行锁SHA256 af02ef3a4a512ed9cad8cf408e234c1ca4c5bd3109b3aa7dc337361eafd04884；预分析规则SHA256 0e662af22ee218405fd15ab8bc98db35fc34ed40fb1ed493db867af1ef766f08。

| new_Ridge_grids | registered_grid_maximum | terminal_grid_receipts | completed_grids | failed_or_limited_grids | not_started_grids | preprocessor_contexts | actual_eigh_factorizations | query_rhs_solves | Ridge_grid_fit_attempts | uncertain_terminal_fit_units | alpha_candidates_in_fitted_grids | new_neural_training | physical_optimizer_updates | outer_evaluations | P0_scored_old_prediction_archives | old_selected_coefficient_replays |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 16 | 16 | 16 | 0 | 0 | 8 | 772 | 13284 | 16 | [] | 144 | 0 | 0 | 0 | 48 | 8 |

P1为G1/G2×4个固定subset seed×S/RAW，最多16个九alpha确定性网格，8个共享预处理context。新网格不是神经训练，EIGH和query RHS单列；P0旧系数预测重放不等于新增拟合/重选。失败/UNAVAILABLE不得用其他来源或重训暗中补齐。

| 出处 | 状态 | 文档 | roles | 旧系数 | 旧selected | 缺失 |
| --- | --- | --- | --- | --- | --- | --- |
| SOURCE_ARTIFACTS | COMPLETE | 30 | 12 | 16 | 64 | 0 |

完整字段及任务路径说明见 [SOURCE_CONTRACT](SOURCE_CONTRACT.md)。

## P0：dense观测、实际query监督与评分支持

SOURCE_QUERY_SUPPORT.csv逐128节点列n_train/n_val/n_test，SOURCE_SUPPORT.csv按六个固定坐标段列dense、query和最近节点分母。dense有标签不表示每个dense点参与训练loss；最近query分类也不是该点直接被监督。

| 来源 | G | role | 区间 | 状态 | dense电池 | dense组 | dense点 | canonical节点 | 实际有监督节点 | query电池×节点 | 最近canonical无train支持点 | 超过最大受训query点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ISU_ILCC | G1 | train | 1001_1500 | ESTIMABLE | 31 | 16 | 11415 | 13 | 13 | 298 | 0 | 0 |
| ISU_ILCC | G1 | train | 101_200 | ESTIMABLE | 99 | 30 | 8866 | 3 | 3 | 274 | 0 | 0 |
| ISU_ILCC | G1 | train | 1501_5000 | ESTIMABLE | 21 | 12 | 26104 | 91 | 88 | 674 | 1 | 22 |
| ISU_ILCC | G1 | train | 201_500 | ESTIMABLE | 98 | 30 | 25319 | 8 | 8 | 675 | 0 | 0 |
| ISU_ILCC | G1 | train | 501_800 | ESTIMABLE | 82 | 29 | 17085 | 8 | 8 | 450 | 0 | 0 |
| ISU_ILCC | G1 | train | 801_1000 | ESTIMABLE | 44 | 20 | 6776 | 5 | 5 | 163 | 0 | 0 |
| ISU_ILCC | G1 | val | 1001_1500 | ESTIMABLE | 9 | 3 | 2594 | 13 | 13 | 65 | 0 | 0 |
| ISU_ILCC | G1 | val | 101_200 | ESTIMABLE | 14 | 4 | 1268 | 3 | 3 | 41 | 0 | 0 |
| ISU_ILCC | G1 | val | 1501_5000 | ESTIMABLE | 5 | 2 | 5467 | 91 | 46 | 145 | 0 | 0 |
| ISU_ILCC | G1 | val | 201_500 | ESTIMABLE | 14 | 4 | 3600 | 8 | 8 | 104 | 0 | 0 |
| ISU_ILCC | G1 | val | 501_800 | ESTIMABLE | 12 | 4 | 2645 | 8 | 8 | 72 | 0 | 0 |
| ISU_ILCC | G1 | val | 801_1000 | ESTIMABLE | 9 | 3 | 1687 | 5 | 5 | 45 | 0 | 0 |
| ISU_ILCC | G1 | test | 1001_1500 | ESTIMABLE | 6 | 3 | 2793 | 13 | 13 | 70 | 0 | 0 |
| ISU_ILCC | G1 | test | 101_200 | ESTIMABLE | 29 | 9 | 2661 | 3 | 3 | 81 | 0 | 0 |
| ISU_ILCC | G1 | test | 1501_5000 | ESTIMABLE | 6 | 3 | 5110 | 91 | 51 | 131 | 0 | 0 |
| ISU_ILCC | G1 | test | 201_500 | ESTIMABLE | 29 | 9 | 7088 | 8 | 8 | 185 | 0 | 0 |
| ISU_ILCC | G1 | test | 501_800 | ESTIMABLE | 21 | 9 | 3386 | 8 | 8 | 87 | 0 | 0 |
| ISU_ILCC | G1 | test | 801_1000 | ESTIMABLE | 8 | 4 | 1210 | 5 | 5 | 29 | 0 | 0 |
| ISU_ILCC | G2 | train | 1001_1500 | ESTIMABLE | 36 | 17 | 13531 | 13 | 13 | 347 | 0 | 0 |
| ISU_ILCC | G2 | train | 101_200 | ESTIMABLE | 102 | 30 | 9183 | 3 | 3 | 285 | 0 | 0 |
| ISU_ILCC | G2 | train | 1501_5000 | ESTIMABLE | 26 | 14 | 33169 | 91 | 88 | 859 | 1 | 22 |
| ISU_ILCC | G2 | train | 201_500 | ESTIMABLE | 101 | 30 | 26022 | 8 | 8 | 700 | 0 | 0 |
| ISU_ILCC | G2 | train | 501_800 | ESTIMABLE | 86 | 30 | 17969 | 8 | 8 | 474 | 0 | 0 |
| ISU_ILCC | G2 | train | 801_1000 | ESTIMABLE | 48 | 21 | 7460 | 5 | 5 | 184 | 0 | 0 |
| ISU_ILCC | G2 | val | 1001_1500 | ESTIMABLE | 2 | 1 | 264 | 13 | 6 | 7 | 0 | 0 |
| ISU_ILCC | G2 | val | 101_200 | ESTIMABLE | 12 | 4 | 1071 | 3 | 3 | 30 | 0 | 0 |
| ISU_ILCC | G2 | val | 1501_5000 | NOT_ESTIMABLE | 0 | 0 | 0 | 91 | 0 | 0 | 0 | 0 |
| ISU_ILCC | G2 | val | 201_500 | ESTIMABLE | 12 | 4 | 3284 | 8 | 8 | 89 | 0 | 0 |
| ISU_ILCC | G2 | val | 501_800 | ESTIMABLE | 10 | 4 | 1446 | 8 | 8 | 36 | 0 | 0 |
| ISU_ILCC | G2 | val | 801_1000 | ESTIMABLE | 3 | 2 | 440 | 5 | 5 | 11 | 0 | 0 |
| ISU_ILCC | G2 | test | 1001_1500 | ESTIMABLE | 8 | 4 | 3007 | 13 | 13 | 79 | 0 | 0 |
| ISU_ILCC | G2 | test | 101_200 | ESTIMABLE | 28 | 9 | 2541 | 3 | 3 | 81 | 0 | 0 |
| ISU_ILCC | G2 | test | 1501_5000 | ESTIMABLE | 6 | 3 | 3512 | 91 | 30 | 91 | 0 | 0 |
| ISU_ILCC | G2 | test | 201_500 | ESTIMABLE | 28 | 9 | 6701 | 8 | 8 | 175 | 0 | 0 |
| ISU_ILCC | G2 | test | 501_800 | ESTIMABLE | 19 | 8 | 3701 | 8 | 8 | 99 | 0 | 0 |
| ISU_ILCC | G2 | test | 801_1000 | ESTIMABLE | 10 | 4 | 1773 | 5 | 5 | 42 | 0 | 0 |
| MATR | MG1 | train | 1001_1500 | ESTIMABLE | 5 | 3 | 1587 | 13 | 13 | 41 | 0 | 0 |
| MATR | MG1 | train | 101_200 | ESTIMABLE | 39 | 27 | 3899 | 3 | 3 | 117 | 0 | 0 |
| MATR | MG1 | train | 1501_5000 | ESTIMABLE | 3 | 1 | 1742 | 91 | 19 | 45 | 0 | 12 |
| MATR | MG1 | train | 201_500 | ESTIMABLE | 39 | 27 | 11022 | 8 | 8 | 294 | 0 | 0 |
| MATR | MG1 | train | 501_800 | ESTIMABLE | 25 | 16 | 4500 | 8 | 8 | 116 | 0 | 0 |
| MATR | MG1 | train | 801_1000 | ESTIMABLE | 10 | 6 | 1283 | 5 | 5 | 30 | 0 | 0 |
| MATR | MG1 | val | 1001_1500 | NOT_ESTIMABLE | 0 | 0 | 0 | 13 | 0 | 0 | 0 | 0 |
| MATR | MG1 | val | 101_200 | ESTIMABLE | 6 | 3 | 600 | 3 | 3 | 18 | 0 | 0 |
| MATR | MG1 | val | 1501_5000 | NOT_ESTIMABLE | 0 | 0 | 0 | 91 | 0 | 0 | 0 | 0 |
| MATR | MG1 | val | 201_500 | ESTIMABLE | 6 | 3 | 1800 | 8 | 8 | 48 | 0 | 0 |
| MATR | MG1 | val | 501_800 | ESTIMABLE | 6 | 3 | 1454 | 8 | 8 | 38 | 0 | 0 |
| MATR | MG1 | val | 801_1000 | ESTIMABLE | 3 | 2 | 247 | 5 | 3 | 6 | 0 | 0 |
| MATR | MG1 | test | 1001_1500 | NOT_ESTIMABLE | 0 | 0 | 0 | 13 | 0 | 0 | 0 | 0 |
| MATR | MG1 | test | 101_200 | ESTIMABLE | 10 | 8 | 1000 | 3 | 3 | 30 | 0 | 0 |
| MATR | MG1 | test | 1501_5000 | NOT_ESTIMABLE | 0 | 0 | 0 | 91 | 0 | 0 | 0 | 0 |
| MATR | MG1 | test | 201_500 | ESTIMABLE | 10 | 8 | 2826 | 8 | 8 | 75 | 0 | 0 |
| MATR | MG1 | test | 501_800 | ESTIMABLE | 4 | 2 | 996 | 8 | 8 | 25 | 0 | 0 |
| MATR | MG1 | test | 801_1000 | ESTIMABLE | 1 | 1 | 78 | 5 | 2 | 2 | 0 | 0 |
| MATR | MG2 | train | 1001_1500 | ESTIMABLE | 4 | 2 | 1572 | 13 | 13 | 41 | 0 | 0 |
| MATR | MG2 | train | 101_200 | ESTIMABLE | 39 | 27 | 3899 | 3 | 3 | 117 | 0 | 0 |
| MATR | MG2 | train | 1501_5000 | ESTIMABLE | 3 | 1 | 1742 | 91 | 19 | 45 | 0 | 12 |
| MATR | MG2 | train | 201_500 | ESTIMABLE | 39 | 27 | 10913 | 8 | 8 | 291 | 0 | 0 |
| MATR | MG2 | train | 501_800 | ESTIMABLE | 22 | 13 | 4480 | 8 | 8 | 114 | 0 | 0 |
| MATR | MG2 | train | 801_1000 | ESTIMABLE | 9 | 6 | 1193 | 5 | 5 | 29 | 0 | 0 |
| MATR | MG2 | val | 1001_1500 | NOT_ESTIMABLE | 0 | 0 | 0 | 13 | 0 | 0 | 0 | 0 |
| MATR | MG2 | val | 101_200 | ESTIMABLE | 6 | 4 | 600 | 3 | 3 | 18 | 0 | 0 |
| MATR | MG2 | val | 1501_5000 | NOT_ESTIMABLE | 0 | 0 | 0 | 91 | 0 | 0 | 0 | 0 |
| MATR | MG2 | val | 201_500 | ESTIMABLE | 6 | 4 | 1780 | 8 | 8 | 47 | 0 | 0 |
| MATR | MG2 | val | 501_800 | ESTIMABLE | 5 | 3 | 1249 | 8 | 8 | 33 | 0 | 0 |
| MATR | MG2 | val | 801_1000 | ESTIMABLE | 3 | 2 | 163 | 5 | 1 | 3 | 0 | 0 |
| MATR | MG2 | test | 1001_1500 | ESTIMABLE | 1 | 1 | 15 | 13 | 0 | 0 | 0 | 0 |
| MATR | MG2 | test | 101_200 | ESTIMABLE | 10 | 7 | 1000 | 3 | 3 | 30 | 0 | 0 |
| MATR | MG2 | test | 1501_5000 | NOT_ESTIMABLE | 0 | 0 | 0 | 91 | 0 | 0 | 0 | 0 |
| MATR | MG2 | test | 201_500 | ESTIMABLE | 10 | 7 | 2955 | 8 | 8 | 79 | 0 | 0 |
| MATR | MG2 | test | 501_800 | ESTIMABLE | 8 | 5 | 1221 | 8 | 8 | 32 | 0 | 0 |
| MATR | MG2 | test | 801_1000 | ESTIMABLE | 2 | 1 | 252 | 5 | 5 | 6 | 0 | 0 |

72个MATR尾部零监督query不能直接解释原主test失败；应看原评分点是否落入这些区域及范围内支持数量。覆盖不等于监督充分，不能排除少样本、协议差异或函数学习失配。

## P0：来源/角色/G/seed/窗口/人口的全部风险

风险单位native SOH，误差=.2×encoded误差；先电池后协议组，再来源/G/seed平均风险，RMSE先逐电池开方后同层级平均。不集成预测，不把seed和角色出现次数当独立物理电池。full原主分母保留，固定窗口只描述；JOINT_FIXED使用相同电池看近远端，不替换主表。

ISU_ILCC source-validation RAW数值信息，all/full：Ridge_S_A=0.035679323，Ridge_RAW_A=0.0213111235，control−candidate=0.0143681995。这是来源内验证现象，不是物理归因。

ISU_ILCC source-validation RAW数值信息，all/near：Ridge_S_A=0.0162537929，Ridge_RAW_A=0.0136308759，control−candidate=0.00262291699。这是来源内验证现象，不是物理归因。

ISU_ILCC source-validation RAW数值信息，all/far800：Ridge_S_A=0.063661179，Ridge_RAW_A=0.0315025874，control−candidate=0.0321585916。这是来源内验证现象，不是物理归因。

ISU_ILCC source-validation RAW数值信息，JOINT_FIXED/full：Ridge_S_A=0.0371116324，Ridge_RAW_A=0.0204117389，control−candidate=0.0166998935。这是来源内验证现象，不是物理归因。

ISU_ILCC source-validation Flow预测头，all/full：HierMamba_Direct_A=0.0238773644，HierMamba_Flow_A=0.0174836601，control−candidate=0.00639370428。这是来源内验证现象，不是物理归因。

ISU_ILCC source-validation Flow预测头，all/near：HierMamba_Direct_A=0.0134539465，HierMamba_Flow_A=0.01226491，control−candidate=0.00118903656。这是来源内验证现象，不是物理归因。

ISU_ILCC source-validation Flow预测头，all/far800：HierMamba_Direct_A=0.0423652105，HierMamba_Flow_A=0.0264807891，control−candidate=0.0158844213。这是来源内验证现象，不是物理归因。

ISU_ILCC source-validation Flow预测头，JOINT_FIXED/full：HierMamba_Direct_A=0.0232146137，HierMamba_Flow_A=0.0170187134，control−candidate=0.00619590036。这是来源内验证现象，不是物理归因。

MATR source-validation RAW数值信息，all/full：Ridge_S_A=0.0124651491，Ridge_RAW_A=0.0131190018，control−candidate=-0.000653852729。这是来源内验证现象，不是物理归因。

MATR source-validation RAW数值信息，all/near：Ridge_S_A=0.000376575695，Ridge_RAW_A=0.00116267589，control−candidate=-0.000786100196。这是来源内验证现象，不是物理归因。

MATR source-validation RAW数值信息，all/far800：Ridge_S_A=0.028604784，Ridge_RAW_A=0.0266760014，control−candidate=0.00192878264。这是来源内验证现象，不是物理归因。

MATR source-validation RAW数值信息，JOINT_FIXED/full：Ridge_S_A=0.0137417853，Ridge_RAW_A=0.0141492973，control−candidate=-0.00040751192。这是来源内验证现象，不是物理归因。

MATR source-validation Flow预测头，all/full：HierMamba_Direct_A=0.0209286774，HierMamba_Flow_A=0.0211538531，control−candidate=-0.00022517567。这是来源内验证现象，不是物理归因。

MATR source-validation Flow预测头，all/near：HierMamba_Direct_A=0.00260588523，HierMamba_Flow_A=0.00240724662，control−candidate=0.000198638614。这是来源内验证现象，不是物理归因。

MATR source-validation Flow预测头，all/far800：HierMamba_Direct_A=0.0340177776，HierMamba_Flow_A=0.0353182145，control−candidate=-0.00130043686。这是来源内验证现象，不是物理归因。

MATR source-validation Flow预测头，JOINT_FIXED/full：HierMamba_Direct_A=0.0206539098，HierMamba_Flow_A=0.0209702356，control−candidate=-0.00031632581。这是来源内验证现象，不是物理归因。

| 来源 | role | 模型 | 窗口 | 人口 | G | seed | MAE | RMSE | bias | 电池角色出现次数 | 点角色出现次数 | 不可估split×seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ISU_ILCC | historical_test | HierMamba_Direct_A | far1000 | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0366798126 | 0.0381366336 | 0.013662306 | 80 | 20140 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | far800 | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0369635112 | 0.0383685755 | 0.0138844382 | 80 | 14174 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | full | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0234792941 | 0.0276320654 | 0.00338951995 | 80 | 78424 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | mid | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0244384347 | 0.0265640905 | -0.00191456464 | 80 | 22094 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | near | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0128474454 | 0.0155964315 | -0.00286909821 | 80 | 7346 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | far1000 | all | ["G1", "G2"] | [42, 3407] | 0.0366798126 | 0.0381366336 | 0.013662306 | 80 | 20140 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | far800 | all | ["G1", "G2"] | [42, 3407] | 0.0369635112 | 0.0383685755 | 0.0138844382 | 80 | 14174 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | full | all | ["G1", "G2"] | [42, 3407] | 0.02284205 | 0.0273396437 | 0.0079327014 | 114 | 86966 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | mid | all | ["G1", "G2"] | [42, 3407] | 0.026326189 | 0.0287621892 | 0.00707764954 | 114 | 27578 | 0 |
| ISU_ILCC | historical_test | HierMamba_Direct_A | near | all | ["G1", "G2"] | [42, 3407] | 0.0119869886 | 0.0145766104 | -0.000676988287 | 114 | 10404 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | far1000 | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0267357867 | 0.0285641251 | -0.000395594462 | 80 | 20140 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | far800 | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0266101709 | 0.0283517198 | -0.000415262643 | 80 | 14174 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | full | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0211652301 | 0.0245233947 | -0.00635719732 | 80 | 78424 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | mid | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0218207495 | 0.0233383287 | -0.0132445344 | 80 | 22094 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | near | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0129110185 | 0.0156400519 | -0.00582161269 | 80 | 7346 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | far1000 | all | ["G1", "G2"] | [42, 3407] | 0.0267357867 | 0.0285641251 | -0.000395594462 | 80 | 20140 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | far800 | all | ["G1", "G2"] | [42, 3407] | 0.0266101709 | 0.0283517198 | -0.000415262643 | 80 | 14174 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | full | all | ["G1", "G2"] | [42, 3407] | 0.0195905632 | 0.0233939577 | -0.0009896593 | 114 | 86966 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | mid | all | ["G1", "G2"] | [42, 3407] | 0.021315083 | 0.0233150365 | -0.00396618147 | 114 | 27578 | 0 |
| ISU_ILCC | historical_test | HierMamba_Flow_A | near | all | ["G1", "G2"] | [42, 3407] | 0.0115750424 | 0.0140392598 | -0.00369467482 | 114 | 10404 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | far1000 | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0264433939 | 0.0283503016 | -0.00411365281 | 40 | 10070 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | far800 | JOINT_FIXED | ["G1", "G2"] | [null] | 0.026048245 | 0.0277973864 | -0.0053679019 | 40 | 7087 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | full | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0228796292 | 0.0266420795 | -0.00394915292 | 40 | 39212 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | mid | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0231852574 | 0.0250058198 | -0.0114462362 | 40 | 11047 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | near | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0126196534 | 0.0154882926 | -0.00328608408 | 40 | 3673 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | far1000 | all | ["G1", "G2"] | [null] | 0.0264433939 | 0.0283503016 | -0.00411365281 | 40 | 10070 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | far800 | all | ["G1", "G2"] | [null] | 0.026048245 | 0.0277973864 | -0.0053679019 | 40 | 7087 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | full | all | ["G1", "G2"] | [null] | 0.0213560591 | 0.025364058 | 0.00128391489 | 57 | 43483 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | mid | all | ["G1", "G2"] | [null] | 0.0228556027 | 0.024918269 | -0.00280536032 | 57 | 13789 | 0 |
| ISU_ILCC | historical_test | Ridge_RAW_A | near | all | ["G1", "G2"] | [null] | 0.0121748357 | 0.0148072384 | -0.00174699795 | 57 | 5202 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | far1000 | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0548019365 | 0.0573340443 | 0.0187469342 | 40 | 10070 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | far800 | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0553307186 | 0.0572394059 | 0.0150480244 | 40 | 7087 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | full | JOINT_FIXED | ["G1", "G2"] | [null] | 0.035719515 | 0.0436334464 | 0.0119114966 | 40 | 39212 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | mid | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0333183593 | 0.0353187817 | -0.00646175135 | 40 | 11047 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | near | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0144633644 | 0.0178314228 | -0.00296317935 | 40 | 3673 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | far1000 | all | ["G1", "G2"] | [null] | 0.0548019365 | 0.0573340443 | 0.0187469342 | 40 | 10070 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | far800 | all | ["G1", "G2"] | [null] | 0.0553307186 | 0.0572394059 | 0.0150480244 | 40 | 7087 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | full | all | ["G1", "G2"] | [null] | 0.0348108125 | 0.0426336336 | 0.0159214231 | 57 | 43483 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | mid | all | ["G1", "G2"] | [null] | 0.0353429393 | 0.0377798049 | 0.00423854015 | 57 | 13789 | 0 |
| ISU_ILCC | historical_test | Ridge_S_A | near | all | ["G1", "G2"] | [null] | 0.0137922621 | 0.0169891035 | -0.000497741572 | 57 | 5202 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | far1000 | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.042319278 | 0.0438719958 | 0.0243474633 | 44 | 12436 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | far800 | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0423652105 | 0.0438175667 | 0.0236665348 | 44 | 8182 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | full | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0232146137 | 0.0289226921 | 0.0106028024 | 44 | 45202 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | mid | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0245980001 | 0.0277759529 | 0.00292385179 | 44 | 12150 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | near | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0142074111 | 0.0166674704 | -0.00575206355 | 44 | 3966 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | far1000 | all | ["G1", "G2"] | [42, 3407] | 0.042319278 | 0.0438719958 | 0.0243474633 | 44 | 12436 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | far800 | all | ["G1", "G2"] | [42, 3407] | 0.0423652105 | 0.0438175667 | 0.0236665348 | 44 | 8182 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | full | all | ["G1", "G2"] | [42, 3407] | 0.0238773644 | 0.0298155273 | 0.0126660037 | 52 | 47532 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | mid | all | ["G1", "G2"] | [42, 3407] | 0.0269926391 | 0.0304974038 | 0.00872584484 | 52 | 13768 | 0 |
| ISU_ILCC | source_validation | HierMamba_Direct_A | near | all | ["G1", "G2"] | [42, 3407] | 0.0134539465 | 0.0156205933 | -0.00357155868 | 52 | 4678 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | far1000 | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0261649637 | 0.0279337111 | 0.00787976016 | 44 | 12436 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | far800 | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0264807891 | 0.0281924216 | 0.00621841536 | 44 | 8182 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | full | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0170187134 | 0.0211513584 | -0.000104040564 | 44 | 45202 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | mid | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0176725387 | 0.0200005653 | -0.0107721618 | 44 | 12150 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | near | JOINT_FIXED | ["G1", "G2"] | [42, 3407] | 0.0131042186 | 0.0155582845 | -0.00923915005 | 44 | 3966 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | far1000 | all | ["G1", "G2"] | [42, 3407] | 0.0261649637 | 0.0279337111 | 0.00787976016 | 44 | 12436 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | far800 | all | ["G1", "G2"] | [42, 3407] | 0.0264807891 | 0.0281924216 | 0.00621841536 | 44 | 8182 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | full | all | ["G1", "G2"] | [42, 3407] | 0.0174836601 | 0.0219985476 | 0.0020416316 | 52 | 47532 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | mid | all | ["G1", "G2"] | [42, 3407] | 0.0195855082 | 0.0223857218 | -0.00488805922 | 52 | 13768 | 0 |
| ISU_ILCC | source_validation | HierMamba_Flow_A | near | all | ["G1", "G2"] | [42, 3407] | 0.01226491 | 0.0144348817 | -0.00707118222 | 52 | 4678 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | far1000 | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0312969696 | 0.0333288407 | 0.00545390526 | 22 | 6218 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | far800 | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0315025874 | 0.0333036639 | 0.0045563032 | 22 | 4091 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | full | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0204117389 | 0.0242207103 | -0.00189518176 | 22 | 22601 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | mid | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0211702323 | 0.0233633403 | -0.00588243092 | 22 | 6075 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | near | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0141030967 | 0.0168913225 | -0.00449182481 | 22 | 1983 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | far1000 | all | ["G1", "G2"] | [null] | 0.0312969696 | 0.0333288407 | 0.00545390526 | 22 | 6218 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | far800 | all | ["G1", "G2"] | [null] | 0.0315025874 | 0.0333036639 | 0.0045563032 | 22 | 4091 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | full | all | ["G1", "G2"] | [null] | 0.0213111235 | 0.0256989462 | 0.00214954768 | 26 | 23766 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | mid | all | ["G1", "G2"] | [null] | 0.0230392109 | 0.0257614591 | 0.000638788181 | 26 | 6884 | 0 |
| ISU_ILCC | source_validation | Ridge_RAW_A | near | all | ["G1", "G2"] | [null] | 0.0136308759 | 0.0161592654 | -0.0020984397 | 26 | 2339 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | far1000 | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0640669178 | 0.0665004371 | 0.0182188035 | 22 | 6218 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | far800 | JOINT_FIXED | ["G1", "G2"] | [null] | 0.063661179 | 0.0650748176 | 0.0121346386 | 22 | 4091 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | full | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0371116324 | 0.0444874917 | 0.0127291356 | 22 | 22601 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | mid | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0407003137 | 0.0428231344 | -0.00786577668 | 22 | 6075 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | near | JOINT_FIXED | ["G1", "G2"] | [null] | 0.0174849834 | 0.0205966569 | -0.00700197345 | 22 | 1983 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | far1000 | all | ["G1", "G2"] | [null] | 0.0640669178 | 0.0665004371 | 0.0182188035 | 22 | 6218 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | far800 | all | ["G1", "G2"] | [null] | 0.063661179 | 0.0650748176 | 0.0121346386 | 22 | 4091 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | full | all | ["G1", "G2"] | [null] | 0.035679323 | 0.0434487089 | 0.0160062735 | 26 | 23766 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | mid | all | ["G1", "G2"] | [null] | 0.0393980493 | 0.042136509 | -0.000835260545 | 26 | 6884 | 0 |
| ISU_ILCC | source_validation | Ridge_S_A | near | all | ["G1", "G2"] | [null] | 0.0162537929 | 0.0188839797 | -0.00462862746 | 26 | 2339 | 0 |
| MATR | historical_test | HierMamba_Direct_A | far1000 | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0625921375 | 0.0720105009 | 0.0589944584 | 24 | 5094 | 0 |
| MATR | historical_test | HierMamba_Direct_A | far800 | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0580426097 | 0.0650367544 | 0.0531664337 | 24 | 4434 | 0 |
| MATR | historical_test | HierMamba_Direct_A | full | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0215302317 | 0.0368877621 | 0.0131925759 | 24 | 14724 | 0 |
| MATR | historical_test | HierMamba_Direct_A | mid | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0126682583 | 0.016048085 | -0.000664561071 | 24 | 7200 | 0 |
| MATR | historical_test | HierMamba_Direct_A | near | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.00248682487 | 0.00283975184 | -0.00247163137 | 24 | 2400 | 0 |
| MATR | historical_test | HierMamba_Direct_A | far1000 | all | ["MG1", "MG2"] | [42, 3407] | 0.0625921375 | 0.0720105009 | 0.0589944584 | 24 | 5094 | 0 |
| MATR | historical_test | HierMamba_Direct_A | far800 | all | ["MG1", "MG2"] | [42, 3407] | 0.0580426097 | 0.0650367544 | 0.0531664337 | 24 | 4434 | 0 |
| MATR | historical_test | HierMamba_Direct_A | full | all | ["MG1", "MG2"] | [42, 3407] | 0.0249748039 | 0.0419911398 | 0.0207778154 | 40 | 20686 | 0 |
| MATR | historical_test | HierMamba_Direct_A | mid | all | ["MG1", "MG2"] | [42, 3407] | 0.0262114658 | 0.0369637653 | 0.0201491046 | 40 | 11562 | 0 |
| MATR | historical_test | HierMamba_Direct_A | near | all | ["MG1", "MG2"] | [42, 3407] | 0.00225745858 | 0.00261475695 | -0.0010636096 | 40 | 4000 | 0 |
| MATR | historical_test | HierMamba_Flow_A | far1000 | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.063748354 | 0.0734399303 | 0.0607362132 | 24 | 5094 | 0 |
| MATR | historical_test | HierMamba_Flow_A | far800 | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0589793132 | 0.0663011144 | 0.0548209114 | 24 | 4434 | 0 |
| MATR | historical_test | HierMamba_Flow_A | full | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0218609278 | 0.0378530502 | 0.0143597531 | 24 | 14724 | 0 |
| MATR | historical_test | HierMamba_Flow_A | mid | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.012112594 | 0.0154641726 | 0.000117996108 | 24 | 7200 | 0 |
| MATR | historical_test | HierMamba_Flow_A | near | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.00234778987 | 0.00268799279 | -0.00227072443 | 24 | 2400 | 0 |
| MATR | historical_test | HierMamba_Flow_A | far1000 | all | ["MG1", "MG2"] | [42, 3407] | 0.063748354 | 0.0734399303 | 0.0607362132 | 24 | 5094 | 0 |
| MATR | historical_test | HierMamba_Flow_A | far800 | all | ["MG1", "MG2"] | [42, 3407] | 0.0589793132 | 0.0663011144 | 0.0548209114 | 24 | 4434 | 0 |
| MATR | historical_test | HierMamba_Flow_A | full | all | ["MG1", "MG2"] | [42, 3407] | 0.0256512337 | 0.0427340528 | 0.0214657583 | 40 | 20686 | 0 |
| MATR | historical_test | HierMamba_Flow_A | mid | all | ["MG1", "MG2"] | [42, 3407] | 0.0269074335 | 0.0375683824 | 0.0208908109 | 40 | 11562 | 0 |
| MATR | historical_test | HierMamba_Flow_A | near | all | ["MG1", "MG2"] | [42, 3407] | 0.00238453383 | 0.00276745024 | -0.000863372372 | 40 | 4000 | 0 |
| MATR | historical_test | Ridge_RAW_A | far1000 | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0471571827 | 0.055359441 | 0.0319858123 | 12 | 2547 | 0 |
| MATR | historical_test | Ridge_RAW_A | far800 | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0445486739 | 0.0511099977 | 0.0273974847 | 12 | 2217 | 0 |
| MATR | historical_test | Ridge_RAW_A | full | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0201591663 | 0.0312536236 | -0.000242496266 | 12 | 7362 | 0 |
| MATR | historical_test | Ridge_RAW_A | mid | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0161795943 | 0.0198628929 | -0.0106072136 | 12 | 3600 | 0 |
| MATR | historical_test | Ridge_RAW_A | near | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.00233820995 | 0.00270163858 | -0.000567302386 | 12 | 1200 | 0 |
| MATR | historical_test | Ridge_RAW_A | far1000 | all | ["MG1", "MG2"] | [null] | 0.0471571827 | 0.055359441 | 0.0319858123 | 12 | 2547 | 0 |
| MATR | historical_test | Ridge_RAW_A | far800 | all | ["MG1", "MG2"] | [null] | 0.0445486739 | 0.0511099977 | 0.0273974847 | 12 | 2217 | 0 |
| MATR | historical_test | Ridge_RAW_A | full | all | ["MG1", "MG2"] | [null] | 0.0132310038 | 0.0213789748 | 0.00409671457 | 20 | 10343 | 0 |
| MATR | historical_test | Ridge_RAW_A | mid | all | ["MG1", "MG2"] | [null] | 0.0124825453 | 0.016909665 | 0.000766278279 | 20 | 5781 | 0 |
| MATR | historical_test | Ridge_RAW_A | near | all | ["MG1", "MG2"] | [null] | 0.0016498318 | 0.00191296568 | -0.000275128207 | 20 | 2000 | 0 |
| MATR | historical_test | Ridge_S_A | far1000 | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0547667525 | 0.0627697353 | 0.0394489344 | 12 | 2547 | 0 |
| MATR | historical_test | Ridge_S_A | far800 | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0519629551 | 0.0583016338 | 0.0351452004 | 12 | 2217 | 0 |
| MATR | historical_test | Ridge_S_A | full | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0174158604 | 0.0308246321 | 0.00379023997 | 12 | 7362 | 0 |
| MATR | historical_test | Ridge_S_A | mid | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0081352531 | 0.01139865 | -0.00510173891 | 12 | 3600 | 0 |
| MATR | historical_test | Ridge_S_A | near | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.000690392181 | 0.000835786117 | -9.23810234e-05 | 12 | 1200 | 0 |
| MATR | historical_test | Ridge_S_A | far1000 | all | ["MG1", "MG2"] | [null] | 0.0547667525 | 0.0627697353 | 0.0394489344 | 12 | 2547 | 0 |
| MATR | historical_test | Ridge_S_A | far800 | all | ["MG1", "MG2"] | [null] | 0.0519629551 | 0.0583016338 | 0.0351452004 | 12 | 2217 | 0 |
| MATR | historical_test | Ridge_S_A | full | all | ["MG1", "MG2"] | [null] | 0.0105289483 | 0.0192679651 | 0.00275632005 | 20 | 10343 | 0 |
| MATR | historical_test | Ridge_S_A | mid | all | ["MG1", "MG2"] | [null] | 0.00731354057 | 0.0110832273 | -0.000657678676 | 20 | 5781 | 0 |
| MATR | historical_test | Ridge_S_A | near | all | ["MG1", "MG2"] | [null] | 0.000679571085 | 0.000822232539 | -0.000402127745 | 20 | 2000 | 0 |
| MATR | source_validation | HierMamba_Direct_A | far1000 | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0415368331 | 0.0542561618 | 0.0357230082 | 22 | 6226 | 0 |
| MATR | source_validation | HierMamba_Direct_A | far800 | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0340177776 | 0.0425625449 | 0.026981251 | 22 | 5406 | 0 |
| MATR | source_validation | HierMamba_Direct_A | full | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0206539098 | 0.034506264 | 0.00856210488 | 22 | 15026 | 0 |
| MATR | source_validation | HierMamba_Direct_A | mid | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0100941912 | 0.0104686951 | -0.00984475604 | 22 | 6600 | 0 |
| MATR | source_validation | HierMamba_Direct_A | near | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.00292443182 | 0.00335252755 | -0.00291312538 | 22 | 2200 | 0 |
| MATR | source_validation | HierMamba_Direct_A | far1000 | all | ["MG1", "MG2"] | [42, 3407] | 0.0415368331 | 0.0542561618 | 0.0357230082 | 22 | 6226 | 0 |
| MATR | source_validation | HierMamba_Direct_A | far800 | all | ["MG1", "MG2"] | [42, 3407] | 0.0340177776 | 0.0425625449 | 0.026981251 | 22 | 5406 | 0 |
| MATR | source_validation | HierMamba_Direct_A | full | all | ["MG1", "MG2"] | [42, 3407] | 0.0209286774 | 0.0355147473 | 0.0106278996 | 24 | 15786 | 0 |
| MATR | source_validation | HierMamba_Direct_A | mid | all | ["MG1", "MG2"] | [42, 3407] | 0.0125088951 | 0.0149540334 | -0.00448178738 | 24 | 7160 | 0 |
| MATR | source_validation | HierMamba_Direct_A | near | all | ["MG1", "MG2"] | [42, 3407] | 0.00260588523 | 0.00298171337 | -0.0025958335 | 24 | 2400 | 0 |
| MATR | source_validation | HierMamba_Flow_A | far1000 | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0430525965 | 0.0559020092 | 0.0374984154 | 22 | 6226 | 0 |
| MATR | source_validation | HierMamba_Flow_A | far800 | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0353182145 | 0.0440877291 | 0.0286536275 | 22 | 5406 | 0 |
| MATR | source_validation | HierMamba_Flow_A | full | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.0209702356 | 0.0355621406 | 0.0096879128 | 22 | 15026 | 0 |
| MATR | source_validation | HierMamba_Flow_A | mid | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.00950579807 | 0.00994226246 | -0.00903518388 | 22 | 6600 | 0 |
| MATR | source_validation | HierMamba_Flow_A | near | JOINT_FIXED | ["MG1", "MG2"] | [42, 3407] | 0.00271999528 | 0.003119399 | -0.00270643206 | 22 | 2200 | 0 |
| MATR | source_validation | HierMamba_Flow_A | far1000 | all | ["MG1", "MG2"] | [42, 3407] | 0.0430525965 | 0.0559020092 | 0.0374984154 | 22 | 6226 | 0 |
| MATR | source_validation | HierMamba_Flow_A | far800 | all | ["MG1", "MG2"] | [42, 3407] | 0.0353182145 | 0.0440877291 | 0.0286536275 | 22 | 5406 | 0 |
| MATR | source_validation | HierMamba_Flow_A | full | all | ["MG1", "MG2"] | [42, 3407] | 0.0211538531 | 0.0365127596 | 0.0117799968 | 24 | 15786 | 0 |
| MATR | source_validation | HierMamba_Flow_A | mid | all | ["MG1", "MG2"] | [42, 3407] | 0.0117492802 | 0.0142573458 | -0.00367154331 | 24 | 7160 | 0 |
| MATR | source_validation | HierMamba_Flow_A | near | all | ["MG1", "MG2"] | [42, 3407] | 0.00240724662 | 0.00275312468 | -0.00238982105 | 24 | 2400 | 0 |
| MATR | source_validation | Ridge_RAW_A | far1000 | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0290613851 | 0.0381312196 | 0.0122763543 | 11 | 3113 | 0 |
| MATR | source_validation | Ridge_RAW_A | far800 | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0266760014 | 0.0338160671 | 0.00659650055 | 11 | 2703 | 0 |
| MATR | source_validation | Ridge_RAW_A | full | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0141492973 | 0.0240386079 | 0.00383782102 | 11 | 7513 | 0 |
| MATR | source_validation | Ridge_RAW_A | mid | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.00640755196 | 0.00797668321 | -5.46741809e-05 | 11 | 3300 | 0 |
| MATR | source_validation | Ridge_RAW_A | near | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0012670648 | 0.00150030759 | 0.000781182852 | 11 | 1100 | 0 |
| MATR | source_validation | Ridge_RAW_A | far1000 | all | ["MG1", "MG2"] | [null] | 0.0290613851 | 0.0381312196 | 0.0122763543 | 11 | 3113 | 0 |
| MATR | source_validation | Ridge_RAW_A | far800 | all | ["MG1", "MG2"] | [null] | 0.0266760014 | 0.0338160671 | 0.00659650055 | 11 | 2703 | 0 |
| MATR | source_validation | Ridge_RAW_A | full | all | ["MG1", "MG2"] | [null] | 0.0131190018 | 0.0224734288 | 0.00300038624 | 12 | 7893 | 0 |
| MATR | source_validation | Ridge_RAW_A | mid | all | ["MG1", "MG2"] | [null] | 0.00630474841 | 0.00804787871 | -0.00102426931 | 12 | 3580 | 0 |
| MATR | source_validation | Ridge_RAW_A | near | all | ["MG1", "MG2"] | [null] | 0.00116267589 | 0.00137320854 | 0.000633351924 | 12 | 1200 | 0 |
| MATR | source_validation | Ridge_S_A | far1000 | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0306990927 | 0.0381103273 | 0.0105015726 | 11 | 3113 | 0 |
| MATR | source_validation | Ridge_S_A | far800 | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.028604784 | 0.0341740274 | 0.00451988714 | 11 | 2703 | 0 |
| MATR | source_validation | Ridge_S_A | full | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0137417853 | 0.0239613029 | 0.00170268895 | 11 | 7513 | 0 |
| MATR | source_validation | Ridge_S_A | mid | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.0037836001 | 0.00504416683 | -0.00251564556 | 11 | 3300 | 0 |
| MATR | source_validation | Ridge_S_A | near | JOINT_FIXED | ["MG1", "MG2"] | [null] | 0.000383066069 | 0.00045504622 | -0.000189263824 | 11 | 1100 | 0 |
| MATR | source_validation | Ridge_S_A | far1000 | all | ["MG1", "MG2"] | [null] | 0.0306990927 | 0.0381103273 | 0.0105015726 | 11 | 3113 | 0 |
| MATR | source_validation | Ridge_S_A | far800 | all | ["MG1", "MG2"] | [null] | 0.028604784 | 0.0341740274 | 0.00451988714 | 11 | 2703 | 0 |
| MATR | source_validation | Ridge_S_A | full | all | ["MG1", "MG2"] | [null] | 0.0124651491 | 0.0220082093 | 0.00163329023 | 12 | 7893 | 0 |
| MATR | source_validation | Ridge_S_A | mid | all | ["MG1", "MG2"] | [null] | 0.00366865336 | 0.00499910929 | -0.00217245124 | 12 | 3580 | 0 |
| MATR | source_validation | Ridge_S_A | near | all | ["MG1", "MG2"] | [null] | 0.000376575695 | 0.000442008496 | -0.000156784568 | 12 | 1200 | 0 |

| 来源 | role | G | 模型 | seed | 窗口 | 人口 | 状态 | 注册电池 | 评分电池 | 注册组 | 评分组 | 点 | MAE | RMSE | bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | far1000 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 4596 | 0.0287895355 | 0.0306947443 | 0.0139640609 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | far800 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 3386 | 0.0298280847 | 0.0316639041 | 0.0137154103 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | full | all | ESTIMABLE | 29 | 29 | 9 | 9 | 22248 | 0.0188276326 | 0.0229356409 | 0.00825370867 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | mid | all | ESTIMABLE | 29 | 29 | 9 | 9 | 7088 | 0.0223244758 | 0.0242480684 | 0.00482435019 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | near | all | ESTIMABLE | 29 | 29 | 9 | 9 | 2661 | 0.00929171102 | 0.012098547 | 0.00162079991 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 4596 | 0.0287895355 | 0.0306947443 | 0.0139640609 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 3386 | 0.0298280847 | 0.0316639041 | 0.0137154103 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | full | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 20274 | 0.0198118022 | 0.0237147142 | 0.00558743587 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 5840 | 0.0210428229 | 0.02263597 | -0.00129210022 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | near | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 1935 | 0.00927771372 | 0.01199661 | 0.000217657042 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | far1000 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 4332 | 0.0270770179 | 0.0294363838 | -0.00178251064 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | far800 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 2645 | 0.0277598453 | 0.0300857313 | -0.0031238593 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | full | all | ESTIMABLE | 14 | 14 | 4 | 4 | 17261 | 0.0242565969 | 0.0299760669 | 0.00717665511 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | mid | all | ESTIMABLE | 14 | 14 | 4 | 4 | 3600 | 0.0301178606 | 0.0329660157 | -0.00298830182 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | near | all | ESTIMABLE | 14 | 14 | 4 | 4 | 1268 | 0.0200448892 | 0.0232763987 | -0.012081769 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 4332 | 0.0270770179 | 0.0294363838 | -0.00178251064 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 2645 | 0.0277598453 | 0.0300857313 | -0.0031238593 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | full | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 16778 | 0.022897318 | 0.0281404588 | 0.00349238321 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 3298 | 0.0263281118 | 0.0289315227 | -0.0129912909 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | near | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 1087 | 0.0217432165 | 0.0255512863 | -0.0158602594 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | far1000 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 4596 | 0.0337899365 | 0.0354632522 | 0.0202572748 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | far800 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 3386 | 0.0347277878 | 0.0364106803 | 0.0198424756 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | full | all | ESTIMABLE | 29 | 29 | 9 | 9 | 22248 | 0.020725564 | 0.0249521012 | 0.0118377574 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | mid | all | ESTIMABLE | 29 | 29 | 9 | 9 | 7088 | 0.0244007307 | 0.0264141163 | 0.00793821102 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | near | all | ESTIMABLE | 29 | 29 | 9 | 9 | 2661 | 0.00973165927 | 0.0126028527 | 0.00233593219 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 4596 | 0.0337899365 | 0.0354632522 | 0.0202572748 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 3386 | 0.0347277878 | 0.0364106803 | 0.0198424756 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 20274 | 0.0217139595 | 0.0258637388 | 0.0099586863 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 5840 | 0.0227101187 | 0.0244314096 | 0.00230568757 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 1935 | 0.00960907744 | 0.0123573431 | 0.00101670039 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | far1000 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 4332 | 0.0324717049 | 0.0348610532 | 0.00133488176 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | far800 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 2645 | 0.0333142748 | 0.0355457448 | 0.00016228465 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | full | all | ESTIMABLE | 14 | 14 | 4 | 4 | 17261 | 0.0265036933 | 0.0324172047 | 0.00797729476 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | mid | all | ESTIMABLE | 14 | 14 | 4 | 4 | 3600 | 0.0332248103 | 0.0360371304 | -0.000985025934 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | near | all | ESTIMABLE | 14 | 14 | 4 | 4 | 1268 | 0.0206839926 | 0.0239638985 | -0.0116379013 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 4332 | 0.0324717049 | 0.0348610532 | 0.00133488176 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 2645 | 0.0333142748 | 0.0355457448 | 0.00016228465 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 16778 | 0.0253896344 | 0.0308640824 | 0.00446173173 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 3298 | 0.0296909882 | 0.0322913689 | -0.0108498257 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 1087 | 0.0224398168 | 0.0262978755 | -0.0153891524 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | far1000 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 5474 | 0.0518619276 | 0.0529437032 | 0.017080448 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | far800 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 3701 | 0.0509946591 | 0.0519730956 | 0.0180467243 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | full | all | ESTIMABLE | 28 | 28 | 9 | 9 | 21235 | 0.0310758759 | 0.0370460323 | 0.00907542759 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | mid | all | ESTIMABLE | 28 | 28 | 9 | 9 | 6701 | 0.0339898665 | 0.037393021 | 0.0126499958 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | near | all | ESTIMABLE | 28 | 28 | 9 | 9 | 2541 | 0.0148489661 | 0.0172162832 | -0.00223194827 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5474 | 0.0518619276 | 0.0529437032 | 0.017080448 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 3701 | 0.0509946591 | 0.0519730956 | 0.0180467243 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | full | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 18938 | 0.0307207182 | 0.0362503213 | 0.00172678693 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5207 | 0.029824803 | 0.0330614815 | -0.000305922311 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | near | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 1738 | 0.0163398148 | 0.0190855451 | -0.00560661551 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | far1000 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1886 | 0.0696232246 | 0.0702972254 | 0.0679422203 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | far800 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1446 | 0.068828072 | 0.0693640335 | 0.067565349 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | full | all | ESTIMABLE | 12 | 12 | 4 | 4 | 6505 | 0.0296571654 | 0.0367042311 | 0.028494297 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | mid | all | ESTIMABLE | 12 | 12 | 4 | 4 | 3284 | 0.0304410254 | 0.0348961309 | 0.0299986177 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | near | all | ESTIMABLE | 12 | 12 | 4 | 4 | 1071 | 0.00788469007 | 0.00903589039 | 0.00691943657 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1886 | 0.0696232246 | 0.0702972254 | 0.0679422203 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1446 | 0.068828072 | 0.0693640335 | 0.067565349 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | full | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 5823 | 0.0293864485 | 0.0367032832 | 0.0282026492 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 2777 | 0.0288376785 | 0.0331454813 | 0.0283952707 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | near | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 896 | 0.00736458018 | 0.00850336901 | 0.00630409413 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | far1000 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 5474 | 0.0322778507 | 0.0334448349 | 0.00334744036 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | far800 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 3701 | 0.0323035133 | 0.033426622 | 0.00393314276 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | full | all | ESTIMABLE | 28 | 28 | 9 | 9 | 21235 | 0.0207391273 | 0.0244248002 | 0.00256391195 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | mid | all | ESTIMABLE | 28 | 28 | 9 | 9 | 6701 | 0.024589683 | 0.026993551 | 0.00289804109 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | near | all | ESTIMABLE | 28 | 28 | 9 | 9 | 2541 | 0.0140756182 | 0.0163887588 | -0.00443273698 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5474 | 0.0322778507 | 0.0334448349 | 0.00334744036 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 3701 | 0.0323035133 | 0.033426622 | 0.00393314276 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 18938 | 0.0216706967 | 0.0246994872 | -0.00371482929 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5207 | 0.0241759941 | 0.0261275008 | -0.00836592358 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 1738 | 0.0161631755 | 0.0189462279 | -0.00710413475 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | far1000 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1886 | 0.0401051644 | 0.0408933209 | 0.0298952617 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | far800 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1446 | 0.0395586498 | 0.0402747571 | 0.0300623648 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | full | all | ESTIMABLE | 12 | 12 | 4 | 4 | 6505 | 0.0150920019 | 0.0201646066 | 0.00701576793 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | mid | all | ESTIMABLE | 12 | 12 | 4 | 4 | 3284 | 0.01418686 | 0.0180903382 | 0.00887808943 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | near | all | ESTIMABLE | 12 | 12 | 4 | 4 | 1071 | 0.00520221429 | 0.00620618575 | 0.00251399897 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1886 | 0.0401051644 | 0.0408933209 | 0.0298952617 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1446 | 0.0395586498 | 0.0402747571 | 0.0300623648 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 5823 | 0.0151850542 | 0.0199829438 | 0.0062544456 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 2777 | 0.0135352221 | 0.0167354389 | 0.00714125308 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 896 | 0.00528203094 | 0.00631735089 | 0.00193706345 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | far1000 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 4596 | 0.0210375321 | 0.0232210573 | 0.00510091941 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | far800 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 3386 | 0.0217004644 | 0.023834779 | 0.00432279444 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | full | all | ESTIMABLE | 29 | 29 | 9 | 9 | 22248 | 0.0191875197 | 0.0230757188 | 0.00481528477 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | mid | all | ESTIMABLE | 29 | 29 | 9 | 9 | 7088 | 0.0201090298 | 0.0218469101 | -0.00295868627 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | near | all | ESTIMABLE | 29 | 29 | 9 | 9 | 2661 | 0.00936905013 | 0.0120709924 | -0.000670439591 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 4596 | 0.0210375321 | 0.0232210573 | 0.00510091941 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 3386 | 0.0217004644 | 0.023834779 | 0.00432279444 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | full | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 20274 | 0.021274833 | 0.0249498916 | 0.000888586577 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 5840 | 0.0216113601 | 0.0228733853 | -0.0100352282 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | near | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 1935 | 0.0100344516 | 0.012818428 | -0.00217826818 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | far1000 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 4332 | 0.0176129064 | 0.0202561111 | -0.00919491782 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | far800 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 2645 | 0.0184525801 | 0.0211533377 | -0.0116297758 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | full | all | ESTIMABLE | 14 | 14 | 4 | 4 | 17261 | 0.0206968861 | 0.0257744068 | 0.00165975703 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | mid | all | ESTIMABLE | 14 | 14 | 4 | 4 | 3600 | 0.0258045489 | 0.0284813598 | -0.0100575384 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | near | all | ESTIMABLE | 14 | 14 | 4 | 4 | 1268 | 0.0195078384 | 0.0227742053 | -0.0139267913 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 4332 | 0.0176129064 | 0.0202561111 | -0.00919491782 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 2645 | 0.0184525801 | 0.0211533377 | -0.0116297758 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | full | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 16778 | 0.0191063542 | 0.0238285797 | -0.00193537995 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 3298 | 0.0217467464 | 0.0241840901 | -0.0201916004 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | near | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 1087 | 0.0208067161 | 0.0245806745 | -0.01773369 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | far1000 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 4596 | 0.0205842639 | 0.0228856917 | 0.00100557829 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | far800 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 3386 | 0.0210033797 | 0.023203696 | 0.000729513459 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | full | all | ESTIMABLE | 29 | 29 | 9 | 9 | 22248 | 0.0157697136 | 0.0192368057 | -0.0010709743 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | mid | all | ESTIMABLE | 29 | 29 | 9 | 9 | 7088 | 0.0188282301 | 0.0204720934 | -0.00552585301 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | near | all | ESTIMABLE | 29 | 29 | 9 | 9 | 2661 | 0.00898624362 | 0.0117695654 | -0.00131671949 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 4596 | 0.0205842639 | 0.0228856917 | 0.00100557829 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 3386 | 0.0210033797 | 0.023203696 | 0.000729513459 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 20274 | 0.0176798266 | 0.0208718249 | -0.00467882223 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 5840 | 0.0198206622 | 0.0210319956 | -0.0122620757 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 1935 | 0.00955620876 | 0.0124012324 | -0.00277595917 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | far1000 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 4332 | 0.0209966422 | 0.0235033268 | -0.00595232899 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | far800 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 2645 | 0.0222446036 | 0.0247841364 | -0.00863632025 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | full | all | ESTIMABLE | 14 | 14 | 4 | 4 | 17261 | 0.0219966744 | 0.0276740448 | 0.00475115758 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | mid | all | ESTIMABLE | 14 | 14 | 4 | 4 | 3600 | 0.0261401849 | 0.0292408843 | -0.00900111898 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | near | all | ESTIMABLE | 14 | 14 | 4 | 4 | 1268 | 0.0191912147 | 0.0224007838 | -0.0138164729 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 4332 | 0.0209966422 | 0.0235033268 | -0.00595232899 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 2645 | 0.0222446036 | 0.0247841364 | -0.00863632025 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 16778 | 0.0205032305 | 0.0258340477 | 0.00145317167 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 3298 | 0.022079471 | 0.0248958084 | -0.0188965898 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 1087 | 0.0206251998 | 0.0243525171 | -0.0175716287 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | far1000 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 5474 | 0.0337998695 | 0.0351890696 | -0.00509693359 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | far800 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 3701 | 0.0329739639 | 0.0342679754 | -0.0044582948 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | full | all | ESTIMABLE | 28 | 28 | 9 | 9 | 21235 | 0.0225058298 | 0.0264652313 | -0.00452985738 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | mid | all | ESTIMABLE | 28 | 28 | 9 | 9 | 6701 | 0.0238519329 | 0.0261909449 | -0.00374734604 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | near | all | ESTIMABLE | 28 | 28 | 9 | 9 | 2541 | 0.0141485201 | 0.0163327118 | -0.00637989357 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5474 | 0.0337998695 | 0.0351890696 | -0.00509693359 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 3701 | 0.0329739639 | 0.0342679754 | -0.0044582948 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | full | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 18938 | 0.0236811392 | 0.0269913004 | -0.0119670893 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5207 | 0.0235760926 | 0.0254355261 | -0.0157295447 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | near | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 1738 | 0.0161873711 | 0.0188135981 | -0.00922235783 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | far1000 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1886 | 0.0328839697 | 0.0338475846 | 0.0226844888 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | far800 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1446 | 0.0324865573 | 0.0332889341 | 0.0220364004 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | full | all | ESTIMABLE | 12 | 12 | 4 | 4 | 6505 | 0.0134796414 | 0.0171189689 | 0.000476931504 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | mid | all | ESTIMABLE | 12 | 12 | 4 | 4 | 3284 | 0.0130766271 | 0.0157900393 | -0.000275750942 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | near | all | ESTIMABLE | 12 | 12 | 4 | 4 | 1071 | 0.00513428776 | 0.00624443183 | -0.000249103583 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1886 | 0.0328839697 | 0.0338475846 | 0.0226844888 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1446 | 0.0324865573 | 0.0332889341 | 0.0220364004 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | full | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 5823 | 0.0140875497 | 0.0173088182 | -0.000366850402 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 2777 | 0.0132978206 | 0.015318346 | -0.00203088562 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | near | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 896 | 0.00544602423 | 0.00661166864 | -0.000804874909 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | far1000 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 5474 | 0.0315214813 | 0.0329606819 | -0.00259194197 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | far800 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 3701 | 0.0307628755 | 0.0321004287 | -0.00225506367 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | full | all | ESTIMABLE | 28 | 28 | 9 | 9 | 21235 | 0.0208991898 | 0.0247980751 | -0.00317309028 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | mid | all | ESTIMABLE | 28 | 28 | 9 | 9 | 6701 | 0.0224711393 | 0.0247501974 | -0.00363284057 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | near | all | ESTIMABLE | 28 | 28 | 9 | 9 | 2541 | 0.0137963558 | 0.0159837696 | -0.00641164663 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5474 | 0.0315214813 | 0.0329606819 | -0.00259194197 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 3701 | 0.0307628755 | 0.0321004287 | -0.00225506367 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 18938 | 0.0220251216 | 0.0252805618 | -0.00967146435 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5207 | 0.022274883 | 0.0240124079 | -0.014951289 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 1738 | 0.0158660423 | 0.0185269493 | -0.00910986558 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | far1000 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1886 | 0.0331663362 | 0.034127822 | 0.0239817986 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | far800 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1446 | 0.0327394156 | 0.0335432782 | 0.0231033571 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | full | all | ESTIMABLE | 12 | 12 | 4 | 4 | 6505 | 0.0137614384 | 0.0174267698 | 0.00127868027 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | mid | all | ESTIMABLE | 12 | 12 | 4 | 4 | 3284 | 0.013320672 | 0.0160306038 | -0.000217828527 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | near | all | ESTIMABLE | 12 | 12 | 4 | 4 | 1071 | 0.00522629905 | 0.00632010579 | -0.000292361001 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1886 | 0.0331663362 | 0.034127822 | 0.0239817986 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1446 | 0.0327394156 | 0.0335432782 | 0.0231033571 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 5823 | 0.0143777193 | 0.0176339879 | 0.000432896424 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 2777 | 0.0135661169 | 0.0156040168 | -0.00196957148 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 896 | 0.00553893433 | 0.0066882779 | -0.000846406675 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | far1000 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 4596 | 0.0211722607 | 0.0233829684 | -0.00465568839 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | far800 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 3386 | 0.021751385 | 0.0237083601 | -0.00625697152 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | full | all | ESTIMABLE | 29 | 29 | 9 | 9 | 22248 | 0.0180621773 | 0.0222756629 | 0.00249422747 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | mid | all | ESTIMABLE | 29 | 29 | 9 | 9 | 7088 | 0.0207303558 | 0.0226622216 | -0.00296542634 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | near | all | ESTIMABLE | 29 | 29 | 9 | 9 | 2661 | 0.00945389385 | 0.0119279277 | 0.00193922751 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 4596 | 0.0211722607 | 0.0233829684 | -0.00465568839 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 3386 | 0.021751385 | 0.0237083601 | -0.00625697152 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 20274 | 0.0199826549 | 0.024066256 | -0.0027027306 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 5840 | 0.02145369 | 0.0231878919 | -0.0106359514 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 1935 | 0.00965325999 | 0.0121326369 | 0.000260273045 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | far1000 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 4596 | 0.0570339263 | 0.0595425866 | 0.0270548926 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | far800 | all | ESTIMABLE | 29 | 21 | 9 | 9 | 3386 | 0.0572068336 | 0.0593664205 | 0.0240039251 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | full | all | ESTIMABLE | 29 | 29 | 9 | 9 | 22248 | 0.0313496925 | 0.0399901994 | 0.0159927992 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | mid | all | ESTIMABLE | 29 | 29 | 9 | 9 | 7088 | 0.0319714233 | 0.0342933634 | 0.00294878606 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | near | all | ESTIMABLE | 29 | 29 | 9 | 9 | 2661 | 0.0104871737 | 0.0141564975 | 0.00158856315 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 4596 | 0.0570339263 | 0.0595425866 | 0.0270548926 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 3386 | 0.0572068336 | 0.0593664205 | 0.0240039251 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 20274 | 0.0319873269 | 0.0411895989 | 0.014852875 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 5840 | 0.0287198103 | 0.0307253501 | -0.00298482713 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 21 | 21 | 9 | 9 | 1935 | 0.00982802795 | 0.0132929742 | 0.000123821073 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | far1000 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 5474 | 0.0317145271 | 0.0333176349 | -0.00357161723 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | far800 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 3701 | 0.030345105 | 0.0318864128 | -0.00447883227 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | full | all | ESTIMABLE | 28 | 28 | 9 | 9 | 21235 | 0.0246499409 | 0.0284524531 | 7.36023134e-05 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | mid | all | ESTIMABLE | 28 | 28 | 9 | 9 | 6701 | 0.0249808496 | 0.0271743164 | -0.0026452943 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | near | all | ESTIMABLE | 28 | 28 | 9 | 9 | 2541 | 0.0148957776 | 0.017686549 | -0.00543322341 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5474 | 0.0317145271 | 0.0333176349 | -0.00357161723 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 3701 | 0.030345105 | 0.0318864128 | -0.00447883227 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 18938 | 0.0257766036 | 0.0292179031 | -0.00519557524 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5207 | 0.0249168248 | 0.0268237477 | -0.012256521 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 1738 | 0.0155860469 | 0.0188439483 | -0.00683244121 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | far1000 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 5474 | 0.0525699467 | 0.0551255021 | 0.0104389758 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | far800 | all | ESTIMABLE | 28 | 19 | 9 | 8 | 3701 | 0.0534546037 | 0.0551123914 | 0.00609212356 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | full | all | ESTIMABLE | 28 | 28 | 9 | 9 | 21235 | 0.0382719325 | 0.0452770679 | 0.015850047 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | mid | all | ESTIMABLE | 28 | 28 | 9 | 9 | 6701 | 0.0387144552 | 0.0412662464 | 0.00552829423 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | near | all | ESTIMABLE | 28 | 28 | 9 | 9 | 2541 | 0.0170973505 | 0.0198217094 | -0.0025840463 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5474 | 0.0525699467 | 0.0551255021 | 0.0104389758 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 3701 | 0.0534546037 | 0.0551123914 | 0.00609212356 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 18938 | 0.0394517032 | 0.0460772939 | 0.00897011818 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 5207 | 0.0379169082 | 0.0399122132 | -0.00993867557 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 19 | 19 | 8 | 8 | 1738 | 0.0190987009 | 0.0223698714 | -0.00605017978 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | far1000 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 1074 | 0.0399541397 | 0.0530386364 | 0.0358491488 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | far800 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 996 | 0.0325989544 | 0.0419329115 | 0.0274288115 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | full | all | ESTIMABLE | 10 | 10 | 8 | 8 | 4900 | 0.0276161039 | 0.0442839938 | 0.0251362476 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | mid | all | ESTIMABLE | 10 | 10 | 8 | 8 | 2826 | 0.0323089758 | 0.0438107889 | 0.0284410574 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | near | all | ESTIMABLE | 10 | 10 | 8 | 8 | 1000 | 0.00219156687 | 0.00260072969 | 0.00028964893 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1074 | 0.0399541397 | 0.0530386364 | 0.0358491488 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 996 | 0.0325989544 | 0.0419329115 | 0.0274288115 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | full | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 2674 | 0.020342978 | 0.0347815733 | 0.0115527116 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1200 | 0.00820549171 | 0.00866071196 | -0.00679798828 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | near | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 400 | 0.00241670472 | 0.00275458588 | -0.00241426354 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | far1000 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0439633546 | 0.0579424717 | 0.0409045208 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | far800 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0360108196 | 0.0458464196 | 0.0320976803 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | full | all | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0203537305 | 0.0361869816 | 0.011599776 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | mid | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00786892612 | 0.00817317888 | -0.00740356818 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | near | all | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00242315647 | 0.00277811286 | -0.00241224294 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0439633546 | 0.0579424717 | 0.0409045208 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0360108196 | 0.0458464196 | 0.0320976803 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | full | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0203537305 | 0.0361869816 | 0.011599776 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00786892612 | 0.00817317888 | -0.00740356818 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | near | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00242315647 | 0.00277811286 | -0.00241224294 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | far1000 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 1074 | 0.0386696005 | 0.0513789921 | 0.0336150263 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | far800 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 996 | 0.0316211888 | 0.0405991206 | 0.0252632116 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | full | all | ESTIMABLE | 10 | 10 | 8 | 8 | 4900 | 0.0270338859 | 0.0434452977 | 0.0241683351 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | mid | all | ESTIMABLE | 10 | 10 | 8 | 8 | 2826 | 0.0317747349 | 0.0432990691 | 0.02740834 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | near | all | ESTIMABLE | 10 | 10 | 8 | 8 | 1000 | 0.00219152002 | 0.0025960647 | 6.10141156e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1074 | 0.0386696005 | 0.0513789921 | 0.0336150263 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 996 | 0.0316211888 | 0.0405991206 | 0.0252632116 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 2674 | 0.0201758066 | 0.0338214719 | 0.0100960669 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1200 | 0.00895431147 | 0.00940987015 | -0.00787540956 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 400 | 0.00264525737 | 0.00301236502 | -0.00264336656 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | far1000 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0426674525 | 0.0562852945 | 0.0387198887 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | far800 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0350174331 | 0.0444946822 | 0.0299850164 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | full | all | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0203383359 | 0.0352722622 | 0.0101910254 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | mid | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00882591925 | 0.00912776233 | -0.0084760054 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | near | all | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00265048867 | 0.00303930459 | -0.00264032497 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0426674525 | 0.0562852945 | 0.0387198887 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0350174331 | 0.0444946822 | 0.0299850164 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0203383359 | 0.0352722622 | 0.0101910254 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00882591925 | 0.00912776233 | -0.0084760054 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00265048867 | 0.00303930459 | -0.00264032497 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | far1000 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 1074 | 0.0456279927 | 0.0597580793 | 0.0443966766 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | far800 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 996 | 0.0372764568 | 0.0478232603 | 0.0357249985 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | full | all | ESTIMABLE | 10 | 10 | 8 | 8 | 4900 | 0.030163439 | 0.0477076525 | 0.0289821934 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | mid | all | ESTIMABLE | 10 | 10 | 8 | 8 | 2826 | 0.0346326326 | 0.0459504781 | 0.0325782503 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | near | all | ESTIMABLE | 10 | 10 | 8 | 8 | 1000 | 0.00237227419 | 0.0028310538 | 0.00126315932 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1074 | 0.0456279927 | 0.0597580793 | 0.0443966766 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 996 | 0.0372764568 | 0.0478232603 | 0.0357249985 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | full | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 2674 | 0.0215064837 | 0.0388875547 | 0.0172170227 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1200 | 0.00565869423 | 0.00603536976 | -0.00248319067 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | near | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 400 | 0.00165132564 | 0.00190060856 | -0.00143704603 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | far1000 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0498558926 | 0.064555182 | 0.0492158672 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | far800 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0409664011 | 0.0517266139 | 0.0401426769 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | full | all | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0209520999 | 0.0400561035 | 0.017055146 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | mid | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00442452365 | 0.00494248235 | -0.00313919152 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | near | all | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00146469959 | 0.00167774882 | -0.00144542199 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0498558926 | 0.064555182 | 0.0492158672 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0409664011 | 0.0517266139 | 0.0401426769 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | full | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0209520999 | 0.0400561035 | 0.017055146 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00442452365 | 0.00494248235 | -0.00313919152 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | near | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00146469959 | 0.00167774882 | -0.00144542199 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | far1000 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 1074 | 0.039296314 | 0.0522182347 | 0.034627546 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | far800 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 996 | 0.0320833275 | 0.0412427214 | 0.0262068115 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | full | all | ESTIMABLE | 10 | 10 | 8 | 8 | 4900 | 0.0272837332 | 0.0437982825 | 0.0245854627 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | mid | all | ESTIMABLE | 10 | 10 | 8 | 8 | 2826 | 0.0319956795 | 0.0434966344 | 0.0278340119 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | near | all | ESTIMABLE | 10 | 10 | 8 | 8 | 1000 | 0.00218940423 | 0.00259595052 | 0.000192914843 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1074 | 0.039296314 | 0.0522182347 | 0.034627546 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 996 | 0.0320833275 | 0.0412427214 | 0.0262068115 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 2674 | 0.0202935609 | 0.0343182404 | 0.0107486444 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1200 | 0.00867060223 | 0.00913240109 | -0.00741969051 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 400 | 0.00250980008 | 0.00286163877 | -0.00250756637 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | far1000 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0432707582 | 0.0570889916 | 0.0396802365 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | far800 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0354545003 | 0.0451059359 | 0.0308719426 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | full | all | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0203692894 | 0.0357284504 | 0.0108087474 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | mid | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00842417052 | 0.00873079428 | -0.00803316276 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | near | all | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00251765278 | 0.0028892661 | -0.00250708709 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0432707582 | 0.0570889916 | 0.0396802365 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0354545003 | 0.0451059359 | 0.0308719426 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0203692894 | 0.0357284504 | 0.0108087474 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00842417052 | 0.00873079428 | -0.00803316276 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00251765278 | 0.0028892661 | -0.00250708709 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | far1000 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1473 | 0.0856348109 | 0.0916136627 | 0.0830866073 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | far800 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1221 | 0.0836953688 | 0.0885520458 | 0.0798061418 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | full | all | ESTIMABLE | 10 | 10 | 7 | 7 | 5443 | 0.0225517115 | 0.0400054496 | 0.0167773398 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | mid | all | ESTIMABLE | 10 | 10 | 7 | 7 | 2955 | 0.0202819472 | 0.0302466947 | 0.0122006548 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | near | all | ESTIMABLE | 10 | 10 | 7 | 7 | 1000 | 0.00236200399 | 0.0026741462 | -0.00234379998 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1473 | 0.0856348109 | 0.0916136627 | 0.0830866073 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1221 | 0.0836953688 | 0.0885520458 | 0.0798061418 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | full | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 4688 | 0.0227422174 | 0.0393887113 | 0.0154694215 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 2400 | 0.0166856022 | 0.0229688225 | 0.005872318 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | near | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 800 | 0.00247184381 | 0.00282796018 | -0.00244724922 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | far1000 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1412 | 0.0396496569 | 0.0511795936 | 0.0312660336 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | far800 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1249 | 0.032468843 | 0.0398064858 | 0.0225624852 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | full | all | ESTIMABLE | 6 | 6 | 4 | 4 | 3792 | 0.021505008 | 0.035177864 | 0.0101200985 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | mid | all | ESTIMABLE | 6 | 6 | 4 | 4 | 1780 | 0.0167492309 | 0.0213507379 | -0.00123734195 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | near | all | ESTIMABLE | 6 | 6 | 4 | 4 | 600 | 0.00272446952 | 0.00310846842 | -0.00271498378 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1412 | 0.0396496569 | 0.0511795936 | 0.0312660336 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1249 | 0.032468843 | 0.0398064858 | 0.0225624852 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | full | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 3412 | 0.0210108922 | 0.0331830612 | 0.0059776894 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1500 | 0.0120313941 | 0.0124844293 | -0.0119476585 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | near | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 500 | 0.00335786794 | 0.00384885232 | -0.00334589064 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | far1000 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1473 | 0.0861099989 | 0.0920107122 | 0.0834270512 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | far800 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1221 | 0.084254927 | 0.0890629398 | 0.08016757 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | full | all | ESTIMABLE | 10 | 10 | 7 | 7 | 5443 | 0.0226975143 | 0.040229818 | 0.0170293391 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | mid | all | ESTIMABLE | 10 | 10 | 7 | 7 | 2955 | 0.0204802051 | 0.0304985086 | 0.012546366 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | near | all | ESTIMABLE | 10 | 10 | 7 | 7 | 1000 | 0.00228474343 | 0.00258808722 | -0.00226130145 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1473 | 0.0861099989 | 0.0920107122 | 0.0834270512 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1221 | 0.084254927 | 0.0890629398 | 0.08016757 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 4688 | 0.0228599247 | 0.039559292 | 0.0156521034 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 2400 | 0.0168276281 | 0.0231529353 | 0.00614283555 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 800 | 0.00241349357 | 0.00276409628 | -0.00238164616 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | far1000 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1412 | 0.0398668683 | 0.0516172875 | 0.0320015896 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | far800 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1249 | 0.0325740148 | 0.0401025921 | 0.023279822 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | full | all | ESTIMABLE | 6 | 6 | 4 | 4 | 3792 | 0.0215176352 | 0.0354218816 | 0.0106006987 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | mid | all | ESTIMABLE | 6 | 6 | 4 | 4 | 1780 | 0.016591504 | 0.0211644545 | -0.000810234002 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | near | all | ESTIMABLE | 6 | 6 | 4 | 4 | 600 | 0.00262542627 | 0.00300096763 | -0.00261578231 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1412 | 0.0398668683 | 0.0516172875 | 0.0320015896 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1249 | 0.0325740148 | 0.0401025921 | 0.023279822 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 3412 | 0.0209126806 | 0.0333827509 | 0.0064799287 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1500 | 0.0116505252 | 0.01208941 | -0.0115517921 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 500 | 0.0032662142 | 0.00374384045 | -0.00325404295 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | far1000 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1473 | 0.0820314199 | 0.0876753279 | 0.0780473917 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | far800 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1221 | 0.0807036793 | 0.0854277299 | 0.0748223516 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | full | all | ESTIMABLE | 10 | 10 | 7 | 7 | 5443 | 0.0220811788 | 0.038203359 | 0.0139196475 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | mid | all | ESTIMABLE | 10 | 10 | 7 | 7 | 2955 | 0.0204369304 | 0.0301215009 | 0.00927942801 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | near | all | ESTIMABLE | 10 | 10 | 7 | 7 | 1000 | 0.00298227794 | 0.00337908393 | -0.0029724309 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1473 | 0.0820314199 | 0.0876753279 | 0.0780473917 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1221 | 0.0807036793 | 0.0854277299 | 0.0748223516 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | full | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 4688 | 0.0224709365 | 0.0375921436 | 0.0123415344 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 2400 | 0.0175176343 | 0.0236468782 | 0.00288220253 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | near | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 800 | 0.00309634847 | 0.00353626444 | -0.00308327874 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | far1000 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1412 | 0.0378754288 | 0.0482593172 | 0.0261855719 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | far800 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1249 | 0.0313416295 | 0.0377982902 | 0.0175300298 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | full | all | ESTIMABLE | 6 | 6 | 4 | 4 | 3792 | 0.0216389024 | 0.0337963243 | 0.0069817551 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | mid | all | ESTIMABLE | 6 | 6 | 4 | 4 | 1780 | 0.0181947052 | 0.0229112051 | -0.00406600531 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | near | all | ESTIMABLE | 6 | 6 | 4 | 4 | 600 | 0.00333109605 | 0.00379183133 | -0.00332252589 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | far1000 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1412 | 0.0378754288 | 0.0482593172 | 0.0261855719 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | far800 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1249 | 0.0313416295 | 0.0377982902 | 0.0175300298 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | full | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 3412 | 0.0217627154 | 0.0319991888 | 0.0025254174 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | mid | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1500 | 0.0148093408 | 0.0153338783 | -0.0147981587 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | near | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 500 | 0.00396341953 | 0.00454627729 | -0.00395258305 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | far1000 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1473 | 0.0880376895 | 0.0941080792 | 0.0858732387 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | far800 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1221 | 0.0858537892 | 0.0907107458 | 0.0825294838 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | full | all | ESTIMABLE | 10 | 10 | 7 | 7 | 5443 | 0.0230765837 | 0.0412269171 | 0.0183757297 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | mid | all | ESTIMABLE | 10 | 10 | 7 | 7 | 2955 | 0.0205644916 | 0.0307049162 | 0.0138715534 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | near | all | ESTIMABLE | 10 | 10 | 7 | 7 | 1000 | 0.00199417897 | 0.00226371272 | -0.00193713274 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1473 | 0.0880376895 | 0.0941080792 | 0.0858732387 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1221 | 0.0858537892 | 0.0907107458 | 0.0825294838 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 4688 | 0.0231727301 | 0.0406142621 | 0.0171318107 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 2400 | 0.0166034452 | 0.0230420415 | 0.00749266309 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 800 | 0.00213368531 | 0.00245345941 | -0.00205500659 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | far1000 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1412 | 0.0412083063 | 0.0537045461 | 0.034911986 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | far800 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1249 | 0.0335103271 | 0.0417200764 | 0.0260698606 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | full | all | ESTIMABLE | 6 | 6 | 4 | 4 | 3792 | 0.0216551206 | 0.0364701603 | 0.0122743387 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | mid | all | ESTIMABLE | 6 | 6 | 4 | 4 | 1780 | 0.0159537212 | 0.0204449016 | 0.000552186328 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | near | all | ESTIMABLE | 6 | 6 | 4 | 4 | 600 | 0.00231553805 | 0.00265365245 | -0.00228424922 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | far1000 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1412 | 0.0412083063 | 0.0537045461 | 0.034911986 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | far800 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1249 | 0.0335103271 | 0.0417200764 | 0.0260698606 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | full | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 3412 | 0.0207968379 | 0.0344648199 | 0.0083623404 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | mid | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1500 | 0.0103651573 | 0.0107618949 | -0.0101702225 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | near | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 500 | 0.00293420921 | 0.0033643038 | -0.00292063612 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | far1000 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 1074 | 0.0329709304 | 0.0422697383 | 0.00612616916 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | far800 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 996 | 0.0294144356 | 0.0363535478 | -0.00172696546 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | full | all | ESTIMABLE | 10 | 10 | 8 | 8 | 4900 | 0.0137817171 | 0.0211025092 | 0.00312040706 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | mid | all | ESTIMABLE | 10 | 10 | 8 | 8 | 2826 | 0.0154543388 | 0.0205515715 | 0.00204645722 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | near | all | ESTIMABLE | 10 | 10 | 8 | 8 | 1000 | 0.00201526258 | 0.00235816229 | -0.00142692532 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1074 | 0.0329709304 | 0.0422697383 | 0.00612616916 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 996 | 0.0294144356 | 0.0363535478 | -0.00172696546 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 2674 | 0.0238079736 | 0.0347032761 | -0.00698786812 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1200 | 0.0206447438 | 0.0240836683 | -0.0196388902 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 400 | 0.00313523919 | 0.00362307925 | -0.00245116905 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | far1000 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 1074 | 0.0392906951 | 0.0496437544 | 0.0155907241 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | far800 | all | ESTIMABLE | 10 | 4 | 8 | 2 | 996 | 0.0345131614 | 0.0418273128 | 0.00875411257 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | full | all | ESTIMABLE | 10 | 10 | 8 | 8 | 4900 | 0.0102540181 | 0.0167758976 | 0.00124085048 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | mid | all | ESTIMABLE | 10 | 10 | 8 | 8 | 2826 | 0.00924044007 | 0.0130717195 | -0.000883950189 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | near | all | ESTIMABLE | 10 | 10 | 8 | 8 | 1000 | 0.00106843488 | 0.00127466907 | -0.000730876868 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1074 | 0.0392906951 | 0.0496437544 | 0.0155907241 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 996 | 0.0345131614 | 0.0418273128 | 0.00875411257 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 2674 | 0.0212438044 | 0.0345734155 | 0.00202753922 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 1200 | 0.0107713738 | 0.0140221136 | -0.00895239273 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 4 | 4 | 2 | 2 | 400 | 0.00111239412 | 0.00131094453 | -0.000219494391 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | far1000 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1473 | 0.0613434349 | 0.0684491437 | 0.0578454555 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | far800 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1221 | 0.0596829122 | 0.0658664475 | 0.0565219349 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | full | all | ESTIMABLE | 10 | 10 | 7 | 7 | 5443 | 0.0126802904 | 0.0216554404 | 0.00507302208 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | mid | all | ESTIMABLE | 10 | 10 | 7 | 7 | 2955 | 0.00951075174 | 0.0132677584 | -0.000513900659 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | near | all | ESTIMABLE | 10 | 10 | 7 | 7 | 1000 | 0.00128440101 | 0.00146776907 | 0.000876668909 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1473 | 0.0613434349 | 0.0684491437 | 0.0578454555 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1221 | 0.0596829122 | 0.0658664475 | 0.0565219349 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 4688 | 0.016510359 | 0.0278039711 | 0.00650287558 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 2400 | 0.0117144447 | 0.0156421176 | -0.00157553702 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 800 | 0.0015411807 | 0.00178019792 | 0.00131656428 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | far1000 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1473 | 0.0702428099 | 0.0758957163 | 0.0633071447 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | far800 | all | ESTIMABLE | 10 | 8 | 7 | 5 | 1221 | 0.0694127489 | 0.0747759547 | 0.0615362881 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | full | all | ESTIMABLE | 10 | 10 | 7 | 7 | 5443 | 0.0108038786 | 0.0217600327 | 0.00427178963 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | mid | all | ESTIMABLE | 10 | 10 | 7 | 7 | 2955 | 0.00538664107 | 0.00909473507 | -0.000431407164 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | near | all | ESTIMABLE | 10 | 10 | 7 | 7 | 1000 | 0.000290707289 | 0.000369796011 | -7.33786229e-05 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1473 | 0.0702428099 | 0.0758957163 | 0.0633071447 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 1221 | 0.0694127489 | 0.0747759547 | 0.0615362881 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 4688 | 0.0135879164 | 0.0270758487 | 0.00555294072 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 2400 | 0.0054991324 | 0.00877518634 | -0.00125108509 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 8 | 8 | 5 | 5 | 800 | 0.000268390241 | 0.000360627704 | 3.47323443e-05 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | far1000 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 4332 | 0.0757725445 | 0.0788002862 | -0.0135771726 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | far800 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 2645 | 0.0766663934 | 0.0783570101 | -0.0228613097 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | full | all | ESTIMABLE | 14 | 14 | 4 | 4 | 17261 | 0.0433660104 | 0.0521302127 | 0.00781572617 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | mid | all | ESTIMABLE | 14 | 14 | 4 | 4 | 3600 | 0.0533775751 | 0.055601478 | -0.0221941023 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | near | all | ESTIMABLE | 14 | 14 | 4 | 4 | 1268 | 0.0245824105 | 0.0285339177 | -0.0157480887 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 4332 | 0.0757725445 | 0.0788002862 | -0.0135771726 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 2645 | 0.0766663934 | 0.0783570101 | -0.0228613097 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 16778 | 0.0466671768 | 0.0553494778 | 0.00319336646 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 3298 | 0.0567860443 | 0.0587821919 | -0.0334702178 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 1087 | 0.0274488978 | 0.0323572459 | -0.019522566 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | far1000 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 4332 | 0.0272368549 | 0.0300308615 | -0.0166846174 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | far800 | all | ESTIMABLE | 14 | 12 | 4 | 4 | 2645 | 0.0285960087 | 0.0310282777 | -0.0185303759 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | full | all | ESTIMABLE | 14 | 14 | 4 | 4 | 17261 | 0.0267123291 | 0.0313253586 | -0.00306072486 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | mid | all | ESTIMABLE | 14 | 14 | 4 | 4 | 3600 | 0.0310091066 | 0.033486145 | -0.00614293215 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | near | all | ESTIMABLE | 14 | 14 | 4 | 4 | 1268 | 0.0203423451 | 0.02435659 | -0.0073888345 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 4332 | 0.0272368549 | 0.0300308615 | -0.0166846174 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 2645 | 0.0285960087 | 0.0310282777 | -0.0185303759 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 16778 | 0.0247465225 | 0.0286795858 | -0.0103542261 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 3298 | 0.0275262182 | 0.0296771942 | -0.0176093432 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 12 | 12 | 4 | 4 | 1087 | 0.0211764074 | 0.0256941918 | -0.0117685993 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | far1000 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1886 | 0.0523612911 | 0.0542005881 | 0.0500147795 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | far800 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1446 | 0.0506559646 | 0.051792625 | 0.047130587 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | full | all | ESTIMABLE | 12 | 12 | 4 | 4 | 6505 | 0.0279926356 | 0.034767205 | 0.0241968207 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | mid | all | ESTIMABLE | 12 | 12 | 4 | 4 | 3284 | 0.0254185235 | 0.0286715399 | 0.0205235812 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | near | all | ESTIMABLE | 12 | 12 | 4 | 4 | 1071 | 0.00792517535 | 0.00923404163 | 0.00649083373 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1886 | 0.0523612911 | 0.0542005881 | 0.0500147795 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1446 | 0.0506559646 | 0.051792625 | 0.047130587 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 5823 | 0.027556088 | 0.0336255057 | 0.0222649048 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 2777 | 0.0246145831 | 0.026864077 | 0.0177386644 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 896 | 0.00752106901 | 0.00883606785 | 0.0055186191 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | far1000 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1886 | 0.0353570844 | 0.03662682 | 0.0275924279 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | far800 | all | ESTIMABLE | 12 | 10 | 4 | 4 | 1446 | 0.0344091662 | 0.0355790501 | 0.0276429823 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | full | all | ESTIMABLE | 12 | 12 | 4 | 4 | 6505 | 0.0159099178 | 0.0200725338 | 0.00735982023 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | mid | all | ESTIMABLE | 12 | 12 | 4 | 4 | 3284 | 0.0150693152 | 0.0180367732 | 0.00742050851 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | near | all | ESTIMABLE | 12 | 12 | 4 | 4 | 1071 | 0.00691940674 | 0.0079619408 | 0.00319195511 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1886 | 0.0353570844 | 0.03662682 | 0.0275924279 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 1446 | 0.0344091662 | 0.0355790501 | 0.0276429823 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 5823 | 0.0160769554 | 0.0197618348 | 0.00656386253 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 2777 | 0.0148142465 | 0.0170494863 | 0.00584448137 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 10 | 10 | 4 | 4 | 896 | 0.00702978605 | 0.00808845315 | 0.00278494967 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | far1000 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0337425817 | 0.0441709833 | 0.0129896213 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | far800 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0306117783 | 0.0376729941 | 0.0054586814 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | full | all | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0147088323 | 0.0276945142 | 0.00261662538 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | mid | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00328497894 | 0.00436967931 | -0.00253217534 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | near | all | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.000395357833 | 0.000436693842 | -0.000316203326 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0337425817 | 0.0441709833 | 0.0129896213 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0306117783 | 0.0376729941 | 0.0054586814 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0147088323 | 0.0276945142 | 0.00261662538 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00328497894 | 0.00436967931 | -0.00253217534 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.000395357833 | 0.000436693842 | -0.000316203326 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | far1000 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0333691824 | 0.0446489949 | 0.0187906933 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | far800 | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0298456263 | 0.0376899627 | 0.0114038729 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | full | all | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0154310536 | 0.0281267784 | 0.00478203818 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | mid | all | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00590894223 | 0.00787601768 | -0.0028942873 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | near | all | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00115779768 | 0.00137642813 | 0.000920938943 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1701 | 0.0333691824 | 0.0446489949 | 0.0187906933 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1454 | 0.0298456263 | 0.0376899627 | 0.0114038729 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 4101 | 0.0154310536 | 0.0281267784 | 0.00478203818 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 1800 | 0.00590894223 | 0.00787601768 | -0.0028942873 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 6 | 6 | 3 | 3 | 600 | 0.00115779768 | 0.00137642813 | 0.000920938943 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | far1000 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1412 | 0.0276556037 | 0.0320496713 | 0.00801352387 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | far800 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1249 | 0.0265977897 | 0.0306750608 | 0.00358109288 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | full | all | ESTIMABLE | 6 | 6 | 4 | 4 | 3792 | 0.0102214659 | 0.0163219044 | 0.000649955071 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | mid | all | ESTIMABLE | 6 | 6 | 4 | 4 | 1780 | 0.00405232778 | 0.00562853927 | -0.00181272714 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | near | all | ESTIMABLE | 6 | 6 | 4 | 4 | 600 | 0.000357793556 | 0.000447323151 | 2.63418937e-06 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1412 | 0.0276556037 | 0.0320496713 | 0.00801352387 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1249 | 0.0265977897 | 0.0306750608 | 0.00358109288 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 3412 | 0.0127747384 | 0.0202280916 | 0.000788752522 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1500 | 0.00428222127 | 0.00571865436 | -0.00249911578 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 500 | 0.000370774305 | 0.000473398599 | -6.23243219e-05 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | far1000 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1412 | 0.0247535878 | 0.0316134444 | 0.00576201529 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | far800 | all | ESTIMABLE | 6 | 5 | 4 | 3 | 1249 | 0.0235063765 | 0.0299421714 | 0.00178912824 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | full | all | ESTIMABLE | 6 | 6 | 4 | 4 | 3792 | 0.0108069501 | 0.0168200791 | 0.00121873429 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | mid | all | ESTIMABLE | 6 | 6 | 4 | 4 | 1780 | 0.00670055459 | 0.00821973975 | 0.000845748672 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | near | all | ESTIMABLE | 6 | 6 | 4 | 4 | 600 | 0.00116755411 | 0.00136998894 | 0.000345764906 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | far1000 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1412 | 0.0247535878 | 0.0316134444 | 0.00576201529 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | far800 | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1249 | 0.0235063765 | 0.0299421714 | 0.00178912824 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | full | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 3412 | 0.012867541 | 0.0199504373 | 0.00289360385 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | mid | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 1500 | 0.00690616168 | 0.00807734875 | 0.00278493894 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | near | JOINT_FIXED | ESTIMABLE | 5 | 5 | 3 | 3 | 500 | 0.00137633192 | 0.00162418704 | 0.000641426761 |

配对RAW−S、Flow−Direct和Flow−RAW均保留role、人口和窗口，正收益=control−candidate；全部比较及匿名组支持见P0_PAIRED_COMPARISONS.csv。RAW信息差别与Flow预测头差别不能合并归因。

| 来源 | role | G | seed | 候选 | 对照 | 窗口 | 人口 | 状态 | 收益 | 改善组/组 | 改善电池/电池 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.00775200344 | 5/9 | 11/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | 0.000134728609 | 5/9 | 11/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.00812762028 | 5/9 | 12/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | 5.09205768e-05 | 5/9 | 12/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -0.000359887082 | 4/9 | 16/29 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.00112534238 | 6/9 | 18/29 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.00221544598 | 5/9 | 19/29 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.000621326033 | 6/9 | 17/29 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | -7.73391079e-05 | 4/9 | 12/29 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | 8.48437268e-05 | 4/9 | 11/29 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00775200344 | 5/9 | 11/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.000134728609 | 5/9 | 11/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00812762028 | 5/9 | 12/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | 5.09205768e-05 | 5/9 | 12/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | -0.00146303083 | 3/9 | 9/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | -0.00129217815 | 5/9 | 11/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | -0.000568537154 | 4/9 | 11/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | -0.000157670063 | 5/9 | 11/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | -0.000756737842 | 2/9 | 5/21 |
| ISU_ILCC | historical_test | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.000381191581 | 3/9 | 7/21 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.00946411146 | 2/4 | 6/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | 0.00962394849 | 4/4 | 9/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.00930726524 | 2/4 | 7/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | 0.0101434286 | 4/4 | 9/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | 0.00355971079 | 3/4 | 10/14 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | 0.00601544306 | 4/4 | 12/14 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.00431331168 | 4/4 | 10/14 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.00520455768 | 4/4 | 13/14 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.000537050781 | 4/4 | 11/14 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | 0.000834506693 | 3/4 | 9/14 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00946411146 | 2/4 | 6/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00962394849 | 4/4 | 9/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00930726524 | 2/4 | 7/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0101434286 | 4/4 | 9/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | 0.00379096378 | 3/4 | 9/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00564016835 | 4/4 | 10/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.0045813654 | 4/4 | 9/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.00577947173 | 4/4 | 11/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.000936500344 | 4/4 | 11/12 |
| ISU_ILCC | source_validation | G1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | 0.000369691205 | 2/4 | 7/12 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.0132056726 | 6/9 | 10/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | 0.000587996831 | 5/9 | 9/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.0137244082 | 6/9 | 10/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | 0.000748005297 | 6/9 | 10/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | 0.00495585042 | 5/9 | 14/29 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | 0.00229246375 | 6/9 | 16/29 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.0055725006 | 6/9 | 18/29 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.00190212568 | 7/9 | 19/29 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.000745415648 | 7/9 | 19/29 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | 0.000467650237 | 5/9 | 14/29 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.0132056726 | 6/9 | 10/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.000587996831 | 5/9 | 9/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0137244082 | 6/9 | 10/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | 0.000748005297 | 6/9 | 10/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | 0.00403413286 | 4/9 | 7/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00230282827 | 5/9 | 10/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.00288945658 | 5/9 | 10/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.00163302787 | 7/9 | 13/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 5.28686753e-05 | 6/9 | 12/21 |
| ISU_ILCC | historical_test | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | 9.70512249e-05 | 5/9 | 9/21 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.0114750627 | 3/4 | 8/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | 0.00624021267 | 2/4 | 8/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.0110696712 | 3/4 | 8/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | 0.00635140507 | 2/4 | 5/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | 0.00450701891 | 1/4 | 6/14 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | 0.00471565474 | 4/4 | 11/14 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.00708462537 | 3/4 | 11/14 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.00486892166 | 4/4 | 12/14 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.0014927779 | 4/4 | 12/14 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | 0.00115113034 | 3/4 | 8/14 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.0114750627 | 3/4 | 8/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00624021267 | 2/4 | 8/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0110696712 | 3/4 | 8/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00635140507 | 2/4 | 5/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | 0.00488640394 | 1/4 | 5/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00424329207 | 4/4 | 9/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.00761151717 | 3/4 | 10/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.00544674718 | 4/4 | 10/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.00181461701 | 4/4 | 11/12 |
| ISU_ILCC | source_validation | G1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | 0.000551207587 | 2/4 | 6/12 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.0180620581 | 5/8 | 13/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.00208534245 | 4/8 | 10/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.0180206952 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.00262885898 | 4/8 | 9/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | 0.00857004616 | 7/9 | 19/28 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | 0.0021441111 | 4/9 | 18/28 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.0101379337 | 7/9 | 20/28 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.00112891676 | 5/9 | 17/28 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.000700446051 | 6/9 | 15/28 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | 0.000747257485 | 5/9 | 18/28 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.0180620581 | 5/8 | 13/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.00208534245 | 4/8 | 10/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0180206952 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.00262885898 | 4/8 | 9/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | 0.00703957902 | 6/8 | 11/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00209546444 | 4/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.00624871035 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.00134073217 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.00015244367 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.000601324259 | 4/8 | 11/19 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.0367392549 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | 0.00247311466 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.0363415148 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | 0.00192260894 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | 0.016177524 | 4/4 | 10/12 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | 0.00243027633 | 3/4 | 6/12 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.0173643984 | 4/4 | 10/12 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.00199268815 | 3/4 | 5/12 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.00275040231 | 4/4 | 9/12 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | 0.00178511898 | 3/4 | 7/12 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.0367392549 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00247311466 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0363415148 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00192260894 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | 0.0152988988 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00198940569 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.0155398579 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.00151642588 | 3/4 | 5/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.00191855595 | 3/4 | 7/10 |
| ISU_ILCC | source_validation | G2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | 0.00158376182 | 3/4 | 7/10 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.000756369352 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | 0.000193045774 | 4/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.00154063779 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.000417770504 | 4/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -0.000160062542 | 7/9 | 18/28 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | 0.00375075102 | 6/9 | 19/28 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.0021185437 | 6/9 | 18/28 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.00250971032 | 6/9 | 17/28 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.000279262414 | 6/9 | 15/28 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | 0.0010994218 | 5/9 | 18/28 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.000756369352 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.000193045774 | 4/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00154063779 | 5/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.000417770504 | 4/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | -0.000354424934 | 6/8 | 13/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00375148201 | 5/8 | 13/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.0019011111 | 6/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.0026419418 | 5/8 | 11/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.000297133198 | 6/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.000279995454 | 4/8 | 11/19 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.00693882818 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | 0.00219074812 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.00681923421 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | 0.00166975056 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | 0.00133056343 | 3/4 | 9/12 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | 0.00214847935 | 3/4 | 6/12 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.000866188027 | 2/4 | 7/12 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.00174864322 | 3/4 | 6/12 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | -2.40847562e-05 | 3/4 | 6/12 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | 0.00169310769 | 3/4 | 8/12 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00693882818 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00219074812 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00681923421 | 4/4 | 8/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00166975056 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | 0.000807334899 | 3/4 | 7/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00169923611 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | -3.08947259e-05 | 2/4 | 5/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.00124812962 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | -0.000256903385 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | 0.00149085172 | 3/4 | 8/10 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | all | ESTIMABLE | 0.0358616656 | 9/9 | 18/21 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | all | ESTIMABLE | 0.0354554486 | 8/9 | 17/21 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | all | ESTIMABLE | 0.0132875152 | 7/9 | 21/29 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | all | ESTIMABLE | 0.0112410675 | 6/9 | 19/29 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | all | ESTIMABLE | 0.00103327981 | 5/9 | 16/29 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.0358616656 | 9/9 | 18/21 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0354554486 | 8/9 | 17/21 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | JOINT_FIXED | ESTIMABLE | 0.012004672 | 6/9 | 13/21 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | JOINT_FIXED | ESTIMABLE | 0.00726612029 | 5/9 | 11/21 |
| ISU_ILCC | historical_test | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | JOINT_FIXED | ESTIMABLE | 0.000174767969 | 4/9 | 9/21 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | all | ESTIMABLE | 0.0208554196 | 6/8 | 15/19 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | all | ESTIMABLE | 0.0231094987 | 6/8 | 14/19 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | all | ESTIMABLE | 0.0136219917 | 8/9 | 21/28 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | all | ESTIMABLE | 0.0137336056 | 6/9 | 18/28 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | all | ESTIMABLE | 0.00220157295 | 6/9 | 18/28 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.0208554196 | 6/8 | 15/19 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0231094987 | 6/8 | 14/19 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | JOINT_FIXED | ESTIMABLE | 0.0136750996 | 7/8 | 16/19 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | JOINT_FIXED | ESTIMABLE | 0.0130000834 | 6/8 | 12/19 |
| ISU_ILCC | historical_test | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | JOINT_FIXED | ESTIMABLE | 0.00351265406 | 6/8 | 13/19 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | -0.005673853 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.0126570623 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | -0.00467750237 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.00786202118 | 1/2 | 1/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -0.00254733516 | 1/8 | 1/10 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.0163817219 | 2/8 | 2/10 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | -0.00232365679 | 2/8 | 3/10 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | -0.0191782938 | 2/8 | 4/10 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | -0.00018070732 | 3/8 | 4/10 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | -0.000357011606 | 4/8 | 5/10 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.005673853 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.0126570623 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | -0.00467750237 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.00786202118 | 1/2 | 1/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | -0.0011635057 | 1/2 | 1/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00230148993 | 2/2 | 2/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.00254679749 | 2/2 | 3/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.0149860496 | 2/2 | 4/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.000765379076 | 2/2 | 3/4 |
| MATR | historical_test | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | 0.00148391354 | 2/2 | 3/4 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | -0.00589253803 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.0164867102 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | -0.00495558146 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.0111207748 | 1/3 | 1/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -0.000598369333 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.00552104632 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.00344440247 | 3/3 | 6/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | 0.00148441858 | 2/3 | 5/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.000958456875 | 3/3 | 6/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | -0.000306901919 | 1/3 | 1/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.00589253803 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.0164867102 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | -0.00495558146 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.0111207748 | 1/3 | 1/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | -0.000598369333 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | -0.00552104632 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.00344440247 | 3/3 | 6/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.00148441858 | 2/3 | 5/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.000958456875 | 3/3 | 6/6 |
| MATR | source_validation | MG1 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.000306901919 | 1/3 | 1/6 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | -0.000626713548 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.00632538361 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | -0.000462138699 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.00266889184 | 1/2 | 1/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -0.000249847344 | 1/8 | 1/10 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.0135020161 | 2/8 | 2/10 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | -0.000220944621 | 2/8 | 3/10 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | -0.0165413406 | 2/8 | 2/10 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 2.11579186e-06 | 4/8 | 6/10 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | -0.000174141647 | 2/8 | 2/10 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.000626713548 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.00632538361 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | -0.000462138699 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.00266889184 | 1/2 | 1/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | -0.000117754319 | 1/2 | 1/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | 0.00351441268 | 2/2 | 2/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.000283709241 | 2/2 | 3/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | 0.0119741416 | 2/2 | 2/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.000135457294 | 2/2 | 4/4 |
| MATR | historical_test | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | 0.000625439109 | 1/2 | 1/4 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | -0.000603305661 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.0099015758 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | -0.000437067169 | 0/3 | 1/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.00560887406 | 1/3 | 3/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -3.09534482e-05 | 1/3 | 1/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.00493823584 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.000401748735 | 3/3 | 6/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | -0.00251522829 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.00013283589 | 3/3 | 6/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | -0.00135985511 | 0/3 | 1/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.000603305661 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.0099015758 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | -0.000437067169 | 0/3 | 1/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.00560887406 | 1/3 | 3/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | -3.09534482e-05 | 1/3 | 1/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | -0.00493823584 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.000401748735 | 3/3 | 6/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | -0.00251522829 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.00013283589 | 3/3 | 6/6 |
| MATR | source_validation | MG1 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.00135985511 | 0/3 | 1/6 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.00360339101 | 5/5 | 7/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.020687985 | 1/5 | 1/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.0029916895 | 4/5 | 7/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.0210207671 | 1/5 | 2/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | 0.000470532614 | 5/7 | 7/10 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.00940088839 | 1/7 | 2/10 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | -0.000154983209 | 4/7 | 4/10 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | -0.0109261786 | 1/7 | 2/10 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | -0.000620273945 | 0/7 | 0/10 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | -0.00169787693 | 1/7 | 1/10 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00360339101 | 5/5 | 7/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.020687985 | 1/5 | 1/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0029916895 | 4/5 | 7/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.0210207671 | 1/5 | 2/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | 0.000271280912 | 3/5 | 5/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | -0.00596057748 | 1/5 | 2/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | -0.000832032164 | 2/5 | 2/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | -0.00580318958 | 1/5 | 2/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | -0.000624504656 | 0/5 | 0/8 |
| MATR | historical_test | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.00155516776 | 1/5 | 1/8 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | 0.00177422812 | 2/3 | 4/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.013121841 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | 0.00112721346 | 1/3 | 2/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.00783525306 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -0.000133894498 | 1/4 | 2/6 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.0108319524 | 0/4 | 1/6 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | -0.00144547437 | 1/4 | 1/6 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | -0.0114941506 | 1/4 | 1/6 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | -0.00060662653 | 0/4 | 0/6 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | -0.00216354195 | 0/4 | 0/6 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00177422812 | 2/3 | 4/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.013121841 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00112721346 | 1/3 | 2/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.00783525306 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | -0.000751823183 | 0/3 | 1/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | -0.00889517444 | 0/3 | 1/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | -0.0027779467 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | -0.0079031791 | 1/3 | 1/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | -0.000605551585 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 42 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.0025870876 | 0/3 | 0/5 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | -0.0019276906 | 0/5 | 0/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.0266942546 | 0/5 | 0/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | -0.00159886221 | 1/5 | 1/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.026170877 | 0/5 | 0/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -0.00037906938 | 1/7 | 1/10 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.0103962933 | 1/7 | 2/10 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | -8.42864126e-05 | 3/7 | 6/10 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | -0.0110537398 | 2/7 | 2/10 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.000290564455 | 7/7 | 10/10 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | -0.000709777965 | 2/7 | 2/10 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.0019276906 | 0/5 | 0/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.0266942546 | 0/5 | 0/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | -0.00159886221 | 1/5 | 1/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.026170877 | 0/5 | 0/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | -0.00031280531 | 1/5 | 1/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | -0.00666237101 | 1/5 | 2/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.000224182856 | 3/5 | 6/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | -0.00488900046 | 2/5 | 2/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.000279808263 | 5/5 | 8/8 |
| MATR | historical_test | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.000592504603 | 2/5 | 2/8 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | all | ESTIMABLE | -0.00134143797 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | all | ESTIMABLE | -0.0164547185 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | all | ESTIMABLE | -0.000936312269 | 1/3 | 1/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | all | ESTIMABLE | -0.0100039506 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | all | ESTIMABLE | -0.0001374854 | 2/4 | 3/6 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | all | ESTIMABLE | -0.0108481705 | 0/4 | 1/6 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | all | ESTIMABLE | 0.000637782787 | 3/4 | 5/6 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | all | ESTIMABLE | -0.00925316663 | 1/4 | 2/6 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | all | ESTIMABLE | 0.00030988822 | 4/4 | 6/6 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | all | ESTIMABLE | -0.00114798394 | 1/4 | 2/6 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.00134143797 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far1000 | JOINT_FIXED | ESTIMABLE | -0.0164547185 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | far800 | JOINT_FIXED | ESTIMABLE | -0.000936312269 | 1/3 | 1/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | far800 | JOINT_FIXED | ESTIMABLE | -0.0100039506 | 0/3 | 0/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | full | JOINT_FIXED | ESTIMABLE | 0.000115842726 | 2/3 | 3/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | full | JOINT_FIXED | ESTIMABLE | -0.00792929695 | 0/3 | 1/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | mid | JOINT_FIXED | ESTIMABLE | 0.00128536789 | 3/3 | 5/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | mid | JOINT_FIXED | ESTIMABLE | -0.00345899565 | 1/3 | 2/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | HierMamba_Direct_A | near | JOINT_FIXED | ESTIMABLE | 0.000332004991 | 3/3 | 5/5 |
| MATR | source_validation | MG2 | 3407 | HierMamba_Flow_A | Ridge_RAW_A | near | JOINT_FIXED | ESTIMABLE | -0.00155787729 | 0/3 | 1/5 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | all | ESTIMABLE | 0.00631976466 | 1/2 | 2/4 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | all | ESTIMABLE | 0.00509872575 | 1/2 | 2/4 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | all | ESTIMABLE | -0.00352769901 | 2/8 | 3/10 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | all | ESTIMABLE | -0.00621389877 | 1/8 | 1/10 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | all | ESTIMABLE | -0.000946827703 | 2/8 | 2/10 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00631976466 | 1/2 | 2/4 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00509872575 | 1/2 | 2/4 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | JOINT_FIXED | ESTIMABLE | -0.00256416916 | 1/2 | 2/4 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | JOINT_FIXED | ESTIMABLE | -0.00987336999 | 0/2 | 0/4 |
| MATR | historical_test | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | JOINT_FIXED | ESTIMABLE | -0.00202284507 | 0/2 | 0/4 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | all | ESTIMABLE | 0.00889937501 | 3/5 | 4/8 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | all | ESTIMABLE | 0.00972983668 | 3/5 | 4/8 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | all | ESTIMABLE | -0.00187641187 | 4/7 | 4/10 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | all | ESTIMABLE | -0.00412411066 | 2/7 | 2/10 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | all | ESTIMABLE | -0.000993693719 | 0/7 | 0/10 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00889937501 | 3/5 | 4/8 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | JOINT_FIXED | ESTIMABLE | 0.00972983668 | 3/5 | 4/8 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | JOINT_FIXED | ESTIMABLE | -0.00292244263 | 2/5 | 2/8 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | JOINT_FIXED | ESTIMABLE | -0.00621531234 | 0/5 | 0/8 |
| MATR | historical_test | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | JOINT_FIXED | ESTIMABLE | -0.00127279046 | 0/5 | 0/8 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | all | ESTIMABLE | 0.0485356896 | 4/4 | 11/12 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | all | ESTIMABLE | 0.0480703847 | 4/4 | 11/12 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | all | ESTIMABLE | 0.0166536812 | 4/4 | 12/14 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | all | ESTIMABLE | 0.0223684685 | 3/4 | 10/14 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | all | ESTIMABLE | 0.00424006538 | 3/4 | 8/14 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.0485356896 | 4/4 | 11/12 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0480703847 | 4/4 | 11/12 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | JOINT_FIXED | ESTIMABLE | 0.0219206542 | 4/4 | 11/12 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | JOINT_FIXED | ESTIMABLE | 0.0292598261 | 3/4 | 9/12 |
| ISU_ILCC | source_validation | G1 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | JOINT_FIXED | ESTIMABLE | 0.00627249046 | 2/4 | 7/12 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | all | ESTIMABLE | 0.0170042067 | 3/4 | 7/10 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | all | ESTIMABLE | 0.0162467985 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | all | ESTIMABLE | 0.0120827178 | 4/4 | 8/12 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | all | ESTIMABLE | 0.0103492083 | 3/4 | 7/12 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | all | ESTIMABLE | 0.00100576861 | 3/4 | 6/12 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.0170042067 | 3/4 | 7/10 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0162467985 | 3/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | JOINT_FIXED | ESTIMABLE | 0.0114791327 | 3/4 | 7/10 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | JOINT_FIXED | ESTIMABLE | 0.00980033661 | 2/4 | 6/10 |
| ISU_ILCC | source_validation | G2 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | JOINT_FIXED | ESTIMABLE | 0.000491282958 | 2/4 | 4/10 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | all | ESTIMABLE | 0.00037339934 | 2/3 | 3/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | all | ESTIMABLE | 0.000766152065 | 2/3 | 3/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | all | ESTIMABLE | -0.000722221303 | 1/3 | 2/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | all | ESTIMABLE | -0.0026239633 | 0/3 | 1/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | all | ESTIMABLE | -0.000762439842 | 0/3 | 0/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00037339934 | 2/3 | 3/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | JOINT_FIXED | ESTIMABLE | 0.000766152065 | 2/3 | 3/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | JOINT_FIXED | ESTIMABLE | -0.000722221303 | 1/3 | 2/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | JOINT_FIXED | ESTIMABLE | -0.0026239633 | 0/3 | 1/6 |
| MATR | source_validation | MG1 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | JOINT_FIXED | ESTIMABLE | -0.000762439842 | 0/3 | 0/6 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | all | ESTIMABLE | 0.00290201589 | 2/3 | 2/5 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | all | ESTIMABLE | 0.0030914132 | 2/3 | 2/5 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | all | ESTIMABLE | -0.000585484155 | 1/4 | 1/6 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | all | ESTIMABLE | -0.00264822681 | 1/4 | 2/6 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | all | ESTIMABLE | -0.00080976055 | 0/4 | 0/6 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far1000 | JOINT_FIXED | ESTIMABLE | 0.00290201589 | 2/3 | 2/5 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | far800 | JOINT_FIXED | ESTIMABLE | 0.0030914132 | 2/3 | 2/5 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | full | JOINT_FIXED | ESTIMABLE | -9.28025383e-05 | 1/3 | 1/5 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | mid | JOINT_FIXED | ESTIMABLE | -0.00262394041 | 1/3 | 2/5 |
| MATR | source_validation | MG2 | 不可估 | Ridge_RAW_A | Ridge_S_A | near | JOINT_FIXED | ESTIMABLE | -0.00100555762 | 0/3 | 0/5 |

## P0：共同水平与中心化误差的条件分解

以下只使用同组全部成员的共同标签坐标，至少2个不同物理电池。平方误差有total=common+centered恒等式；MAE三项不可加。诊断人口与权重不是原主MAE人口；中心化项不是纯个体老化方差。source_validation才进入机制解释，historical_test仅描述。完整不可估原因与逐组分母见CONDITION_DECOMPOSITION.csv。

| 来源 | role | G | 模型 | seed | 窗口 | 可估组/注册组 | 估计电池出现 | 共同cell-points | 总MSE | 共同MSE | 中心化MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | far1000 | 3/9 | 8 | 1145 | 0.000643671977 | 0.000288536918 | 0.000355135059 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | far800 | 3/9 | 8 | 799 | 0.000747244738 | 0.00037756528 | 0.000369679458 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | full | 8/9 | 28 | 10400 | 0.000553995091 | 0.000396178046 | 0.000157817045 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | mid | 8/9 | 28 | 4623 | 0.000783972465 | 0.000604088416 | 0.00017988405 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 3407 | near | 8/9 | 28 | 1982 | 0.000248402207 | 0.000197709762 | 5.06924446e-05 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | far1000 | 3/9 | 8 | 1145 | 0.000555846249 | 0.000215768242 | 0.000340078007 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | far800 | 3/9 | 8 | 799 | 0.00064994972 | 0.000294806996 | 0.000355142724 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | full | 8/9 | 28 | 10400 | 0.000481597112 | 0.000322745552 | 0.00015885156 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | mid | 8/9 | 28 | 4623 | 0.00064201577 | 0.000447767387 | 0.000194248383 |
| ISU_ILCC | historical_test | G1 | HierMamba_Direct_A | 42 | near | 8/9 | 28 | 1982 | 0.000235406571 | 0.000183690959 | 5.17156126e-05 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | far1000 | 3/9 | 8 | 1145 | 0.000538201032 | 0.000210517966 | 0.000327683066 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | far800 | 3/9 | 8 | 799 | 0.000626144321 | 0.000283637334 | 0.000342506987 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | full | 8/9 | 28 | 10400 | 0.000407645894 | 0.000256149352 | 0.000151496542 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | mid | 8/9 | 28 | 4623 | 0.00054103203 | 0.000358706824 | 0.000182325206 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 3407 | near | 8/9 | 28 | 1982 | 0.000228124161 | 0.000175688926 | 5.24352344e-05 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | far1000 | 3/9 | 8 | 1145 | 0.000718480261 | 0.000386249852 | 0.00033223041 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | far800 | 3/9 | 8 | 799 | 0.000782422913 | 0.000434972963 | 0.00034744995 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | full | 8/9 | 28 | 10400 | 0.000485795279 | 0.000339691042 | 0.000146104237 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | mid | 8/9 | 28 | 4623 | 0.000523737868 | 0.000336455956 | 0.000187281912 |
| ISU_ILCC | historical_test | G1 | HierMamba_Flow_A | 42 | near | 8/9 | 28 | 1982 | 0.000226087298 | 0.000173187547 | 5.28997512e-05 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | far1000 | 3/9 | 8 | 1145 | 0.000955291719 | 0.000550808988 | 0.000404482731 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | far800 | 3/9 | 8 | 799 | 0.00106360867 | 0.000646159458 | 0.000417449209 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | full | 8/9 | 28 | 10400 | 0.000373887861 | 0.000195021711 | 0.00017886615 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | mid | 8/9 | 28 | 4623 | 0.000644383673 | 0.00040933004 | 0.000235053633 |
| ISU_ILCC | historical_test | G1 | Ridge_RAW_A | 不可估 | near | 8/9 | 28 | 1982 | 0.00019989538 | 0.000133651299 | 6.62440806e-05 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | far1000 | 3/9 | 8 | 1145 | 0.00430706559 | 0.00398649537 | 0.000320570223 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | far800 | 3/9 | 8 | 799 | 0.00489878395 | 0.00456386778 | 0.000334916174 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | full | 8/9 | 28 | 10400 | 0.00125592743 | 0.00100908596 | 0.000246841474 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | mid | 8/9 | 28 | 4623 | 0.00205350203 | 0.00174657313 | 0.000306928897 |
| ISU_ILCC | historical_test | G1 | Ridge_S_A | 不可估 | near | 8/9 | 28 | 1982 | 0.000370930508 | 0.000315138194 | 5.57923139e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | far1000 | 4/9 | 10 | 3444 | 0.000718275501 | 0.000674631034 | 4.36444677e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | far800 | 4/9 | 10 | 2366 | 0.000714193311 | 0.000672505663 | 4.16876473e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | full | 9/9 | 28 | 11148 | 0.000775795672 | 0.000362087825 | 0.000413707847 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | mid | 9/9 | 28 | 4432 | 0.0009942394 | 0.000365034619 | 0.000629204781 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 3407 | near | 9/9 | 28 | 2075 | 0.000469503011 | 0.000324405993 | 0.000145097018 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | far1000 | 4/9 | 10 | 3444 | 0.00140773881 | 0.00132596461 | 8.17741936e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | far800 | 4/9 | 10 | 2366 | 0.00130528415 | 0.00122841952 | 7.68646308e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | full | 9/9 | 28 | 11148 | 0.00127418607 | 0.000826079297 | 0.000448106774 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | mid | 9/9 | 28 | 4432 | 0.00153726104 | 0.000881010605 | 0.000656250438 |
| ISU_ILCC | historical_test | G2 | HierMamba_Direct_A | 42 | near | 9/9 | 28 | 2075 | 0.000505618168 | 0.00035495201 | 0.000150666158 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | far1000 | 4/9 | 10 | 3444 | 0.00126957148 | 0.00123754209 | 3.20293952e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | far800 | 4/9 | 10 | 2366 | 0.00113883502 | 0.00111891836 | 1.99166679e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | full | 9/9 | 28 | 11148 | 0.000935284863 | 0.000511127111 | 0.000424157752 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | mid | 9/9 | 28 | 4432 | 0.00102608659 | 0.000389165242 | 0.000636921346 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 3407 | near | 9/9 | 28 | 2075 | 0.000472692526 | 0.000328649327 | 0.000144043199 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | far1000 | 4/9 | 10 | 3444 | 0.00157699021 | 0.00154431176 | 3.26784465e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | far800 | 4/9 | 10 | 2366 | 0.00140373167 | 0.00138335896 | 2.03727074e-05 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | full | 9/9 | 28 | 11148 | 0.00105206508 | 0.000626211134 | 0.000425853945 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | mid | 9/9 | 28 | 4432 | 0.00111118284 | 0.000473712331 | 0.000637470512 |
| ISU_ILCC | historical_test | G2 | HierMamba_Flow_A | 42 | near | 9/9 | 28 | 2075 | 0.000482943158 | 0.000339349268 | 0.000143593891 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | far1000 | 4/9 | 10 | 3444 | 0.00101142858 | 0.000962655881 | 4.87727015e-05 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | far800 | 4/9 | 10 | 2366 | 0.000825074114 | 0.0007822177 | 4.28564145e-05 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | full | 9/9 | 28 | 11148 | 0.000963011058 | 0.000495609513 | 0.000467401545 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | mid | 9/9 | 28 | 4432 | 0.00110502375 | 0.000397483066 | 0.000707540687 |
| ISU_ILCC | historical_test | G2 | Ridge_RAW_A | 不可估 | near | 9/9 | 28 | 2075 | 0.000439669161 | 0.000281441775 | 0.000158227386 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | far1000 | 4/9 | 10 | 3444 | 0.00292419805 | 0.00282366049 | 0.000100537556 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | far800 | 4/9 | 10 | 2366 | 0.00299235402 | 0.0028829074 | 0.000109446618 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | full | 9/9 | 28 | 11148 | 0.00191664612 | 0.00146675967 | 0.000449886454 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | mid | 9/9 | 28 | 4432 | 0.00203383284 | 0.00139837125 | 0.000635461584 |
| ISU_ILCC | historical_test | G2 | Ridge_S_A | 不可估 | near | 9/9 | 28 | 2075 | 0.00061776808 | 0.000468952817 | 0.000148815263 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | far1000 | 2/4 | 7 | 2601 | 0.000664034123 | 0.000451582405 | 0.000212451718 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | far800 | 2/4 | 7 | 1535 | 0.000747329843 | 0.00058177629 | 0.000165553553 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | full | 4/4 | 14 | 9638 | 0.00121830901 | 0.000457452349 | 0.000760856663 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | mid | 4/4 | 14 | 2447 | 0.00171525259 | 0.000788730543 | 0.000926522047 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 3407 | near | 4/4 | 14 | 984 | 0.000901867696 | 0.000673927625 | 0.000227940071 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | far1000 | 2/4 | 7 | 2601 | 0.000579426063 | 0.000362774091 | 0.000216651971 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | far800 | 2/4 | 7 | 1535 | 0.000647550638 | 0.000478044313 | 0.000169506325 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | full | 4/4 | 14 | 9638 | 0.00111491925 | 0.000331208867 | 0.000783710382 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | mid | 4/4 | 14 | 2447 | 0.00155465595 | 0.000616315085 | 0.000938340862 |
| ISU_ILCC | source_validation | G1 | HierMamba_Direct_A | 42 | near | 4/4 | 14 | 984 | 0.000883985038 | 0.00065407816 | 0.000229906878 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | far1000 | 2/4 | 7 | 2601 | 0.000547795198 | 0.000348016252 | 0.000199778947 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | far800 | 2/4 | 7 | 1535 | 0.000636192243 | 0.000479252162 | 0.000156940081 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | full | 4/4 | 14 | 9638 | 0.00101196546 | 0.000257606287 | 0.000754359175 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | mid | 4/4 | 14 | 2447 | 0.00139712888 | 0.000474500492 | 0.000922628387 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 3407 | near | 4/4 | 14 | 984 | 0.000859197744 | 0.000631336393 | 0.000227861351 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | far1000 | 2/4 | 7 | 2601 | 0.000580053333 | 0.000374798707 | 0.000205254626 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | far800 | 2/4 | 7 | 1535 | 0.000671416309 | 0.00051013953 | 0.000161276779 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | full | 4/4 | 14 | 9638 | 0.00101809471 | 0.000247842764 | 0.00077025195 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | mid | 4/4 | 14 | 2447 | 0.00142665441 | 0.000484493136 | 0.000942161273 |
| ISU_ILCC | source_validation | G1 | HierMamba_Flow_A | 42 | near | 4/4 | 14 | 984 | 0.000870338889 | 0.000639868613 | 0.000230470276 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | far1000 | 2/4 | 7 | 2601 | 0.000958126298 | 0.000743887189 | 0.000214239109 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | far800 | 2/4 | 7 | 1535 | 0.00113121681 | 0.000958472994 | 0.000172743816 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | full | 4/4 | 14 | 9638 | 0.00137170037 | 0.000520472309 | 0.000851228059 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | mid | 4/4 | 14 | 2447 | 0.00167418385 | 0.00057627546 | 0.00109790839 |
| ISU_ILCC | source_validation | G1 | Ridge_RAW_A | 不可估 | near | 4/4 | 14 | 984 | 0.000780648059 | 0.000489626183 | 0.000291021876 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | far1000 | 2/4 | 7 | 2601 | 0.00453724722 | 0.00433924381 | 0.000198003409 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | far800 | 2/4 | 7 | 1535 | 0.00501441699 | 0.00486237818 | 0.000152038814 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | full | 4/4 | 14 | 9638 | 0.00248364497 | 0.00174866282 | 0.000734982145 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | mid | 4/4 | 14 | 2447 | 0.00382695425 | 0.00289957115 | 0.000927383101 |
| ISU_ILCC | source_validation | G1 | Ridge_S_A | 不可估 | near | 4/4 | 14 | 984 | 0.00131237223 | 0.00108682485 | 0.000225547378 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | far1000 | 3/4 | 8 | 446 | 0.000717133704 | 0.000210759997 | 0.000506373706 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | far800 | 3/4 | 8 | 446 | 0.000717133704 | 0.000210759997 | 0.000506373706 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | full | 4/4 | 12 | 3957 | 0.00035392397 | 0.000212587582 | 0.000141336388 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | mid | 4/4 | 12 | 2681 | 0.000393921097 | 0.000255111373 | 0.000138809723 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 3407 | near | 4/4 | 12 | 830 | 4.46498707e-05 | 3.32490957e-05 | 1.1400775e-05 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | far1000 | 3/4 | 8 | 446 | 0.00186316677 | 0.0013192561 | 0.000543910677 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | far800 | 3/4 | 8 | 446 | 0.00186316677 | 0.0013192561 | 0.000543910677 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | full | 4/4 | 12 | 3957 | 0.00130538629 | 0.00116052554 | 0.000144860752 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | mid | 4/4 | 12 | 2681 | 0.00150895402 | 0.00136309712 | 0.000145856902 |
| ISU_ILCC | source_validation | G2 | HierMamba_Direct_A | 42 | near | 4/4 | 12 | 830 | 8.81598237e-05 | 7.69244714e-05 | 1.12353523e-05 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | far1000 | 3/4 | 8 | 446 | 0.000608936428 | 6.00983353e-05 | 0.000548838092 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | far800 | 3/4 | 8 | 446 | 0.000608936428 | 6.00983353e-05 | 0.000548838092 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | full | 4/4 | 12 | 3957 | 0.000272180431 | 0.000129366981 | 0.00014281345 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | mid | 4/4 | 12 | 2681 | 0.000296814276 | 0.000156110043 | 0.000140704232 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 3407 | near | 4/4 | 12 | 830 | 4.47061588e-05 | 3.33034332e-05 | 1.14027256e-05 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | far1000 | 3/4 | 8 | 446 | 0.000584697543 | 3.46891038e-05 | 0.000550008439 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | far800 | 3/4 | 8 | 446 | 0.000584697543 | 3.46891038e-05 | 0.000550008439 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | full | 4/4 | 12 | 3957 | 0.000266430088 | 0.00012395167 | 0.000142478418 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | mid | 4/4 | 12 | 2681 | 0.000293485222 | 0.000152479549 | 0.000141005672 |
| ISU_ILCC | source_validation | G2 | HierMamba_Flow_A | 42 | near | 4/4 | 12 | 830 | 4.35848022e-05 | 3.22368758e-05 | 1.13479264e-05 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | far1000 | 3/4 | 8 | 446 | 0.000923439863 | 0.000467269429 | 0.000456170434 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | far800 | 3/4 | 8 | 446 | 0.000923439863 | 0.000467269429 | 0.000456170434 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | full | 4/4 | 12 | 3957 | 0.000361104088 | 0.000234568574 | 0.000126535514 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | mid | 4/4 | 12 | 2681 | 0.000378124938 | 0.000258042824 | 0.000120082114 |
| ISU_ILCC | source_validation | G2 | Ridge_RAW_A | 不可估 | near | 4/4 | 12 | 830 | 7.43790088e-05 | 6.16681952e-05 | 1.27108136e-05 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | far1000 | 3/4 | 8 | 446 | 0.00263238749 | 0.00192681635 | 0.000705571138 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | far800 | 3/4 | 8 | 446 | 0.00263238749 | 0.00192681635 | 0.000705571138 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | full | 4/4 | 12 | 3957 | 0.00090195115 | 0.000695876104 | 0.000206075046 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | mid | 4/4 | 12 | 2681 | 0.000875521081 | 0.000677396436 | 0.000198124645 |
| ISU_ILCC | source_validation | G2 | Ridge_S_A | 不可估 | near | 4/4 | 12 | 830 | 0.000104047076 | 8.72930296e-05 | 1.67540461e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | far1000 | 1/8 | 3 | 636 | 0.00243101028 | 0.00240228753 | 2.87227511e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | far800 | 1/8 | 3 | 636 | 0.00243101028 | 0.00240228753 | 2.87227511e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | full | 1/8 | 3 | 1836 | 0.000865030852 | 0.000841666669 | 2.33641834e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | mid | 1/8 | 3 | 900 | 4.46631856e-05 | 1.7731011e-05 | 2.69321745e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 3407 | near | 1/8 | 3 | 300 | 6.25746698e-06 | 4.95742042e-06 | 1.30004655e-06 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | far1000 | 1/8 | 3 | 636 | 0.00260873267 | 0.0025800007 | 2.87319664e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | far800 | 1/8 | 3 | 636 | 0.00260873267 | 0.0025800007 | 2.87319664e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | full | 1/8 | 3 | 1836 | 0.00092339512 | 0.00090002998 | 2.33651405e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | mid | 1/8 | 3 | 900 | 3.85028903e-05 | 1.15751786e-05 | 2.69277116e-05 |
| MATR | historical_test | MG1 | HierMamba_Direct_A | 42 | near | 1/8 | 3 | 300 | 5.15621063e-06 | 3.85645411e-06 | 1.29975653e-06 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | far1000 | 1/8 | 3 | 636 | 0.00251090079 | 0.00248164796 | 2.92528365e-05 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | far800 | 1/8 | 3 | 636 | 0.00251090079 | 0.00248164796 | 2.92528365e-05 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | full | 1/8 | 3 | 1836 | 0.000891509254 | 0.000867517409 | 2.39918451e-05 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | mid | 1/8 | 3 | 900 | 4.24344946e-05 | 1.46106379e-05 | 2.78238567e-05 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 3407 | near | 1/8 | 3 | 300 | 5.6234692e-06 | 4.28096056e-06 | 1.34250864e-06 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | far1000 | 1/8 | 3 | 636 | 0.00338019095 | 0.00335065707 | 2.95338804e-05 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | far800 | 1/8 | 3 | 636 | 0.00338019095 | 0.00335065707 | 2.95338804e-05 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | full | 1/8 | 3 | 1836 | 0.00119133702 | 0.00116690847 | 2.4428554e-05 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | mid | 1/8 | 3 | 900 | 4.09653115e-05 | 1.24606984e-05 | 2.85046132e-05 |
| MATR | historical_test | MG1 | HierMamba_Flow_A | 42 | near | 1/8 | 3 | 300 | 2.08183652e-06 | 7.047523e-07 | 1.37708422e-06 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | far1000 | 1/8 | 3 | 636 | 0.00151416002 | 0.00127403019 | 0.00024012983 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | far800 | 1/8 | 3 | 636 | 0.00151416002 | 0.00127403019 | 0.00024012983 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | full | 1/8 | 3 | 1836 | 0.00169168662 | 0.000926712865 | 0.000764973751 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | mid | 1/8 | 3 | 900 | 0.00236857013 | 0.000987327296 | 0.00138124283 |
| MATR | historical_test | MG1 | Ridge_RAW_A | 不可估 | near | 1/8 | 3 | 300 | 3.73924677e-05 | 8.55684518e-06 | 2.88356226e-05 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | far1000 | 1/8 | 3 | 636 | 0.00403956343 | 0.00253997157 | 0.00149959186 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | far800 | 1/8 | 3 | 636 | 0.00403956343 | 0.00253997157 | 0.00149959186 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | full | 1/8 | 3 | 1836 | 0.0021707598 | 0.00117876555 | 0.000991994241 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | mid | 1/8 | 3 | 900 | 0.00157210162 | 0.000608954874 | 0.000963146744 |
| MATR | historical_test | MG1 | Ridge_S_A | 不可估 | near | 1/8 | 3 | 300 | 4.87062359e-06 | 2.44083528e-06 | 2.42978831e-06 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | far1000 | 3/7 | 6 | 1226 | 0.00344374502 | 0.00314473308 | 0.000299011938 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | far800 | 3/7 | 6 | 1122 | 0.00325612197 | 0.00303387418 | 0.000222247784 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | full | 3/7 | 6 | 3626 | 0.000957994161 | 0.000837190907 | 0.000120803254 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | mid | 3/7 | 6 | 1800 | 9.84611963e-05 | 9.55834673e-05 | 2.877729e-06 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 3407 | near | 3/7 | 6 | 600 | 1.22969222e-05 | 1.22487285e-05 | 4.81937499e-08 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | far1000 | 3/7 | 6 | 1226 | 0.00340835594 | 0.00310962422 | 0.000298731723 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | far800 | 3/7 | 6 | 1122 | 0.00321580871 | 0.00299387673 | 0.000221931975 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | full | 3/7 | 6 | 3626 | 0.000951075658 | 0.000830336762 | 0.000120738897 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | mid | 3/7 | 6 | 1800 | 9.69286702e-05 | 9.40802006e-05 | 2.84846953e-06 |
| MATR | historical_test | MG2 | HierMamba_Direct_A | 42 | near | 3/7 | 6 | 600 | 1.25120012e-05 | 1.24641733e-05 | 4.78279225e-08 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | far1000 | 3/7 | 6 | 1226 | 0.00366622528 | 0.00336744356 | 0.000298781714 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | far800 | 3/7 | 6 | 1122 | 0.00345999305 | 0.00323790667 | 0.000222086382 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | full | 3/7 | 6 | 3626 | 0.00100853979 | 0.00088785201 | 0.000120687781 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | mid | 3/7 | 6 | 1800 | 8.03614159e-05 | 7.74878497e-05 | 2.87356611e-06 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 3407 | near | 3/7 | 6 | 600 | 9.80558268e-06 | 9.75761113e-06 | 4.79715495e-08 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | far1000 | 3/7 | 6 | 1226 | 0.00302130114 | 0.00272264074 | 0.000298660398 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | far800 | 3/7 | 6 | 1122 | 0.00286461053 | 0.00264267473 | 0.000221935797 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | full | 3/7 | 6 | 3626 | 0.000880631703 | 0.000759961678 | 0.000120670025 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | mid | 3/7 | 6 | 1800 | 0.000157625974 | 0.000154765552 | 2.86042196e-06 |
| MATR | historical_test | MG2 | HierMamba_Flow_A | 42 | near | 3/7 | 6 | 600 | 1.84805414e-05 | 1.84321372e-05 | 4.84042037e-08 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | far1000 | 3/7 | 6 | 1226 | 0.00162656053 | 0.00136348499 | 0.00026307554 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | far800 | 3/7 | 6 | 1122 | 0.0015760587 | 0.00136794066 | 0.000208118039 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | full | 3/7 | 6 | 3626 | 0.000491350658 | 0.00038374172 | 0.000107608938 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | mid | 3/7 | 6 | 1800 | 7.83550565e-05 | 5.95094871e-05 | 1.88455694e-05 |
| MATR | historical_test | MG2 | Ridge_RAW_A | 不可估 | near | 3/7 | 6 | 600 | 4.55586689e-06 | 3.84527132e-06 | 7.10595573e-07 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | far1000 | 3/7 | 6 | 1226 | 0.00203694221 | 0.00172412184 | 0.000312820373 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | far800 | 3/7 | 6 | 1122 | 0.00197280763 | 0.00173719231 | 0.000235615321 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | full | 3/7 | 6 | 3626 | 0.000565051859 | 0.000440935056 | 0.000124116803 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | mid | 3/7 | 6 | 1800 | 1.93348249e-05 | 1.54326217e-05 | 3.90220319e-06 |
| MATR | historical_test | MG2 | Ridge_S_A | 不可估 | near | 3/7 | 6 | 600 | 1.18289745e-07 | 4.01740369e-08 | 7.81157083e-08 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | far1000 | 3/3 | 6 | 1420 | 0.00223499144 | 0.00179343089 | 0.000441560551 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | far800 | 3/3 | 6 | 1304 | 0.00191002081 | 0.00148348027 | 0.000426540542 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | full | 3/3 | 6 | 3820 | 0.000790944711 | 0.000640798034 | 0.000150146677 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | mid | 3/3 | 6 | 1800 | 8.79526612e-05 | 8.46189657e-05 | 3.33369546e-06 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 3407 | near | 3/3 | 6 | 600 | 9.34076047e-06 | 9.28531879e-06 | 5.54416759e-08 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | far1000 | 3/3 | 6 | 1420 | 0.00236832641 | 0.00192671478 | 0.000441611633 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | far800 | 3/3 | 6 | 1304 | 0.00202156704 | 0.00159497783 | 0.000426589215 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | full | 3/3 | 6 | 3820 | 0.000828522591 | 0.000678357476 | 0.000150165114 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | mid | 3/3 | 6 | 1800 | 7.05008436e-05 | 6.71649207e-05 | 3.33592286e-06 |
| MATR | source_validation | MG1 | HierMamba_Direct_A | 42 | near | 3/3 | 6 | 600 | 7.82115474e-06 | 7.76569705e-06 | 5.54576844e-08 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | far1000 | 3/3 | 6 | 1420 | 0.00229466804 | 0.00185291653 | 0.000441751511 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | far800 | 3/3 | 6 | 1304 | 0.00195738263 | 0.00153065168 | 0.000426730945 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | full | 3/3 | 6 | 3820 | 0.000808549332 | 0.000658333928 | 0.000150215404 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | mid | 3/3 | 6 | 1800 | 8.05477975e-05 | 7.72094052e-05 | 3.33839234e-06 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 3407 | near | 3/3 | 6 | 600 | 8.45096851e-06 | 8.39551667e-06 | 5.54518408e-08 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | far1000 | 3/3 | 6 | 1420 | 0.00295597838 | 0.00251507061 | 0.000440907768 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | far800 | 3/3 | 6 | 1304 | 0.00252396736 | 0.00209808398 | 0.000425883372 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | full | 3/3 | 6 | 3820 | 0.00101203468 | 0.000862119285 | 0.000149915392 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | mid | 3/3 | 6 | 1800 | 2.60670284e-05 | 2.27536088e-05 | 3.31341967e-06 |
| MATR | source_validation | MG1 | HierMamba_Flow_A | 42 | near | 3/3 | 6 | 600 | 2.91580375e-06 | 2.86049502e-06 | 5.53087216e-08 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | far1000 | 3/3 | 6 | 1420 | 0.00139438775 | 0.000939318915 | 0.000455068834 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | far800 | 3/3 | 6 | 1304 | 0.0013228165 | 0.00088440307 | 0.000438413425 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | full | 3/3 | 6 | 3820 | 0.000496642524 | 0.000338858791 | 0.000157783732 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | mid | 3/3 | 6 | 1800 | 7.77583752e-05 | 6.91863162e-05 | 8.57205898e-06 |
| MATR | source_validation | MG1 | Ridge_RAW_A | 不可估 | near | 3/3 | 6 | 600 | 3.03833563e-06 | 2.22202231e-06 | 8.16313319e-07 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | far1000 | 3/3 | 6 | 1420 | 0.00128832901 | 0.000821936402 | 0.000466392607 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | far800 | 3/3 | 6 | 1304 | 0.00122067953 | 0.000771528313 | 0.000449151221 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | full | 3/3 | 6 | 3820 | 0.00045225252 | 0.000292009369 | 0.000160243151 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | mid | 3/3 | 6 | 1800 | 2.23842353e-05 | 2.04653899e-05 | 1.91884537e-06 |
| MATR | source_validation | MG1 | Ridge_S_A | 不可估 | near | 3/3 | 6 | 600 | 2.25482242e-07 | 1.62791143e-07 | 6.26910989e-08 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | far1000 | 2/4 | 4 | 978 | 0.00247556561 | 0.00242312351 | 5.24421076e-05 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | far800 | 2/4 | 4 | 898 | 0.00204458115 | 0.00199510503 | 4.94761193e-05 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | full | 2/4 | 4 | 2578 | 0.000873198752 | 0.000857534515 | 1.56642369e-05 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | mid | 2/4 | 4 | 1200 | 0.000112505838 | 0.000112050496 | 4.5534227e-07 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 3407 | near | 2/4 | 4 | 400 | 1.19387677e-05 | 1.18687042e-05 | 7.00635862e-08 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | far1000 | 2/4 | 4 | 978 | 0.00243713206 | 0.00238552285 | 5.16092073e-05 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | far800 | 2/4 | 4 | 898 | 0.00201381068 | 0.00196512791 | 4.86827687e-05 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | full | 2/4 | 4 | 2578 | 0.000863042049 | 0.000847648961 | 1.53930881e-05 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | mid | 2/4 | 4 | 1200 | 0.000119511164 | 0.000119093506 | 4.17657895e-07 |
| MATR | source_validation | MG2 | HierMamba_Direct_A | 42 | near | 2/4 | 4 | 400 | 1.25621339e-05 | 1.24945956e-05 | 6.7538344e-08 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | far1000 | 2/4 | 4 | 978 | 0.00268873081 | 0.00263605187 | 5.26789403e-05 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | far800 | 2/4 | 4 | 898 | 0.00221915362 | 0.00216945971 | 4.96939128e-05 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | full | 2/4 | 4 | 2578 | 0.000934754704 | 0.000919009234 | 1.57454706e-05 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | mid | 2/4 | 4 | 1200 | 8.69159703e-05 | 8.6451323e-05 | 4.64647344e-07 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 3407 | near | 2/4 | 4 | 400 | 9.45135778e-06 | 9.38074241e-06 | 7.0615378e-08 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | far1000 | 2/4 | 4 | 978 | 0.00211255523 | 0.00206084109 | 5.17141445e-05 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | far800 | 2/4 | 4 | 898 | 0.00174013502 | 0.00169134947 | 4.87855581e-05 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | full | 2/4 | 4 | 2578 | 0.000789989958 | 0.000774564805 | 1.54251529e-05 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | mid | 2/4 | 4 | 1200 | 0.000187287021 | 0.000186864622 | 4.22398761e-07 |
| MATR | source_validation | MG2 | HierMamba_Flow_A | 42 | near | 2/4 | 4 | 400 | 1.8003146e-05 | 1.79352833e-05 | 6.78626605e-08 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | far1000 | 2/4 | 4 | 978 | 0.00120190749 | 0.00115879087 | 4.31166273e-05 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | far800 | 2/4 | 4 | 898 | 0.00114724492 | 0.00111353421 | 3.37107133e-05 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | full | 2/4 | 4 | 2578 | 0.000440885713 | 0.000415245355 | 2.56403579e-05 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | mid | 2/4 | 4 | 1200 | 0.000130667782 | 0.000111252446 | 1.94153359e-05 |
| MATR | source_validation | MG2 | Ridge_RAW_A | 不可估 | near | 2/4 | 4 | 400 | 4.17724319e-06 | 3.41091898e-06 | 7.66324204e-07 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | far1000 | 2/4 | 4 | 978 | 0.00109743975 | 0.00096847999 | 0.000128959758 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | far800 | 2/4 | 4 | 898 | 0.00106034201 | 0.000937273375 | 0.000123068633 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | full | 2/4 | 4 | 2578 | 0.000330506901 | 0.000286221565 | 4.42853358e-05 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | mid | 2/4 | 4 | 1200 | 1.6454415e-05 | 5.4182923e-06 | 1.10361227e-05 |
| MATR | source_validation | MG2 | Ridge_S_A | 不可估 | near | 2/4 | 4 | 400 | 4.49158797e-07 | 8.70555842e-08 | 3.62103213e-07 |

不能把ISU的共同项改善外推成“RAW仅编码协议”；MATR若共同项恶化但中心化项改善，正是该简单叙事的反例。应逐G/窗口核对方向和可估覆盖，不用不同支持组的平均比率代替归因。

## P1：所有~39块完整组子训练集

subset只由原train身份/协议组和固定seed19/41/73/103产生，最多2048候选；优先37–41块、离39最近、最早候选。每context重拟合prefix与feature scaler和train-zero guard，S/RAW共享，原完整source-validation只选择九alpha。协议组合、标准化几何与每query支持也随子集改变，因此不是纯样本量因果实验。

**子集方向汇总：**{"architecture_authorized": false, "causal_sample_size_proof": false, "eligible_contexts": 8, "expected_contexts": 8, "negative_contexts": 1, "positive_contexts": 7, "sign_rule_is_descriptive_not_model_selection": true, "status": "SUBSET_COMPOSITION_SENSITIVE", "zero_contexts": 0}

| 来源 | context | G | subset seed | 训练电池 | 训练组 | 模型 | 窗口 | 人口 | 状态 | alpha | 评分电池 | 组 | 点 | MAE | RMSE | bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | RAW | full | all | COMPLETE | 100 | 14 | 4 | 17261 | 0.0311659386 | 0.0363919493 | 0.00202490805 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | RAW | 101_200 | all | COMPLETE | 100 | 14 | 4 | 1268 | 0.0251275356 | 0.0285736406 | -0.00624750454 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | RAW | 201_500 | all | COMPLETE | 100 | 14 | 4 | 3600 | 0.0383613312 | 0.0406496962 | -0.00526202489 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | RAW | 501_800 | all | COMPLETE | 100 | 12 | 4 | 2645 | 0.0344217321 | 0.0364230395 | -0.0159225425 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | RAW | 801_1000 | all | COMPLETE | 100 | 9 | 3 | 1687 | 0.0365518567 | 0.0401892358 | -0.0246638945 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | RAW | 1001_1500 | all | COMPLETE | 100 | 9 | 3 | 2594 | 0.0273567868 | 0.0303384016 | -0.0126264105 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | RAW | gt1500 | all | COMPLETE | 100 | 5 | 2 | 5467 | 0.0306553948 | 0.0383908842 | -0.0105476754 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | S | full | all | COMPLETE | 10 | 14 | 4 | 17261 | 0.038659682 | 0.0472664054 | -0.00224275116 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | S | 101_200 | all | COMPLETE | 10 | 14 | 4 | 1268 | 0.0243865728 | 0.0281521925 | -0.0177078295 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | S | 201_500 | all | COMPLETE | 10 | 14 | 4 | 3600 | 0.0515899576 | 0.0537613718 | -0.0273469763 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | S | 501_800 | all | COMPLETE | 10 | 12 | 4 | 2645 | 0.0732395153 | 0.0755284718 | -0.0352937295 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | S | 801_1000 | all | COMPLETE | 10 | 9 | 3 | 1687 | 0.0581456391 | 0.0613512763 | -0.027283314 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | S | 1001_1500 | all | COMPLETE | 10 | 9 | 3 | 2594 | 0.0520188424 | 0.0546899743 | -0.00295955135 |
| ISU_ILCC | subset | G1 | 19 | 39 | 11 | S | gt1500 | all | COMPLETE | 10 | 5 | 2 | 5467 | 0.0393216474 | 0.047684439 | 0.000178095937 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | RAW | full | all | COMPLETE | 1000 | 14 | 4 | 17261 | 0.0351166973 | 0.0424972303 | -0.00509882596 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | RAW | 101_200 | all | COMPLETE | 1000 | 14 | 4 | 1268 | 0.0209939586 | 0.0243868611 | -0.0133163654 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | RAW | 201_500 | all | COMPLETE | 1000 | 14 | 4 | 3600 | 0.0346178942 | 0.0375350527 | -0.0126834015 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | RAW | 501_800 | all | COMPLETE | 1000 | 12 | 4 | 2645 | 0.0485109529 | 0.0500023574 | -0.0129915191 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | RAW | 801_1000 | all | COMPLETE | 1000 | 9 | 3 | 1687 | 0.0520834199 | 0.0545617683 | -0.0281981481 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | RAW | 1001_1500 | all | COMPLETE | 1000 | 9 | 3 | 2594 | 0.0675474321 | 0.0686314336 | -0.0261138032 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | RAW | gt1500 | all | COMPLETE | 1000 | 5 | 2 | 5467 | 0.0405848963 | 0.0483212819 | -0.0152368122 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | S | full | all | COMPLETE | 10000 | 14 | 4 | 17261 | 0.0441851878 | 0.0530470717 | 0.00424160511 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | S | 101_200 | all | COMPLETE | 10000 | 14 | 4 | 1268 | 0.024242416 | 0.0281439402 | -0.0171603429 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | S | 201_500 | all | COMPLETE | 10000 | 14 | 4 | 3600 | 0.0512253356 | 0.0537932158 | -0.0169004205 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | S | 501_800 | all | COMPLETE | 10000 | 12 | 4 | 2645 | 0.0766652368 | 0.077929675 | -0.0121522252 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | S | 801_1000 | all | COMPLETE | 10000 | 9 | 3 | 1687 | 0.0684526815 | 0.0700906189 | -0.0277534939 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | S | 1001_1500 | all | COMPLETE | 10000 | 9 | 3 | 2594 | 0.0707899314 | 0.0718002715 | -0.0124328975 |
| ISU_ILCC | subset | G1 | 41 | 39 | 12 | S | gt1500 | all | COMPLETE | 10000 | 5 | 2 | 5467 | 0.0362093634 | 0.0445651436 | 0.00353629846 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | RAW | full | all | COMPLETE | 1000 | 14 | 4 | 17261 | 0.0395663368 | 0.0457269541 | -0.0168590028 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | RAW | 101_200 | all | COMPLETE | 1000 | 14 | 4 | 1268 | 0.0248326469 | 0.0287776722 | -0.017568039 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | RAW | 201_500 | all | COMPLETE | 1000 | 14 | 4 | 3600 | 0.0415647434 | 0.0436395849 | -0.0226401844 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | RAW | 501_800 | all | COMPLETE | 1000 | 12 | 4 | 2645 | 0.056911437 | 0.058312142 | -0.047449778 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | RAW | 801_1000 | all | COMPLETE | 1000 | 9 | 3 | 1687 | 0.0733442298 | 0.0748129462 | -0.0613048182 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | RAW | 1001_1500 | all | COMPLETE | 1000 | 9 | 3 | 2594 | 0.0794632577 | 0.0802354598 | -0.0574452698 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | RAW | gt1500 | all | COMPLETE | 1000 | 5 | 2 | 5467 | 0.0473406182 | 0.0596602182 | -0.0169862056 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | S | full | all | COMPLETE | 10000 | 14 | 4 | 17261 | 0.0444046887 | 0.0521382652 | -0.00936367833 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | S | 101_200 | all | COMPLETE | 10000 | 14 | 4 | 1268 | 0.0245206836 | 0.0284333252 | -0.0187506911 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | S | 201_500 | all | COMPLETE | 10000 | 14 | 4 | 3600 | 0.055923373 | 0.0584375265 | -0.0327594603 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | S | 501_800 | all | COMPLETE | 10000 | 12 | 4 | 2645 | 0.0795758256 | 0.0813918861 | -0.041401366 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | S | 801_1000 | all | COMPLETE | 10000 | 9 | 3 | 1687 | 0.0771152959 | 0.0784593249 | -0.054268968 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | S | 1001_1500 | all | COMPLETE | 10000 | 9 | 3 | 2594 | 0.0770215721 | 0.0778325591 | -0.0396924444 |
| ISU_ILCC | subset | G1 | 73 | 39 | 9 | S | gt1500 | all | COMPLETE | 10000 | 5 | 2 | 5467 | 0.0421620948 | 0.0521976882 | 0.00603084693 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | RAW | full | all | COMPLETE | 1000 | 14 | 4 | 17261 | 0.033115196 | 0.0390248881 | -0.00396223389 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | RAW | 101_200 | all | COMPLETE | 1000 | 14 | 4 | 1268 | 0.0243460907 | 0.0279883503 | -0.0185710732 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | RAW | 201_500 | all | COMPLETE | 1000 | 14 | 4 | 3600 | 0.0404548641 | 0.0427725733 | -0.026867011 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | RAW | 501_800 | all | COMPLETE | 1000 | 12 | 4 | 2645 | 0.0569886834 | 0.0587336691 | -0.0484960788 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | RAW | 801_1000 | all | COMPLETE | 1000 | 9 | 3 | 1687 | 0.045848159 | 0.0492181712 | -0.0237795029 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | RAW | 1001_1500 | all | COMPLETE | 1000 | 9 | 3 | 2594 | 0.0485517343 | 0.0504466358 | -0.00973085984 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | RAW | gt1500 | all | COMPLETE | 1000 | 5 | 2 | 5467 | 0.0451936923 | 0.0520055756 | 0.0332791609 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | S | full | all | COMPLETE | 10000 | 14 | 4 | 17261 | 0.0425019023 | 0.0517166128 | 0.00609187878 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | S | 101_200 | all | COMPLETE | 10000 | 14 | 4 | 1268 | 0.024695544 | 0.0286753867 | -0.0200815898 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | S | 201_500 | all | COMPLETE | 10000 | 14 | 4 | 3600 | 0.0540889329 | 0.056535154 | -0.0293878405 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | S | 501_800 | all | COMPLETE | 10000 | 12 | 4 | 2645 | 0.0767414795 | 0.0788162317 | -0.0299651138 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | S | 801_1000 | all | COMPLETE | 10000 | 9 | 3 | 1687 | 0.0683714105 | 0.069790799 | -0.0281741117 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | S | 1001_1500 | all | COMPLETE | 10000 | 9 | 3 | 2594 | 0.059834581 | 0.0619835835 | 0.000998066714 |
| ISU_ILCC | subset | G1 | 103 | 39 | 9 | S | gt1500 | all | COMPLETE | 10000 | 5 | 2 | 5467 | 0.0497946085 | 0.0579924561 | 0.0437221148 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | RAW | full | all | COMPLETE | 10000 | 12 | 4 | 6505 | 0.0310118817 | 0.0397598786 | 0.0304418858 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | RAW | 101_200 | all | COMPLETE | 10000 | 12 | 4 | 1071 | 0.0105209897 | 0.0118809267 | 0.00987080287 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | RAW | 201_500 | all | COMPLETE | 10000 | 12 | 4 | 3284 | 0.0263824319 | 0.031223022 | 0.0256550008 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | RAW | 501_800 | all | COMPLETE | 10000 | 10 | 4 | 1446 | 0.0643215776 | 0.0656994744 | 0.0642880839 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | RAW | 801_1000 | all | COMPLETE | 10000 | 3 | 2 | 440 | 0.0649171578 | 0.0657710556 | 0.0649171578 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | RAW | 1001_1500 | all | COMPLETE | 10000 | 2 | 1 | 264 | 0.0995242671 | 0.101011384 | 0.0995242671 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | RAW | gt1500 | all | NOT_ESTIMABLE | 10000 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | S | full | all | COMPLETE | 10 | 12 | 4 | 6505 | 0.0220650308 | 0.0295673433 | 0.0183519927 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | S | 101_200 | all | COMPLETE | 10 | 12 | 4 | 1071 | 0.00673347099 | 0.00780665328 | 0.0046334062 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | S | 201_500 | all | COMPLETE | 10 | 12 | 4 | 3284 | 0.0170228159 | 0.0209410037 | 0.011483529 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | S | 501_800 | all | COMPLETE | 10 | 10 | 4 | 1446 | 0.0429668812 | 0.045936073 | 0.0401988413 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | S | 801_1000 | all | COMPLETE | 10 | 3 | 2 | 440 | 0.0551089062 | 0.0560223826 | 0.0551022727 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | S | 1001_1500 | all | COMPLETE | 10 | 2 | 1 | 264 | 0.101325033 | 0.103314523 | 0.101325033 |
| ISU_ILCC | subset | G2 | 19 | 39 | 7 | S | gt1500 | all | NOT_ESTIMABLE | 10 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | RAW | full | all | COMPLETE | 1000 | 12 | 4 | 6505 | 0.0153354916 | 0.0201330281 | 0.00764233424 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | RAW | 101_200 | all | COMPLETE | 1000 | 12 | 4 | 1071 | 0.00535016272 | 0.00639302279 | 0.00187488543 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | RAW | 201_500 | all | COMPLETE | 1000 | 12 | 4 | 3284 | 0.0136898612 | 0.0163640532 | 0.0059541038 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | RAW | 501_800 | all | COMPLETE | 1000 | 10 | 4 | 1446 | 0.0316311489 | 0.0328629001 | 0.0240315032 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | RAW | 801_1000 | all | COMPLETE | 1000 | 3 | 2 | 440 | 0.0230672228 | 0.0254933454 | 0.0188217837 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | RAW | 1001_1500 | all | COMPLETE | 1000 | 2 | 1 | 264 | 0.0695819531 | 0.0723385333 | 0.0695819531 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | RAW | gt1500 | all | NOT_ESTIMABLE | 1000 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | S | full | all | COMPLETE | 100 | 12 | 4 | 6505 | 0.0309962086 | 0.0385695143 | 0.027167368 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | S | 101_200 | all | COMPLETE | 100 | 12 | 4 | 1071 | 0.00919056777 | 0.0107768775 | 0.00657214693 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | S | 201_500 | all | COMPLETE | 100 | 12 | 4 | 3284 | 0.0267953704 | 0.0301517205 | 0.0221106317 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | S | 501_800 | all | COMPLETE | 100 | 10 | 4 | 1446 | 0.0564544989 | 0.0578795492 | 0.0543053409 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | S | 801_1000 | all | COMPLETE | 100 | 3 | 2 | 440 | 0.0662694893 | 0.0673248493 | 0.0662694893 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | S | 1001_1500 | all | COMPLETE | 100 | 2 | 1 | 264 | 0.0823632366 | 0.0840012179 | 0.0823632366 |
| ISU_ILCC | subset | G2 | 41 | 39 | 14 | S | gt1500 | all | NOT_ESTIMABLE | 100 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | RAW | full | all | COMPLETE | 100 | 12 | 4 | 6505 | 0.0172770239 | 0.0214427751 | 0.00670904562 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | RAW | 101_200 | all | COMPLETE | 100 | 12 | 4 | 1071 | 0.00706124931 | 0.00824855397 | -0.00171801327 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | RAW | 201_500 | all | COMPLETE | 100 | 12 | 4 | 3284 | 0.0163572192 | 0.0191165705 | 0.00519749773 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | RAW | 501_800 | all | COMPLETE | 100 | 10 | 4 | 1446 | 0.032162664 | 0.033654928 | 0.0264357535 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | RAW | 801_1000 | all | COMPLETE | 100 | 3 | 2 | 440 | 0.0230067583 | 0.0254592 | 0.0116730754 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | RAW | 1001_1500 | all | COMPLETE | 100 | 2 | 1 | 264 | 0.061166075 | 0.0621154641 | 0.061166075 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | RAW | gt1500 | all | NOT_ESTIMABLE | 100 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | S | full | all | COMPLETE | 10 | 12 | 4 | 6505 | 0.02903158 | 0.0343544104 | 0.02151944 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | S | 101_200 | all | COMPLETE | 10 | 12 | 4 | 1071 | 0.00914025581 | 0.0110926402 | 0.00723800881 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | S | 201_500 | all | COMPLETE | 10 | 12 | 4 | 3284 | 0.0281489448 | 0.0309113132 | 0.020664231 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | S | 501_800 | all | COMPLETE | 10 | 10 | 4 | 1446 | 0.0495890742 | 0.0509383123 | 0.0406383465 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | S | 801_1000 | all | COMPLETE | 10 | 3 | 2 | 440 | 0.0415066155 | 0.0438493941 | 0.0323503565 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | S | 1001_1500 | all | COMPLETE | 10 | 2 | 1 | 264 | 0.0454250346 | 0.0470618056 | 0.0454250346 |
| ISU_ILCC | subset | G2 | 73 | 39 | 10 | S | gt1500 | all | NOT_ESTIMABLE | 10 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | RAW | full | all | COMPLETE | 100 | 12 | 4 | 6505 | 0.027547136 | 0.0315671085 | 0.0207538605 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | RAW | 101_200 | all | COMPLETE | 100 | 12 | 4 | 1071 | 0.0128622468 | 0.0145238296 | 0.00915837866 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | RAW | 201_500 | all | COMPLETE | 100 | 12 | 4 | 3284 | 0.0280169481 | 0.0306972923 | 0.0200967133 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | RAW | 501_800 | all | COMPLETE | 100 | 10 | 4 | 1446 | 0.045605219 | 0.0467782372 | 0.0444518184 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | RAW | 801_1000 | all | COMPLETE | 100 | 3 | 2 | 440 | 0.0341775698 | 0.0358564219 | 0.0275392326 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | RAW | 1001_1500 | all | COMPLETE | 100 | 2 | 1 | 264 | 0.0803299382 | 0.0811146385 | 0.0803299382 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | RAW | gt1500 | all | NOT_ESTIMABLE | 100 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | S | full | all | COMPLETE | 10 | 12 | 4 | 6505 | 0.0385023279 | 0.0457378359 | 0.0330340681 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | S | 101_200 | all | COMPLETE | 10 | 12 | 4 | 1071 | 0.0126727981 | 0.0148651151 | 0.0114204478 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | S | 201_500 | all | COMPLETE | 10 | 12 | 4 | 3284 | 0.0342780615 | 0.0374789128 | 0.0265993579 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | S | 501_800 | all | COMPLETE | 10 | 10 | 4 | 1446 | 0.0610910232 | 0.0631929334 | 0.0593353583 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | S | 801_1000 | all | COMPLETE | 10 | 3 | 2 | 440 | 0.072323457 | 0.0737375501 | 0.072323457 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | S | 1001_1500 | all | COMPLETE | 10 | 2 | 1 | 264 | 0.102216933 | 0.103004112 | 0.102216933 |
| ISU_ILCC | subset | G2 | 103 | 39 | 11 | S | gt1500 | all | NOT_ESTIMABLE | 10 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | S | full | all | COMPLETE | 10000 | 14 | 4 | 17261 | 0.0433660104 | 0.0521302127 | 0.00781572617 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | S | 101_200 | all | COMPLETE | 10000 | 14 | 4 | 1268 | 0.0245824105 | 0.0285339177 | -0.0157480887 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | S | 201_500 | all | COMPLETE | 10000 | 14 | 4 | 3600 | 0.0533775751 | 0.055601478 | -0.0221941023 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | S | 501_800 | all | COMPLETE | 10000 | 12 | 4 | 2645 | 0.0766663934 | 0.0783570101 | -0.0228613097 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | S | 801_1000 | all | COMPLETE | 10000 | 9 | 3 | 1687 | 0.0695694633 | 0.070930334 | -0.0300441079 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | S | 1001_1500 | all | COMPLETE | 10000 | 9 | 3 | 2594 | 0.0603688685 | 0.0621935002 | -0.00527160933 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | S | gt1500 | all | COMPLETE | 10000 | 5 | 2 | 5467 | 0.0429778903 | 0.0518011378 | 0.0327564653 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | RAW | full | all | COMPLETE | 100 | 14 | 4 | 17261 | 0.0267123291 | 0.0313253586 | -0.00306072486 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | RAW | 101_200 | all | COMPLETE | 100 | 14 | 4 | 1268 | 0.0203423451 | 0.02435659 | -0.0073888345 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | RAW | 201_500 | all | COMPLETE | 100 | 14 | 4 | 3600 | 0.0310091066 | 0.033486145 | -0.00614293215 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | RAW | 501_800 | all | COMPLETE | 100 | 12 | 4 | 2645 | 0.0285960087 | 0.0310282777 | -0.0185303759 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | RAW | 801_1000 | all | COMPLETE | 100 | 9 | 3 | 1687 | 0.0280323724 | 0.0313175938 | -0.022660959 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | RAW | 1001_1500 | all | COMPLETE | 100 | 9 | 3 | 2594 | 0.0279485619 | 0.0311612903 | -0.0243082929 |
| ISU_ILCC | full_train | G1 | 不可估 | 99 | 30 | RAW | gt1500 | all | COMPLETE | 100 | 5 | 2 | 5467 | 0.0353925781 | 0.0418177726 | -0.00952708855 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | S | full | all | COMPLETE | 10 | 12 | 4 | 6505 | 0.0279926356 | 0.034767205 | 0.0241968207 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | S | 101_200 | all | COMPLETE | 10 | 12 | 4 | 1071 | 0.00792517535 | 0.00923404163 | 0.00649083373 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | S | 201_500 | all | COMPLETE | 10 | 12 | 4 | 3284 | 0.0254185235 | 0.0286715399 | 0.0205235812 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | S | 501_800 | all | COMPLETE | 10 | 10 | 4 | 1446 | 0.0506559646 | 0.051792625 | 0.047130587 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | S | 801_1000 | all | COMPLETE | 10 | 3 | 2 | 440 | 0.0506015065 | 0.0518722148 | 0.0489430921 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | S | 1001_1500 | all | COMPLETE | 10 | 2 | 1 | 264 | 0.0821182377 | 0.0846894063 | 0.0821182377 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | S | gt1500 | all | NOT_ESTIMABLE | 10 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | RAW | full | all | COMPLETE | 100 | 12 | 4 | 6505 | 0.0159099178 | 0.0200725338 | 0.00735982023 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | RAW | 101_200 | all | COMPLETE | 100 | 12 | 4 | 1071 | 0.00691940674 | 0.0079619408 | 0.00319195511 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | RAW | 201_500 | all | COMPLETE | 100 | 12 | 4 | 3284 | 0.0150693152 | 0.0180367732 | 0.00742050851 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | RAW | 501_800 | all | COMPLETE | 100 | 10 | 4 | 1446 | 0.0344091662 | 0.0355790501 | 0.0276429823 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | RAW | 801_1000 | all | COMPLETE | 100 | 3 | 2 | 440 | 0.0304141163 | 0.0318297838 | -0.00636080752 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | RAW | 1001_1500 | all | COMPLETE | 100 | 2 | 1 | 264 | 0.0338243566 | 0.0349776096 | 0.029654424 |
| ISU_ILCC | full_train | G2 | 不可估 | 102 | 30 | RAW | gt1500 | all | NOT_ESTIMABLE | 100 | 0 | 0 | 0 | 不可估 | 不可估 | 不可估 |

同验证组配对：SUBSET_RAW_VS_S正收益表示RAW较S更低误差；SUBSET_*_VS_FULL_*正收益表示子集模型较原full-train模型更低。所有子集都列出，不挑最好subset。确定性完整模型会被多个子集重复配对，不因此成为独立重复。

| G | subset seed | 比较 | 窗口 | 状态 | 候选MAE | 对照MAE | 收益 | 改善组/组 | 电池 | 点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | 19 | SUBSET_RAW_VS_S | 1001_1500 | ESTIMABLE | 0.0273567868 | 0.0520188424 | 0.0246620557 | 3/3 | 9 | 2594 |
| G1 | 19 | SUBSET_RAW_VS_S | 101_200 | ESTIMABLE | 0.0251275356 | 0.0243865728 | -0.000740962802 | 2/4 | 14 | 1268 |
| G1 | 19 | SUBSET_RAW_VS_S | 201_500 | ESTIMABLE | 0.0383613312 | 0.0515899576 | 0.0132286265 | 2/4 | 14 | 3600 |
| G1 | 19 | SUBSET_RAW_VS_S | 501_800 | ESTIMABLE | 0.0344217321 | 0.0732395153 | 0.0388177832 | 4/4 | 12 | 2645 |
| G1 | 19 | SUBSET_RAW_VS_S | 801_1000 | ESTIMABLE | 0.0365518567 | 0.0581456391 | 0.0215937824 | 3/3 | 9 | 1687 |
| G1 | 19 | SUBSET_RAW_VS_S | full | ESTIMABLE | 0.0311659386 | 0.038659682 | 0.00749374333 | 3/4 | 14 | 17261 |
| G1 | 19 | SUBSET_RAW_VS_S | gt1500 | ESTIMABLE | 0.0306553948 | 0.0393216474 | 0.00866625266 | 2/2 | 5 | 5467 |
| G1 | 19 | SUBSET_RAW_VS_FULL_RAW | 1001_1500 | ESTIMABLE | 0.0273567868 | 0.0279485619 | 0.000591775151 | 1/3 | 9 | 2594 |
| G1 | 19 | SUBSET_RAW_VS_FULL_RAW | 101_200 | ESTIMABLE | 0.0251275356 | 0.0203423451 | -0.00478519047 | 1/4 | 14 | 1268 |
| G1 | 19 | SUBSET_RAW_VS_FULL_RAW | 201_500 | ESTIMABLE | 0.0383613312 | 0.0310091066 | -0.00735222459 | 2/4 | 14 | 3600 |
| G1 | 19 | SUBSET_RAW_VS_FULL_RAW | 501_800 | ESTIMABLE | 0.0344217321 | 0.0285960087 | -0.00582572339 | 0/4 | 12 | 2645 |
| G1 | 19 | SUBSET_RAW_VS_FULL_RAW | 801_1000 | ESTIMABLE | 0.0365518567 | 0.0280323724 | -0.00851948422 | 1/3 | 9 | 1687 |
| G1 | 19 | SUBSET_RAW_VS_FULL_RAW | full | ESTIMABLE | 0.0311659386 | 0.0267123291 | -0.00445360948 | 2/4 | 14 | 17261 |
| G1 | 19 | SUBSET_RAW_VS_FULL_RAW | gt1500 | ESTIMABLE | 0.0306553948 | 0.0353925781 | 0.00473718335 | 2/2 | 5 | 5467 |
| G1 | 19 | SUBSET_S_VS_FULL_S | 1001_1500 | ESTIMABLE | 0.0520188424 | 0.0603688685 | 0.0083500261 | 2/3 | 9 | 2594 |
| G1 | 19 | SUBSET_S_VS_FULL_S | 101_200 | ESTIMABLE | 0.0243865728 | 0.0245824105 | 0.000195837707 | 2/4 | 14 | 1268 |
| G1 | 19 | SUBSET_S_VS_FULL_S | 201_500 | ESTIMABLE | 0.0515899576 | 0.0533775751 | 0.00178761744 | 1/4 | 14 | 3600 |
| G1 | 19 | SUBSET_S_VS_FULL_S | 501_800 | ESTIMABLE | 0.0732395153 | 0.0766663934 | 0.00342687812 | 2/4 | 12 | 2645 |
| G1 | 19 | SUBSET_S_VS_FULL_S | 801_1000 | ESTIMABLE | 0.0581456391 | 0.0695694633 | 0.0114238242 | 2/3 | 9 | 1687 |
| G1 | 19 | SUBSET_S_VS_FULL_S | full | ESTIMABLE | 0.038659682 | 0.0433660104 | 0.0047063284 | 3/4 | 14 | 17261 |
| G1 | 19 | SUBSET_S_VS_FULL_S | gt1500 | ESTIMABLE | 0.0393216474 | 0.0429778903 | 0.00365624283 | 1/2 | 5 | 5467 |
| G1 | 41 | SUBSET_RAW_VS_S | 1001_1500 | ESTIMABLE | 0.0675474321 | 0.0707899314 | 0.00324249931 | 1/3 | 9 | 2594 |
| G1 | 41 | SUBSET_RAW_VS_S | 101_200 | ESTIMABLE | 0.0209939586 | 0.024242416 | 0.0032484574 | 3/4 | 14 | 1268 |
| G1 | 41 | SUBSET_RAW_VS_S | 201_500 | ESTIMABLE | 0.0346178942 | 0.0512253356 | 0.0166074414 | 4/4 | 14 | 3600 |
| G1 | 41 | SUBSET_RAW_VS_S | 501_800 | ESTIMABLE | 0.0485109529 | 0.0766652368 | 0.0281542839 | 4/4 | 12 | 2645 |
| G1 | 41 | SUBSET_RAW_VS_S | 801_1000 | ESTIMABLE | 0.0520834199 | 0.0684526815 | 0.0163692616 | 3/3 | 9 | 1687 |
| G1 | 41 | SUBSET_RAW_VS_S | full | ESTIMABLE | 0.0351166973 | 0.0441851878 | 0.00906849056 | 3/4 | 14 | 17261 |
| G1 | 41 | SUBSET_RAW_VS_S | gt1500 | ESTIMABLE | 0.0405848963 | 0.0362093634 | -0.00437553289 | 1/2 | 5 | 5467 |
| G1 | 41 | SUBSET_RAW_VS_FULL_RAW | 1001_1500 | ESTIMABLE | 0.0675474321 | 0.0279485619 | -0.0395988702 | 0/3 | 9 | 2594 |
| G1 | 41 | SUBSET_RAW_VS_FULL_RAW | 101_200 | ESTIMABLE | 0.0209939586 | 0.0203423451 | -0.000651613465 | 2/4 | 14 | 1268 |
| G1 | 41 | SUBSET_RAW_VS_FULL_RAW | 201_500 | ESTIMABLE | 0.0346178942 | 0.0310091066 | -0.00360878758 | 1/4 | 14 | 3600 |
| G1 | 41 | SUBSET_RAW_VS_FULL_RAW | 501_800 | ESTIMABLE | 0.0485109529 | 0.0285960087 | -0.0199149442 | 1/4 | 12 | 2645 |
| G1 | 41 | SUBSET_RAW_VS_FULL_RAW | 801_1000 | ESTIMABLE | 0.0520834199 | 0.0280323724 | -0.0240510474 | 0/3 | 9 | 1687 |
| G1 | 41 | SUBSET_RAW_VS_FULL_RAW | full | ESTIMABLE | 0.0351166973 | 0.0267123291 | -0.00840436813 | 0/4 | 14 | 17261 |
| G1 | 41 | SUBSET_RAW_VS_FULL_RAW | gt1500 | ESTIMABLE | 0.0405848963 | 0.0353925781 | -0.00519231819 | 0/2 | 5 | 5467 |
| G1 | 41 | SUBSET_S_VS_FULL_S | 1001_1500 | ESTIMABLE | 0.0707899314 | 0.0603688685 | -0.0104210629 | 0/3 | 9 | 2594 |
| G1 | 41 | SUBSET_S_VS_FULL_S | 101_200 | ESTIMABLE | 0.024242416 | 0.0245824105 | 0.000339994508 | 2/4 | 14 | 1268 |
| G1 | 41 | SUBSET_S_VS_FULL_S | 201_500 | ESTIMABLE | 0.0512253356 | 0.0533775751 | 0.0021522395 | 2/4 | 14 | 3600 |
| G1 | 41 | SUBSET_S_VS_FULL_S | 501_800 | ESTIMABLE | 0.0766652368 | 0.0766663934 | 1.15655855e-06 | 2/4 | 12 | 2645 |
| G1 | 41 | SUBSET_S_VS_FULL_S | 801_1000 | ESTIMABLE | 0.0684526815 | 0.0695694633 | 0.0011167818 | 2/3 | 9 | 1687 |
| G1 | 41 | SUBSET_S_VS_FULL_S | full | ESTIMABLE | 0.0441851878 | 0.0433660104 | -0.00081917748 | 1/4 | 14 | 17261 |
| G1 | 41 | SUBSET_S_VS_FULL_S | gt1500 | ESTIMABLE | 0.0362093634 | 0.0429778903 | 0.00676852684 | 2/2 | 5 | 5467 |
| G1 | 73 | SUBSET_RAW_VS_S | 1001_1500 | ESTIMABLE | 0.0794632577 | 0.0770215721 | -0.00244168565 | 1/3 | 9 | 2594 |
| G1 | 73 | SUBSET_RAW_VS_S | 101_200 | ESTIMABLE | 0.0248326469 | 0.0245206836 | -0.000311963288 | 2/4 | 14 | 1268 |
| G1 | 73 | SUBSET_RAW_VS_S | 201_500 | ESTIMABLE | 0.0415647434 | 0.055923373 | 0.0143586297 | 4/4 | 14 | 3600 |
| G1 | 73 | SUBSET_RAW_VS_S | 501_800 | ESTIMABLE | 0.056911437 | 0.0795758256 | 0.0226643886 | 4/4 | 12 | 2645 |
| G1 | 73 | SUBSET_RAW_VS_S | 801_1000 | ESTIMABLE | 0.0733442298 | 0.0771152959 | 0.00377106605 | 1/3 | 9 | 1687 |
| G1 | 73 | SUBSET_RAW_VS_S | full | ESTIMABLE | 0.0395663368 | 0.0444046887 | 0.00483835189 | 2/4 | 14 | 17261 |
| G1 | 73 | SUBSET_RAW_VS_S | gt1500 | ESTIMABLE | 0.0473406182 | 0.0421620948 | -0.0051785234 | 0/2 | 5 | 5467 |
| G1 | 73 | SUBSET_RAW_VS_FULL_RAW | 1001_1500 | ESTIMABLE | 0.0794632577 | 0.0279485619 | -0.0515146958 | 0/3 | 9 | 2594 |
| G1 | 73 | SUBSET_RAW_VS_FULL_RAW | 101_200 | ESTIMABLE | 0.0248326469 | 0.0203423451 | -0.00449030185 | 2/4 | 14 | 1268 |
| G1 | 73 | SUBSET_RAW_VS_FULL_RAW | 201_500 | ESTIMABLE | 0.0415647434 | 0.0310091066 | -0.0105556367 | 1/4 | 14 | 3600 |
| G1 | 73 | SUBSET_RAW_VS_FULL_RAW | 501_800 | ESTIMABLE | 0.056911437 | 0.0285960087 | -0.0283154283 | 1/4 | 12 | 2645 |
| G1 | 73 | SUBSET_RAW_VS_FULL_RAW | 801_1000 | ESTIMABLE | 0.0733442298 | 0.0280323724 | -0.0453118574 | 0/3 | 9 | 1687 |
| G1 | 73 | SUBSET_RAW_VS_FULL_RAW | full | ESTIMABLE | 0.0395663368 | 0.0267123291 | -0.0128540077 | 1/4 | 14 | 17261 |
| G1 | 73 | SUBSET_RAW_VS_FULL_RAW | gt1500 | ESTIMABLE | 0.0473406182 | 0.0353925781 | -0.0119480401 | 0/2 | 5 | 5467 |
| G1 | 73 | SUBSET_S_VS_FULL_S | 1001_1500 | ESTIMABLE | 0.0770215721 | 0.0603688685 | -0.0166527035 | 1/3 | 9 | 2594 |
| G1 | 73 | SUBSET_S_VS_FULL_S | 101_200 | ESTIMABLE | 0.0245206836 | 0.0245824105 | 6.17268204e-05 | 2/4 | 14 | 1268 |
| G1 | 73 | SUBSET_S_VS_FULL_S | 201_500 | ESTIMABLE | 0.055923373 | 0.0533775751 | -0.00254579793 | 1/4 | 14 | 3600 |
| G1 | 73 | SUBSET_S_VS_FULL_S | 501_800 | ESTIMABLE | 0.0795758256 | 0.0766663934 | -0.00290943223 | 2/4 | 12 | 2645 |
| G1 | 73 | SUBSET_S_VS_FULL_S | 801_1000 | ESTIMABLE | 0.0771152959 | 0.0695694633 | -0.00754583256 | 1/3 | 9 | 1687 |
| G1 | 73 | SUBSET_S_VS_FULL_S | full | ESTIMABLE | 0.0444046887 | 0.0433660104 | -0.00103867838 | 2/4 | 14 | 17261 |
| G1 | 73 | SUBSET_S_VS_FULL_S | gt1500 | ESTIMABLE | 0.0421620948 | 0.0429778903 | 0.000815795487 | 1/2 | 5 | 5467 |
| G1 | 103 | SUBSET_RAW_VS_S | 1001_1500 | ESTIMABLE | 0.0485517343 | 0.059834581 | 0.0112828467 | 2/3 | 9 | 2594 |
| G1 | 103 | SUBSET_RAW_VS_S | 101_200 | ESTIMABLE | 0.0243460907 | 0.024695544 | 0.000349453349 | 2/4 | 14 | 1268 |
| G1 | 103 | SUBSET_RAW_VS_S | 201_500 | ESTIMABLE | 0.0404548641 | 0.0540889329 | 0.0136340688 | 3/4 | 14 | 3600 |
| G1 | 103 | SUBSET_RAW_VS_S | 501_800 | ESTIMABLE | 0.0569886834 | 0.0767414795 | 0.019752796 | 3/4 | 12 | 2645 |
| G1 | 103 | SUBSET_RAW_VS_S | 801_1000 | ESTIMABLE | 0.045848159 | 0.0683714105 | 0.0225232515 | 3/3 | 9 | 1687 |
| G1 | 103 | SUBSET_RAW_VS_S | full | ESTIMABLE | 0.033115196 | 0.0425019023 | 0.00938670631 | 4/4 | 14 | 17261 |
| G1 | 103 | SUBSET_RAW_VS_S | gt1500 | ESTIMABLE | 0.0451936923 | 0.0497946085 | 0.00460091621 | 2/2 | 5 | 5467 |
| G1 | 103 | SUBSET_RAW_VS_FULL_RAW | 1001_1500 | ESTIMABLE | 0.0485517343 | 0.0279485619 | -0.0206031723 | 0/3 | 9 | 2594 |
| G1 | 103 | SUBSET_RAW_VS_FULL_RAW | 101_200 | ESTIMABLE | 0.0243460907 | 0.0203423451 | -0.00400374556 | 1/4 | 14 | 1268 |
| G1 | 103 | SUBSET_RAW_VS_FULL_RAW | 201_500 | ESTIMABLE | 0.0404548641 | 0.0310091066 | -0.00944575748 | 1/4 | 14 | 3600 |
| G1 | 103 | SUBSET_RAW_VS_FULL_RAW | 501_800 | ESTIMABLE | 0.0569886834 | 0.0285960087 | -0.0283926747 | 0/4 | 12 | 2645 |
| G1 | 103 | SUBSET_RAW_VS_FULL_RAW | 801_1000 | ESTIMABLE | 0.045848159 | 0.0280323724 | -0.0178157866 | 0/3 | 9 | 1687 |
| G1 | 103 | SUBSET_RAW_VS_FULL_RAW | full | ESTIMABLE | 0.033115196 | 0.0267123291 | -0.00640286683 | 1/4 | 14 | 17261 |
| G1 | 103 | SUBSET_RAW_VS_FULL_RAW | gt1500 | ESTIMABLE | 0.0451936923 | 0.0353925781 | -0.00980111423 | 1/2 | 5 | 5467 |
| G1 | 103 | SUBSET_S_VS_FULL_S | 1001_1500 | ESTIMABLE | 0.059834581 | 0.0603688685 | 0.000534287533 | 2/3 | 9 | 2594 |
| G1 | 103 | SUBSET_S_VS_FULL_S | 101_200 | ESTIMABLE | 0.024695544 | 0.0245824105 | -0.000113133533 | 2/4 | 14 | 1268 |
| G1 | 103 | SUBSET_S_VS_FULL_S | 201_500 | ESTIMABLE | 0.0540889329 | 0.0533775751 | -0.000711357841 | 1/4 | 14 | 3600 |
| G1 | 103 | SUBSET_S_VS_FULL_S | 501_800 | ESTIMABLE | 0.0767414795 | 0.0766663934 | -7.5086063e-05 | 2/4 | 12 | 2645 |
| G1 | 103 | SUBSET_S_VS_FULL_S | 801_1000 | ESTIMABLE | 0.0683714105 | 0.0695694633 | 0.00119805282 | 2/3 | 9 | 1687 |
| G1 | 103 | SUBSET_S_VS_FULL_S | full | ESTIMABLE | 0.0425019023 | 0.0433660104 | 0.000864108077 | 1/4 | 14 | 17261 |
| G1 | 103 | SUBSET_S_VS_FULL_S | gt1500 | ESTIMABLE | 0.0497946085 | 0.0429778903 | -0.00681671829 | 0/2 | 5 | 5467 |
| G2 | 19 | SUBSET_RAW_VS_S | 1001_1500 | ESTIMABLE | 0.0995242671 | 0.101325033 | 0.00180076621 | 1/1 | 2 | 264 |
| G2 | 19 | SUBSET_RAW_VS_S | 101_200 | ESTIMABLE | 0.0105209897 | 0.00673347099 | -0.00378751873 | 1/4 | 12 | 1071 |
| G2 | 19 | SUBSET_RAW_VS_S | 201_500 | ESTIMABLE | 0.0263824319 | 0.0170228159 | -0.00935961599 | 0/4 | 12 | 3284 |
| G2 | 19 | SUBSET_RAW_VS_S | 501_800 | ESTIMABLE | 0.0643215776 | 0.0429668812 | -0.0213546965 | 0/4 | 10 | 1446 |
| G2 | 19 | SUBSET_RAW_VS_S | 801_1000 | ESTIMABLE | 0.0649171578 | 0.0551089062 | -0.00980825161 | 1/2 | 3 | 440 |
| G2 | 19 | SUBSET_RAW_VS_S | full | ESTIMABLE | 0.0310118817 | 0.0220650308 | -0.00894685089 | 0/4 | 12 | 6505 |
| G2 | 19 | SUBSET_RAW_VS_S | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 19 | SUBSET_RAW_VS_FULL_RAW | 1001_1500 | ESTIMABLE | 0.0995242671 | 0.0338243566 | -0.0656999104 | 0/1 | 2 | 264 |
| G2 | 19 | SUBSET_RAW_VS_FULL_RAW | 101_200 | ESTIMABLE | 0.0105209897 | 0.00691940674 | -0.00360158298 | 1/4 | 12 | 1071 |
| G2 | 19 | SUBSET_RAW_VS_FULL_RAW | 201_500 | ESTIMABLE | 0.0263824319 | 0.0150693152 | -0.0113131167 | 0/4 | 12 | 3284 |
| G2 | 19 | SUBSET_RAW_VS_FULL_RAW | 501_800 | ESTIMABLE | 0.0643215776 | 0.0344091662 | -0.0299124115 | 0/4 | 10 | 1446 |
| G2 | 19 | SUBSET_RAW_VS_FULL_RAW | 801_1000 | ESTIMABLE | 0.0649171578 | 0.0304141163 | -0.0345030415 | 0/2 | 3 | 440 |
| G2 | 19 | SUBSET_RAW_VS_FULL_RAW | full | ESTIMABLE | 0.0310118817 | 0.0159099178 | -0.0151019639 | 0/4 | 12 | 6505 |
| G2 | 19 | SUBSET_RAW_VS_FULL_RAW | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 19 | SUBSET_S_VS_FULL_S | 1001_1500 | ESTIMABLE | 0.101325033 | 0.0821182377 | -0.0192067956 | 0/1 | 2 | 264 |
| G2 | 19 | SUBSET_S_VS_FULL_S | 101_200 | ESTIMABLE | 0.00673347099 | 0.00792517535 | 0.00119170436 | 3/4 | 12 | 1071 |
| G2 | 19 | SUBSET_S_VS_FULL_S | 201_500 | ESTIMABLE | 0.0170228159 | 0.0254185235 | 0.00839570756 | 3/4 | 12 | 3284 |
| G2 | 19 | SUBSET_S_VS_FULL_S | 501_800 | ESTIMABLE | 0.0429668812 | 0.0506559646 | 0.00768908348 | 2/4 | 10 | 1446 |
| G2 | 19 | SUBSET_S_VS_FULL_S | 801_1000 | ESTIMABLE | 0.0551089062 | 0.0506015065 | -0.00450739966 | 1/2 | 3 | 440 |
| G2 | 19 | SUBSET_S_VS_FULL_S | full | ESTIMABLE | 0.0220650308 | 0.0279926356 | 0.00592760479 | 2/4 | 12 | 6505 |
| G2 | 19 | SUBSET_S_VS_FULL_S | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 41 | SUBSET_RAW_VS_S | 1001_1500 | ESTIMABLE | 0.0695819531 | 0.0823632366 | 0.0127812835 | 1/1 | 2 | 264 |
| G2 | 41 | SUBSET_RAW_VS_S | 101_200 | ESTIMABLE | 0.00535016272 | 0.00919056777 | 0.00384040505 | 4/4 | 12 | 1071 |
| G2 | 41 | SUBSET_RAW_VS_S | 201_500 | ESTIMABLE | 0.0136898612 | 0.0267953704 | 0.0131055092 | 3/4 | 12 | 3284 |
| G2 | 41 | SUBSET_RAW_VS_S | 501_800 | ESTIMABLE | 0.0316311489 | 0.0564544989 | 0.02482335 | 4/4 | 10 | 1446 |
| G2 | 41 | SUBSET_RAW_VS_S | 801_1000 | ESTIMABLE | 0.0230672228 | 0.0662694893 | 0.0432022665 | 2/2 | 3 | 440 |
| G2 | 41 | SUBSET_RAW_VS_S | full | ESTIMABLE | 0.0153354916 | 0.0309962086 | 0.0156607169 | 4/4 | 12 | 6505 |
| G2 | 41 | SUBSET_RAW_VS_S | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 41 | SUBSET_RAW_VS_FULL_RAW | 1001_1500 | ESTIMABLE | 0.0695819531 | 0.0338243566 | -0.0357575964 | 0/1 | 2 | 264 |
| G2 | 41 | SUBSET_RAW_VS_FULL_RAW | 101_200 | ESTIMABLE | 0.00535016272 | 0.00691940674 | 0.00156924402 | 3/4 | 12 | 1071 |
| G2 | 41 | SUBSET_RAW_VS_FULL_RAW | 201_500 | ESTIMABLE | 0.0136898612 | 0.0150693152 | 0.00137945405 | 4/4 | 12 | 3284 |
| G2 | 41 | SUBSET_RAW_VS_FULL_RAW | 501_800 | ESTIMABLE | 0.0316311489 | 0.0344091662 | 0.00277801732 | 4/4 | 10 | 1446 |
| G2 | 41 | SUBSET_RAW_VS_FULL_RAW | 801_1000 | ESTIMABLE | 0.0230672228 | 0.0304141163 | 0.00734689343 | 2/2 | 3 | 440 |
| G2 | 41 | SUBSET_RAW_VS_FULL_RAW | full | ESTIMABLE | 0.0153354916 | 0.0159099178 | 0.000574426134 | 3/4 | 12 | 6505 |
| G2 | 41 | SUBSET_RAW_VS_FULL_RAW | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 41 | SUBSET_S_VS_FULL_S | 1001_1500 | ESTIMABLE | 0.0823632366 | 0.0821182377 | -0.000244998891 | 0/1 | 2 | 264 |
| G2 | 41 | SUBSET_S_VS_FULL_S | 101_200 | ESTIMABLE | 0.00919056777 | 0.00792517535 | -0.00126539242 | 1/4 | 12 | 1071 |
| G2 | 41 | SUBSET_S_VS_FULL_S | 201_500 | ESTIMABLE | 0.0267953704 | 0.0254185235 | -0.00137684689 | 1/4 | 12 | 3284 |
| G2 | 41 | SUBSET_S_VS_FULL_S | 501_800 | ESTIMABLE | 0.0564544989 | 0.0506559646 | -0.00579853427 | 1/4 | 10 | 1446 |
| G2 | 41 | SUBSET_S_VS_FULL_S | 801_1000 | ESTIMABLE | 0.0662694893 | 0.0506015065 | -0.0156679828 | 0/2 | 3 | 440 |
| G2 | 41 | SUBSET_S_VS_FULL_S | full | ESTIMABLE | 0.0309962086 | 0.0279926356 | -0.00300357295 | 0/4 | 12 | 6505 |
| G2 | 41 | SUBSET_S_VS_FULL_S | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 73 | SUBSET_RAW_VS_S | 1001_1500 | ESTIMABLE | 0.061166075 | 0.0454250346 | -0.0157410403 | 0/1 | 2 | 264 |
| G2 | 73 | SUBSET_RAW_VS_S | 101_200 | ESTIMABLE | 0.00706124931 | 0.00914025581 | 0.00207900651 | 2/4 | 12 | 1071 |
| G2 | 73 | SUBSET_RAW_VS_S | 201_500 | ESTIMABLE | 0.0163572192 | 0.0281489448 | 0.0117917256 | 3/4 | 12 | 3284 |
| G2 | 73 | SUBSET_RAW_VS_S | 501_800 | ESTIMABLE | 0.032162664 | 0.0495890742 | 0.0174264101 | 2/4 | 10 | 1446 |
| G2 | 73 | SUBSET_RAW_VS_S | 801_1000 | ESTIMABLE | 0.0230067583 | 0.0415066155 | 0.0184998572 | 1/2 | 3 | 440 |
| G2 | 73 | SUBSET_RAW_VS_S | full | ESTIMABLE | 0.0172770239 | 0.02903158 | 0.0117545561 | 2/4 | 12 | 6505 |
| G2 | 73 | SUBSET_RAW_VS_S | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 73 | SUBSET_RAW_VS_FULL_RAW | 1001_1500 | ESTIMABLE | 0.061166075 | 0.0338243566 | -0.0273417183 | 0/1 | 2 | 264 |
| G2 | 73 | SUBSET_RAW_VS_FULL_RAW | 101_200 | ESTIMABLE | 0.00706124931 | 0.00691940674 | -0.000141842569 | 2/4 | 12 | 1071 |
| G2 | 73 | SUBSET_RAW_VS_FULL_RAW | 201_500 | ESTIMABLE | 0.0163572192 | 0.0150693152 | -0.00128790403 | 1/4 | 12 | 3284 |
| G2 | 73 | SUBSET_RAW_VS_FULL_RAW | 501_800 | ESTIMABLE | 0.032162664 | 0.0344091662 | 0.00224650215 | 1/4 | 10 | 1446 |
| G2 | 73 | SUBSET_RAW_VS_FULL_RAW | 801_1000 | ESTIMABLE | 0.0230067583 | 0.0304141163 | 0.00740735797 | 1/2 | 3 | 440 |
| G2 | 73 | SUBSET_RAW_VS_FULL_RAW | full | ESTIMABLE | 0.0172770239 | 0.0159099178 | -0.00136710609 | 1/4 | 12 | 6505 |
| G2 | 73 | SUBSET_RAW_VS_FULL_RAW | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 73 | SUBSET_S_VS_FULL_S | 1001_1500 | ESTIMABLE | 0.0454250346 | 0.0821182377 | 0.0366932031 | 1/1 | 2 | 264 |
| G2 | 73 | SUBSET_S_VS_FULL_S | 101_200 | ESTIMABLE | 0.00914025581 | 0.00792517535 | -0.00121508047 | 2/4 | 12 | 1071 |
| G2 | 73 | SUBSET_S_VS_FULL_S | 201_500 | ESTIMABLE | 0.0281489448 | 0.0254185235 | -0.00273042133 | 1/4 | 12 | 3284 |
| G2 | 73 | SUBSET_S_VS_FULL_S | 501_800 | ESTIMABLE | 0.0495890742 | 0.0506559646 | 0.00106689049 | 1/4 | 10 | 1446 |
| G2 | 73 | SUBSET_S_VS_FULL_S | 801_1000 | ESTIMABLE | 0.0415066155 | 0.0506015065 | 0.00909489106 | 1/2 | 3 | 440 |
| G2 | 73 | SUBSET_S_VS_FULL_S | full | ESTIMABLE | 0.02903158 | 0.0279926356 | -0.00103894439 | 2/4 | 12 | 6505 |
| G2 | 73 | SUBSET_S_VS_FULL_S | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 103 | SUBSET_RAW_VS_S | 1001_1500 | ESTIMABLE | 0.0803299382 | 0.102216933 | 0.0218869949 | 1/1 | 2 | 264 |
| G2 | 103 | SUBSET_RAW_VS_S | 101_200 | ESTIMABLE | 0.0128622468 | 0.0126727981 | -0.000189448706 | 3/4 | 12 | 1071 |
| G2 | 103 | SUBSET_RAW_VS_S | 201_500 | ESTIMABLE | 0.0280169481 | 0.0342780615 | 0.00626111344 | 2/4 | 12 | 3284 |
| G2 | 103 | SUBSET_RAW_VS_S | 501_800 | ESTIMABLE | 0.045605219 | 0.0610910232 | 0.0154858041 | 2/4 | 10 | 1446 |
| G2 | 103 | SUBSET_RAW_VS_S | 801_1000 | ESTIMABLE | 0.0341775698 | 0.072323457 | 0.0381458871 | 2/2 | 3 | 440 |
| G2 | 103 | SUBSET_RAW_VS_S | full | ESTIMABLE | 0.027547136 | 0.0385023279 | 0.0109551919 | 2/4 | 12 | 6505 |
| G2 | 103 | SUBSET_RAW_VS_S | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 103 | SUBSET_RAW_VS_FULL_RAW | 1001_1500 | ESTIMABLE | 0.0803299382 | 0.0338243566 | -0.0465055816 | 0/1 | 2 | 264 |
| G2 | 103 | SUBSET_RAW_VS_FULL_RAW | 101_200 | ESTIMABLE | 0.0128622468 | 0.00691940674 | -0.00594284009 | 1/4 | 12 | 1071 |
| G2 | 103 | SUBSET_RAW_VS_FULL_RAW | 201_500 | ESTIMABLE | 0.0280169481 | 0.0150693152 | -0.0129476329 | 1/4 | 12 | 3284 |
| G2 | 103 | SUBSET_RAW_VS_FULL_RAW | 501_800 | ESTIMABLE | 0.045605219 | 0.0344091662 | -0.0111960528 | 1/4 | 10 | 1446 |
| G2 | 103 | SUBSET_RAW_VS_FULL_RAW | 801_1000 | ESTIMABLE | 0.0341775698 | 0.0304141163 | -0.00376345357 | 1/2 | 3 | 440 |
| G2 | 103 | SUBSET_RAW_VS_FULL_RAW | full | ESTIMABLE | 0.027547136 | 0.0159099178 | -0.0116372182 | 1/4 | 12 | 6505 |
| G2 | 103 | SUBSET_RAW_VS_FULL_RAW | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |
| G2 | 103 | SUBSET_S_VS_FULL_S | 1001_1500 | ESTIMABLE | 0.102216933 | 0.0821182377 | -0.0200986954 | 0/1 | 2 | 264 |
| G2 | 103 | SUBSET_S_VS_FULL_S | 101_200 | ESTIMABLE | 0.0126727981 | 0.00792517535 | -0.00474762277 | 0/4 | 12 | 1071 |
| G2 | 103 | SUBSET_S_VS_FULL_S | 201_500 | ESTIMABLE | 0.0342780615 | 0.0254185235 | -0.00885953801 | 0/4 | 12 | 3284 |
| G2 | 103 | SUBSET_S_VS_FULL_S | 501_800 | ESTIMABLE | 0.0610910232 | 0.0506559646 | -0.0104350585 | 1/4 | 10 | 1446 |
| G2 | 103 | SUBSET_S_VS_FULL_S | 801_1000 | ESTIMABLE | 0.072323457 | 0.0506015065 | -0.0217219505 | 0/2 | 3 | 440 |
| G2 | 103 | SUBSET_S_VS_FULL_S | full | ESTIMABLE | 0.0385023279 | 0.0279926356 | -0.0105096923 | 0/4 | 12 | 6505 |
| G2 | 103 | SUBSET_S_VS_FULL_S | gt1500 | NOT_ESTIMABLE | 不可估 | 不可估 | 不可估 | None/0 | 0 | 0 |

若所有子集保持RAW正增量，样本量约39本身不足以解释全部来源差异；若全部失去，样本不足是相容候选但非唯一原因；若符号混合，则样本/协议组合敏感。任何一种都不单独证明测量、温度、化学或某个Mamba层是唯一原因。

## P2：竞争解释、创新边界与停止

见 [MECHANISM_EVIDENCE_MATRIX](MECHANISM_EVIDENCE_MATRIX.md) 和 [先例边界](PRIOR_ART_AND_INNOVATION_BOUNDARY.md)。GRU/通用Flow、Ridge/KRR、经验退化函数、条件查询和多尺度Mamba均已有先例；本轮没有完成作者方法同合同新训练。

**NO_JUSTIFIED_ARCHITECTURE_NEXT。** Support/condition/sample diagnosis does not isolate a Mamba-specific layer deficiency versus strong ordinary predictors.

优势是保留来源、角色、支持、全部子集与反例，且只用源验证作解释依据；风险是来源因素共变、协议组少、重复开发暴露和子集/scaler/支持联动。执行与公式依赖置信度由身份/复算确定；唯一因果解释与论文级创新未建立。

本轮停止：不启动新Mamba模块、更多核、神经训练、outer或新split。真正未暴露验证须有独立来源/协议、清楚的计划/实际控制语义和同信息强基线；新split名字不抹去历史暴露。
