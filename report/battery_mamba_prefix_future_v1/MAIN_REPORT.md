# Mamba 前缀表征与未来状态流：受控研究报告


**本轮来源：ISU_ILCC；研究出口：P3_ELIGIBLE_CONTROLLED_BASELINE。**

**主要后续决定：**仅执行已冻结的 MATR 双划分 Direct/Flow 复验，不追加架构或把普通状态流称创新。

| 信息预算 | RAW基线MAE | Flow MAE | 绝对收益 | 相对收益 | 资源门槛 | 匹配Direct门槛 | 双强基线均通过 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.0213560591 | 0.0195905632 | 0.00176549587 | 0.0826695535 | 是 | 是 | 是 |
| B | 0.0213540378 | 0.018527707 | 0.00282633089 | 0.132355806 | 是 | 是 | 是 |


## 问题、信息预算与先验边界


本轮只问：固定合法前缀、V1.1 监督、同信息强基线与训练预算后，Mamba 的层级前缀编码及冻结条件的稳定状态流是否具有可复现的独立收益。不是先假定 Mamba 或连续状态流构成创新，再以单个均值包装机制。

A 仅使用前100条 RAW(V/I/Q)、SOH、对应观测 mask 和本电池 SOH100 anchor；不提供协议元数据。B 另提供任务书已定义的可观测条件元数据。A/B 同结构，A 的 M 被置零，因此有部分输入列参数不活跃，不能称两者有效容量严格相同。B 没有 GRU_B 对照，不能从 B 的正结果断言 Mamba 特异性。

未观测化学体系、温度和未来工况时，合法前缀支持条件统计预测，不能唯一反演可识别的电化学退化状态或预测任意未来控制下的响应。未将真实寿命、未来有效长度或后续电压电流作为输入。未来坐标为原 provided 记录坐标，不宣称已核实物理循环间隔。

P0 的论文与官方代码证据见 ../mamba_prior_art/MODULE_LEVEL_AUDIT.md、NOVELTY_DIFFERENCE.md 和同目录文献矩阵。已确认负对角 A 与常数驱动 b 的条件线性流属于经典稳定潜在 SSM/latent ODE。其半群只适用于固定同一电池的 A,b；显式依赖时间的读出不继承 SOH 半群、物理单调性或稳定性。

Direct 和 Flow 都在同一128个 Query 上监督，再按原 FP64 插值重建；Direct 同样满足查询顺序、批次和网格一致性，该性质不能当作 Flow 独有收益。

## 固定协议与执行数量


全部 source-train/source-validation 选择终态封存后才统一打开对应 test 评分。ISU 主阶段为7臂×G1/G2×42/3407=28个新增单元，Flat/Hier Mamba、Hier GRU 与 Direct/Flow 形成预登记匹配比较；B 只比较 Hier Mamba 两种 Head。MATR 仅在预登记资源及机制门槛通过后批准8个对应预算的 Direct/Flow 单元。两来源分别评估，不混成一个均值，也不是跨来源零样本迁移。

| 计划 | 实际启动 | 完成 | 失败/受限 | 未启动 | 真实调试更新 | 评分身份 | 成功归档 | 评分失败 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28 | 28 | 28 | 0 | 0 | 0 | 38 | 38 | 0 |


神经终态：{"COMPLETE": 28}；失败身份保留，不能静默缩减矩阵。仅合成数据的工程测试不计入真实 source 调试或正式训练。

| 有效成功 | 物理成功 | 物理尝试 | AMP跳步 | 未决/作废 | 物理计费 |
| --- | --- | --- | --- | --- | --- |
| 17100 | 17100 | 17100 | 0 | 0 | 17100 |


每单元最多800次成功优化更新，每25次验证，至少200次后按patience6早停。固定 AdamW lr=3e-4、weight_decay=1e-4、clip=1、batch32、原 mask Query MSE；BF16投影、FP32 scan/flow、FP32评估；不按 test 结果变精度、改预算或追加超参数。每个验证事件保存完整 checkpoint，best/last/resume 及优化器、RNG、批次顺序可恢复，独立复算选中验证结果。

| G | 模型 | seed | 状态 | 有效更新 | best | 完整遍历 | late best | 验证checkpoint完整 | 独立复算 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | FlatMamba_Direct_A | 42 | COMPLETE | 250 | 100 | 62 | 否 | 是 | PASS |
| G1 | FlatMamba_Direct_A | 3407 | COMPLETE | 275 | 125 | 68 | 否 | 是 | PASS |
| G2 | FlatMamba_Direct_A | 42 | COMPLETE | 800 | 800 | 200 | 是 | 是 | PASS |
| G2 | FlatMamba_Direct_A | 3407 | COMPLETE | 800 | 800 | 200 | 是 | 是 | PASS |
| G1 | HierMamba_Direct_A | 42 | COMPLETE | 800 | 725 | 200 | 否 | 是 | PASS |
| G1 | HierMamba_Direct_A | 3407 | COMPLETE | 625 | 475 | 156 | 否 | 是 | PASS |
| G2 | HierMamba_Direct_A | 42 | COMPLETE | 800 | 775 | 200 | 是 | 是 | PASS |
| G2 | HierMamba_Direct_A | 3407 | COMPLETE | 800 | 800 | 200 | 是 | 是 | PASS |
| G1 | HierMamba_Flow_A | 42 | COMPLETE | 475 | 325 | 118 | 否 | 是 | PASS |
| G1 | HierMamba_Flow_A | 3407 | COMPLETE | 475 | 325 | 118 | 否 | 是 | PASS |
| G2 | HierMamba_Flow_A | 42 | COMPLETE | 550 | 400 | 137 | 否 | 是 | PASS |
| G2 | HierMamba_Flow_A | 3407 | COMPLETE | 550 | 400 | 137 | 否 | 是 | PASS |
| G1 | HierGRU_Direct_A | 42 | COMPLETE | 800 | 750 | 200 | 是 | 是 | PASS |
| G1 | HierGRU_Direct_A | 3407 | COMPLETE | 800 | 725 | 200 | 否 | 是 | PASS |
| G2 | HierGRU_Direct_A | 42 | COMPLETE | 800 | 775 | 200 | 是 | 是 | PASS |
| G2 | HierGRU_Direct_A | 3407 | COMPLETE | 800 | 800 | 200 | 是 | 是 | PASS |
| G1 | HierGRU_Flow_A | 42 | COMPLETE | 550 | 400 | 137 | 否 | 是 | PASS |
| G1 | HierGRU_Flow_A | 3407 | COMPLETE | 525 | 375 | 131 | 否 | 是 | PASS |
| G2 | HierGRU_Flow_A | 42 | COMPLETE | 800 | 800 | 200 | 是 | 是 | PASS |
| G2 | HierGRU_Flow_A | 3407 | COMPLETE | 600 | 450 | 150 | 否 | 是 | PASS |
| G1 | HierMamba_Direct_B | 42 | COMPLETE | 250 | 100 | 62 | 否 | 是 | PASS |
| G1 | HierMamba_Direct_B | 3407 | COMPLETE | 275 | 125 | 68 | 否 | 是 | PASS |
| G2 | HierMamba_Direct_B | 42 | COMPLETE | 800 | 800 | 200 | 是 | 是 | PASS |
| G2 | HierMamba_Direct_B | 3407 | COMPLETE | 800 | 775 | 200 | 是 | 是 | PASS |
| G1 | HierMamba_Flow_B | 42 | COMPLETE | 475 | 325 | 118 | 否 | 是 | PASS |
| G1 | HierMamba_Flow_B | 3407 | COMPLETE | 475 | 325 | 118 | 否 | 是 | PASS |
| G2 | HierMamba_Flow_B | 42 | COMPLETE | 550 | 400 | 137 | 否 | 是 | PASS |
| G2 | HierMamba_Flow_B | 3407 | COMPLETE | 600 | 450 | 150 | 否 | 是 | PASS |


| G | 基线 | 状态 | alpha | eta | 新拟合数 |
| --- | --- | --- | --- | --- | --- |
| G1 | Ridge_RAW_A | COMPLETE | 100 | NA | 0 |
| G1 | Ridge_S_A | COMPLETE | 10000 | NA | 0 |
| G1 | Ridge_RAW_B | COMPLETE | 100 | NA | 0 |
| G1 | Ridge_S_B | COMPLETE | 10000 | NA | 0 |
| G2 | Ridge_RAW_A | COMPLETE | 100 | NA | 0 |
| G2 | Ridge_S_A | COMPLETE | 10 | NA | 0 |
| G2 | Ridge_RAW_B | COMPLETE | 100 | NA | 0 |
| G2 | Ridge_S_B | COMPLETE | 10 | NA | 0 |


## 同信息强基线、近远端与反例


误差为 .2*(encoded prediction−target)，单位是真实容量保持率；0.0005等于0.05个百分点。依次按点→电池→协议组→来源→G→seed平均风险，不集成预测。RMSE 先逐电池开方，再按同样层级平均。确定性 Ridge 只保留一份身份，不能把与两种子配对当作两个独立基线。

all 为全注册评分队列；B_joint 为同时具有 near 与 far 支持的同电池子集。near=101–200、mid=201–500、far=501–5000。无支持须显式不可估，不补值或删掉一域后继续声称完整比较。

| 模型 | 队列 | 窗口 | MAE | RMSE | bias | 电池 | 协议组 | 点 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FlatMamba_Direct_A | B_joint | far | 0.0684333217 | 0.0702204597 | 0.0529801267 | 40 | 17 | 24492 | COMPLETE |
| FlatMamba_Direct_A | B_joint | full | 0.0405307488 | 0.0472999263 | 0.0241920495 | 40 | 17 | 39212 | COMPLETE |
| FlatMamba_Direct_A | B_joint | mid | 0.039215701 | 0.042323972 | 0.0170440516 | 40 | 17 | 11047 | COMPLETE |
| FlatMamba_Direct_A | B_joint | near | 0.0151013985 | 0.0181398804 | 0.00110329438 | 40 | 17 | 3673 | COMPLETE |
| FlatMamba_Direct_A | all | far | 0.0684333217 | 0.0702204597 | 0.0529801267 | 40 | 17 | 24492 | COMPLETE |
| FlatMamba_Direct_A | all | full | 0.0391971062 | 0.0457818011 | 0.0263603214 | 57 | 18 | 43483 | COMPLETE |
| FlatMamba_Direct_A | all | mid | 0.0419308242 | 0.0450076811 | 0.0247752978 | 57 | 18 | 13789 | COMPLETE |
| FlatMamba_Direct_A | all | near | 0.0148593236 | 0.0178470511 | 0.00331933463 | 57 | 18 | 5202 | COMPLETE |
| HierGRU_Direct_A | B_joint | far | 0.033021889 | 0.0349733957 | 0.0117597906 | 40 | 17 | 24492 | COMPLETE |
| HierGRU_Direct_A | B_joint | full | 0.0227406314 | 0.0262079538 | 0.000558732663 | 40 | 17 | 39212 | COMPLETE |
| HierGRU_Direct_A | B_joint | mid | 0.0234205331 | 0.0251653261 | -0.0055651349 | 40 | 17 | 11047 | COMPLETE |
| HierGRU_Direct_A | B_joint | near | 0.0129185281 | 0.0156419522 | -0.00359712644 | 40 | 17 | 3673 | COMPLETE |
| HierGRU_Direct_A | all | far | 0.033021889 | 0.0349733957 | 0.0117597906 | 40 | 17 | 24492 | COMPLETE |
| HierGRU_Direct_A | all | full | 0.0214783445 | 0.0253564925 | 0.00523107359 | 57 | 18 | 43483 | COMPLETE |
| HierGRU_Direct_A | all | mid | 0.0239928737 | 0.0261095144 | 0.00326471595 | 57 | 18 | 13789 | COMPLETE |
| HierGRU_Direct_A | all | near | 0.0118291083 | 0.0143445232 | -0.00155228385 | 57 | 18 | 5202 | COMPLETE |
| HierGRU_Flow_A | B_joint | far | 0.0274265589 | 0.0299047226 | 0.0104095624 | 40 | 17 | 24492 | COMPLETE |
| HierGRU_Flow_A | B_joint | full | 0.0202299154 | 0.0237497745 | -0.00245543193 | 40 | 17 | 39212 | COMPLETE |
| HierGRU_Flow_A | B_joint | mid | 0.0207832316 | 0.0225574646 | -0.00983064592 | 40 | 17 | 11047 | COMPLETE |
| HierGRU_Flow_A | B_joint | near | 0.0127600405 | 0.0154331028 | -0.00513753884 | 40 | 17 | 3673 | COMPLETE |
| HierGRU_Flow_A | all | far | 0.0274265589 | 0.0299047226 | 0.0104095624 | 40 | 17 | 24492 | COMPLETE |
| HierGRU_Flow_A | all | full | 0.0190736714 | 0.0230172268 | 0.00226439413 | 57 | 18 | 43483 | COMPLETE |
| HierGRU_Flow_A | all | mid | 0.0210815251 | 0.0232992334 | -0.000858430536 | 57 | 18 | 13789 | COMPLETE |
| HierGRU_Flow_A | all | near | 0.0115253606 | 0.0139673526 | -0.00305363548 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Direct_A | B_joint | far | 0.0365877552 | 0.0385750483 | 0.0178538959 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_A | B_joint | full | 0.0234792941 | 0.0276320654 | 0.00338951995 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Direct_A | B_joint | mid | 0.0244384347 | 0.0265640905 | -0.00191456464 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Direct_A | B_joint | near | 0.0128474454 | 0.0155964315 | -0.00286909821 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Direct_A | all | far | 0.0365877552 | 0.0385750483 | 0.0178538959 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_A | all | full | 0.02284205 | 0.0273396437 | 0.0079327014 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Direct_A | all | mid | 0.026326189 | 0.0287621892 | 0.00707764954 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Direct_A | all | near | 0.0119869886 | 0.0145766104 | -0.000676988287 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Direct_B | B_joint | far | 0.0684270923 | 0.0701845281 | 0.050402169 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_B | B_joint | full | 0.0405182687 | 0.0471572918 | 0.0224495009 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Direct_B | B_joint | mid | 0.0392293638 | 0.0422224251 | 0.0159351491 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Direct_B | B_joint | near | 0.015127038 | 0.0181708709 | 0.00087207988 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Direct_B | all | far | 0.0684270923 | 0.0701845281 | 0.050402169 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_B | all | full | 0.0389157865 | 0.045342011 | 0.0247883374 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Direct_B | all | mid | 0.0415646473 | 0.044545254 | 0.0236800632 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Direct_B | all | near | 0.0148345905 | 0.0178171093 | 0.00307288458 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_A | B_joint | far | 0.0277833116 | 0.0302224482 | 0.00466605314 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A | B_joint | full | 0.0211652301 | 0.0245233947 | -0.00635719732 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_A | B_joint | mid | 0.0218207495 | 0.0233383287 | -0.0132445344 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_A | B_joint | near | 0.0129110185 | 0.0156400519 | -0.00582161269 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_A | all | far | 0.0277833116 | 0.0302224482 | 0.00466605314 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A | all | full | 0.0195905632 | 0.0233939577 | -0.0009896593 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_A | all | mid | 0.021315083 | 0.0233150365 | -0.00396618147 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_A | all | near | 0.0115750424 | 0.0140392598 | -0.00369467482 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_B | B_joint | far | 0.0263439405 | 0.0288050593 | 0.00505829604 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B | B_joint | full | 0.0200833169 | 0.0234406093 | -0.00570047199 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_B | B_joint | mid | 0.0210828453 | 0.0226737891 | -0.0126929689 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_B | B_joint | near | 0.0127549991 | 0.0154955073 | -0.00566238355 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_B | all | far | 0.0263439405 | 0.0288050593 | 0.00505829604 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B | all | full | 0.018527707 | 0.0222819915 | -0.000655625091 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_B | all | mid | 0.0205099474 | 0.0225677445 | -0.00366928429 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_B | all | near | 0.0114445901 | 0.013918943 | -0.00360751223 | 57 | 18 | 5202 | COMPLETE |
| KRR_RAW_B | B_joint | far | 0.0320615002 | 0.0356990606 | 0.014371015 | 40 | 17 | 24492 | COMPLETE |
| KRR_RAW_B | B_joint | full | 0.023292133 | 0.0279662977 | 0.00314351677 | 40 | 17 | 39212 | COMPLETE |
| KRR_RAW_B | B_joint | mid | 0.0203053367 | 0.0225572095 | -0.00400294471 | 40 | 17 | 11047 | COMPLETE |
| KRR_RAW_B | B_joint | near | 0.0121311408 | 0.0145548297 | -0.000878015688 | 40 | 17 | 3673 | COMPLETE |
| KRR_RAW_B | all | far | 0.0320615002 | 0.0356990606 | 0.014371015 | 40 | 17 | 24492 | COMPLETE |
| KRR_RAW_B | all | full | 0.0229295704 | 0.0280512595 | 0.00727844199 | 57 | 18 | 43483 | COMPLETE |
| KRR_RAW_B | all | mid | 0.0220373865 | 0.0246202409 | 0.00406131997 | 57 | 18 | 13789 | COMPLETE |
| KRR_RAW_B | all | near | 0.0119492498 | 0.0142430099 | 0.000629604281 | 57 | 18 | 5202 | COMPLETE |
| Ridge_RAW_A | B_joint | far | 0.0278856192 | 0.030447739 | 0.001913761 | 40 | 17 | 24492 | COMPLETE |
| Ridge_RAW_A | B_joint | full | 0.0228796292 | 0.0266420795 | -0.00394915292 | 40 | 17 | 39212 | COMPLETE |
| Ridge_RAW_A | B_joint | mid | 0.0231852574 | 0.0250058198 | -0.0114462362 | 40 | 17 | 11047 | COMPLETE |
| Ridge_RAW_A | B_joint | near | 0.0126196534 | 0.0154882926 | -0.00328608408 | 40 | 17 | 3673 | COMPLETE |
| Ridge_RAW_A | all | far | 0.0278856192 | 0.030447739 | 0.001913761 | 40 | 17 | 24492 | COMPLETE |
| Ridge_RAW_A | all | full | 0.0213560591 | 0.025364058 | 0.00128391489 | 57 | 18 | 43483 | COMPLETE |
| Ridge_RAW_A | all | mid | 0.0228556027 | 0.024918269 | -0.00280536032 | 57 | 18 | 13789 | COMPLETE |
| Ridge_RAW_A | all | near | 0.0121748357 | 0.0148072384 | -0.00174699795 | 57 | 18 | 5202 | COMPLETE |
| Ridge_RAW_B | B_joint | far | 0.0278616698 | 0.0304223982 | 0.00180087366 | 40 | 17 | 24492 | COMPLETE |
| Ridge_RAW_B | B_joint | full | 0.0228691878 | 0.0266331825 | -0.00402913674 | 40 | 17 | 39212 | COMPLETE |
| Ridge_RAW_B | B_joint | mid | 0.0232190397 | 0.0250372761 | -0.0115163822 | 40 | 17 | 11047 | COMPLETE |
| Ridge_RAW_B | B_joint | near | 0.0126107657 | 0.015492482 | -0.00334875753 | 40 | 17 | 3673 | COMPLETE |
| Ridge_RAW_B | all | far | 0.0278616698 | 0.0304223982 | 0.00180087366 | 40 | 17 | 24492 | COMPLETE |
| Ridge_RAW_B | all | full | 0.0213540378 | 0.0253632928 | 0.00119229573 | 57 | 18 | 43483 | COMPLETE |
| Ridge_RAW_B | all | mid | 0.022894472 | 0.024952806 | -0.00288737744 | 57 | 18 | 13789 | COMPLETE |
| Ridge_RAW_B | all | near | 0.0121783355 | 0.0148235187 | -0.00183121934 | 57 | 18 | 5202 | COMPLETE |
| Ridge_S_A | B_joint | far | 0.0529037959 | 0.0577769175 | 0.0351242558 | 40 | 17 | 24492 | COMPLETE |
| Ridge_S_A | B_joint | full | 0.035719515 | 0.0436334464 | 0.0119114966 | 40 | 17 | 39212 | COMPLETE |
| Ridge_S_A | B_joint | mid | 0.0333183593 | 0.0353187817 | -0.00646175135 | 40 | 17 | 11047 | COMPLETE |
| Ridge_S_A | B_joint | near | 0.0144633644 | 0.0178314228 | -0.00296317935 | 40 | 17 | 3673 | COMPLETE |
| Ridge_S_A | all | far | 0.0529037959 | 0.0577769175 | 0.0351242558 | 40 | 17 | 24492 | COMPLETE |
| Ridge_S_A | all | full | 0.0348108125 | 0.0426336336 | 0.0159214231 | 57 | 18 | 43483 | COMPLETE |
| Ridge_S_A | all | mid | 0.0353429393 | 0.0377798049 | 0.00423854015 | 57 | 18 | 13789 | COMPLETE |
| Ridge_S_A | all | near | 0.0137922621 | 0.0169891035 | -0.000497741572 | 57 | 18 | 5202 | COMPLETE |
| Ridge_S_B | B_joint | far | 0.0516392988 | 0.0564156541 | 0.0358131821 | 40 | 17 | 24492 | COMPLETE |
| Ridge_S_B | B_joint | full | 0.0348046458 | 0.0425360461 | 0.0131107539 | 40 | 17 | 39212 | COMPLETE |
| Ridge_S_B | B_joint | mid | 0.0322943605 | 0.0343477314 | -0.00421119669 | 40 | 17 | 11047 | COMPLETE |
| Ridge_S_B | B_joint | near | 0.0138788491 | 0.0172094836 | -0.00219648054 | 40 | 17 | 3673 | COMPLETE |
| Ridge_S_B | all | far | 0.0516392988 | 0.0564156541 | 0.0358131821 | 40 | 17 | 24492 | COMPLETE |
| Ridge_S_B | all | full | 0.0340351187 | 0.04161335 | 0.0167256612 | 57 | 18 | 43483 | COMPLETE |
| Ridge_S_B | all | mid | 0.0344273192 | 0.0368908353 | 0.0056594659 | 57 | 18 | 13789 | COMPLETE |
| Ridge_S_B | all | near | 0.0134842165 | 0.0166241171 | 0.000248631401 | 57 | 18 | 5202 | COMPLETE |


| 对照(candidate−baseline) | 队列 | 窗口 | candidate MAE | baseline MAE | 收益 | 相对收益 | 改善电池比例 | 改善协议比例 | 电池 | 组 | 点 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HierMamba_Flow_A - Ridge_RAW_A | all | full | 0.0195905632 | 0.0213560591 | 0.00176549587 | 0.0826695535 | 0.649122807 | 0.666666667 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | near | 0.0115750424 | 0.0121748357 | 0.000599793313 | 0.0492650026 | 0.561403509 | 0.555555556 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | mid | 0.021315083 | 0.0228556027 | 0.0015405197 | 0.0674022784 | 0.666666667 | 0.611111111 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | far | 0.0277833116 | 0.0278856192 | 0.00010230768 | 0.003668833 | 0.5 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | full | 0.0211652301 | 0.0228796292 | 0.00171439914 | 0.0749312467 | 0.625 | 0.647058824 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | near | 0.0129110185 | 0.0126196534 | -0.000291365017 | -0.0230881948 | 0.5 | 0.470588235 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | mid | 0.0218207495 | 0.0231852574 | 0.00136450794 | 0.0588523957 | 0.65 | 0.647058824 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | far | 0.0277833116 | 0.0278856192 | 0.00010230768 | 0.003668833 | 0.5 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | all | full | 0.02284205 | 0.0213560591 | -0.00148599087 | -0.0695816986 | 0.49122807 | 0.5 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | all | near | 0.0119869886 | 0.0121748357 | 0.000187847061 | 0.0154291249 | 0.50877193 | 0.5 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | all | mid | 0.026326189 | 0.0228556027 | -0.00347058629 | -0.151848382 | 0.473684211 | 0.5 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | all | far | 0.0365877552 | 0.0278856192 | -0.00870213596 | -0.312065365 | 0.45 | 0.470588235 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | B_joint | full | 0.0234792941 | 0.0228796292 | -0.000599664887 | -0.0262095544 | 0.5 | 0.470588235 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | B_joint | near | 0.0128474454 | 0.0126196534 | -0.000227791942 | -0.0180505704 | 0.45 | 0.470588235 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | B_joint | mid | 0.0244384347 | 0.0231852574 | -0.00125317727 | -0.0540506086 | 0.525 | 0.470588235 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | B_joint | far | 0.0365877552 | 0.0278856192 | -0.00870213596 | -0.312065365 | 0.45 | 0.470588235 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | all | full | 0.018527707 | 0.0213540378 | 0.00282633089 | 0.132355806 | 0.614035088 | 0.722222222 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | all | near | 0.0114445901 | 0.0121783355 | 0.000733745351 | 0.0602500525 | 0.561403509 | 0.555555556 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | all | mid | 0.0205099474 | 0.022894472 | 0.00238452464 | 0.104152856 | 0.666666667 | 0.611111111 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | all | far | 0.0263439405 | 0.0278616698 | 0.00151772928 | 0.0544737371 | 0.575 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | B_joint | full | 0.0200833169 | 0.0228691878 | 0.00278587091 | 0.121817659 | 0.55 | 0.647058824 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | B_joint | near | 0.0127549991 | 0.0126107657 | -0.000144233363 | -0.01143732 | 0.5 | 0.470588235 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | B_joint | mid | 0.0210828453 | 0.0232190397 | 0.00213619444 | 0.0920018429 | 0.65 | 0.647058824 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | B_joint | far | 0.0263439405 | 0.0278616698 | 0.00151772928 | 0.0544737371 | 0.575 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_B - Ridge_RAW_B | all | full | 0.0389157865 | 0.0213540378 | -0.0175617486 | -0.822408798 | 0.280701754 | 0.222222222 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Direct_B - Ridge_RAW_B | all | near | 0.0148345905 | 0.0121783355 | -0.00265625501 | -0.218113142 | 0.403508772 | 0.388888889 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Direct_B - Ridge_RAW_B | all | mid | 0.0415646473 | 0.022894472 | -0.0186701753 | -0.815488353 | 0.280701754 | 0.222222222 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Direct_B - Ridge_RAW_B | all | far | 0.0684270923 | 0.0278616698 | -0.0405654225 | -1.45595805 | 0.275 | 0.176470588 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_B - Ridge_RAW_B | B_joint | full | 0.0405182687 | 0.0228691878 | -0.0176490809 | -0.771740609 | 0.3 | 0.176470588 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Direct_B - Ridge_RAW_B | B_joint | near | 0.015127038 | 0.0126107657 | -0.00251627227 | -0.199533663 | 0.375 | 0.411764706 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Direct_B - Ridge_RAW_B | B_joint | mid | 0.0392293638 | 0.0232190397 | -0.0160103241 | -0.689534291 | 0.3 | 0.176470588 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Direct_B - Ridge_RAW_B | B_joint | far | 0.0684270923 | 0.0278616698 | -0.0405654225 | -1.45595805 | 0.275 | 0.176470588 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | all | full | 0.0195905632 | 0.02284205 | 0.00325148674 | 0.142346538 | 0.649122807 | 0.611111111 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | all | near | 0.0115750424 | 0.0119869886 | 0.000411946251 | 0.0343661168 | 0.543859649 | 0.722222222 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | all | mid | 0.021315083 | 0.026326189 | 0.00501110599 | 0.190346806 | 0.701754386 | 0.722222222 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | all | far | 0.0277833116 | 0.0365877552 | 0.00880444364 | 0.240639077 | 0.5 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | B_joint | full | 0.0211652301 | 0.0234792941 | 0.00231406403 | 0.098557649 | 0.55 | 0.529411765 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | B_joint | near | 0.0129110185 | 0.0128474454 | -6.35730747e-05 | -0.00494830473 | 0.525 | 0.647058824 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | B_joint | mid | 0.0218207495 | 0.0244384347 | 0.00261768522 | 0.107113457 | 0.6 | 0.588235294 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | B_joint | far | 0.0277833116 | 0.0365877552 | 0.00880444364 | 0.240639077 | 0.5 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierGRU_Flow_A - HierGRU_Direct_A | all | full | 0.0190736714 | 0.0214783445 | 0.00240467308 | 0.111958027 | 0.596491228 | 0.777777778 | 57 | 18 | 43483 | COMPLETE |
| HierGRU_Flow_A - HierGRU_Direct_A | all | near | 0.0115253606 | 0.0118291083 | 0.000303747789 | 0.0256779953 | 0.649122807 | 0.777777778 | 57 | 18 | 5202 | COMPLETE |
| HierGRU_Flow_A - HierGRU_Direct_A | all | mid | 0.0210815251 | 0.0239928737 | 0.00291134867 | 0.121342225 | 0.666666667 | 0.777777778 | 57 | 18 | 13789 | COMPLETE |
| HierGRU_Flow_A - HierGRU_Direct_A | all | far | 0.0274265589 | 0.033021889 | 0.00559533004 | 0.169443064 | 0.625 | 0.764705882 | 40 | 17 | 24492 | COMPLETE |
| HierGRU_Flow_A - HierGRU_Direct_A | B_joint | full | 0.0202299154 | 0.0227406314 | 0.002510716 | 0.110406609 | 0.575 | 0.705882353 | 40 | 17 | 39212 | COMPLETE |
| HierGRU_Flow_A - HierGRU_Direct_A | B_joint | near | 0.0127600405 | 0.0129185281 | 0.000158487672 | 0.0122682453 | 0.625 | 0.705882353 | 40 | 17 | 3673 | COMPLETE |
| HierGRU_Flow_A - HierGRU_Direct_A | B_joint | mid | 0.0207832316 | 0.0234205331 | 0.0026373015 | 0.112606382 | 0.675 | 0.764705882 | 40 | 17 | 11047 | COMPLETE |
| HierGRU_Flow_A - HierGRU_Direct_A | B_joint | far | 0.0274265589 | 0.033021889 | 0.00559533004 | 0.169443064 | 0.625 | 0.764705882 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A - HierGRU_Flow_A | all | full | 0.0195905632 | 0.0190736714 | -0.000516891807 | -0.0270997542 | 0.614035088 | 0.5 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_A - HierGRU_Flow_A | all | near | 0.0115750424 | 0.0115253606 | -4.9681839e-05 | -0.00431065378 | 0.403508772 | 0.444444444 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_A - HierGRU_Flow_A | all | mid | 0.021315083 | 0.0210815251 | -0.00023355796 | -0.0110787981 | 0.49122807 | 0.333333333 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_A - HierGRU_Flow_A | all | far | 0.0277833116 | 0.0274265589 | -0.000356752632 | -0.0130075608 | 0.525 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A - HierGRU_Flow_A | B_joint | full | 0.0211652301 | 0.0202299154 | -0.000935314649 | -0.0462342342 | 0.525 | 0.470588235 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_A - HierGRU_Flow_A | B_joint | near | 0.0129110185 | 0.0127600405 | -0.000150977994 | -0.0118320937 | 0.325 | 0.411764706 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_A - HierGRU_Flow_A | B_joint | mid | 0.0218207495 | 0.0207832316 | -0.00103751791 | -0.0499209139 | 0.35 | 0.294117647 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_A - HierGRU_Flow_A | B_joint | far | 0.0277833116 | 0.0274265589 | -0.000356752632 | -0.0130075608 | 0.525 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_A - HierGRU_Direct_A | all | full | 0.02284205 | 0.0214783445 | -0.00136370546 | -0.0634921123 | 0.385964912 | 0.444444444 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Direct_A - HierGRU_Direct_A | all | near | 0.0119869886 | 0.0118291083 | -0.000157880301 | -0.0133467626 | 0.49122807 | 0.388888889 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Direct_A - HierGRU_Direct_A | all | mid | 0.026326189 | 0.0239928737 | -0.00233331528 | -0.0972503463 | 0.280701754 | 0.277777778 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Direct_A - HierGRU_Direct_A | all | far | 0.0365877552 | 0.033021889 | -0.00356586623 | -0.107984926 | 0.475 | 0.470588235 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_A - HierGRU_Direct_A | B_joint | full | 0.0234792941 | 0.0227406314 | -0.000738662675 | -0.0324820653 | 0.525 | 0.529411765 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Direct_A - HierGRU_Direct_A | B_joint | near | 0.0128474454 | 0.0129185281 | 7.10827525e-05 | 0.00550238787 | 0.55 | 0.470588235 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Direct_A - HierGRU_Direct_A | B_joint | mid | 0.0244384347 | 0.0234205331 | -0.00101790163 | -0.0434619325 | 0.375 | 0.352941176 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Direct_A - HierGRU_Direct_A | B_joint | far | 0.0365877552 | 0.033021889 | -0.00356586623 | -0.107984926 | 0.475 | 0.470588235 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_A - FlatMamba_Direct_A | all | full | 0.02284205 | 0.0391971062 | 0.0163550562 | 0.417251624 | 0.701754386 | 0.722222222 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Direct_A - FlatMamba_Direct_A | all | near | 0.0119869886 | 0.0148593236 | 0.00287233496 | 0.193301865 | 0.649122807 | 0.722222222 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Direct_A - FlatMamba_Direct_A | all | mid | 0.026326189 | 0.0419308242 | 0.0156046352 | 0.372151883 | 0.736842105 | 0.722222222 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Direct_A - FlatMamba_Direct_A | all | far | 0.0365877552 | 0.0684333217 | 0.0318455666 | 0.465351758 | 0.725 | 0.764705882 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_A - FlatMamba_Direct_A | B_joint | full | 0.0234792941 | 0.0405307488 | 0.0170514547 | 0.420704162 | 0.675 | 0.705882353 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Direct_A - FlatMamba_Direct_A | B_joint | near | 0.0128474454 | 0.0151013985 | 0.00225395308 | 0.149254593 | 0.65 | 0.588235294 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Direct_A - FlatMamba_Direct_A | B_joint | mid | 0.0244384347 | 0.039215701 | 0.0147772663 | 0.376820149 | 0.725 | 0.705882353 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Direct_A - FlatMamba_Direct_A | B_joint | far | 0.0365877552 | 0.0684333217 | 0.0318455666 | 0.465351758 | 0.725 | 0.764705882 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | all | full | 0.018527707 | 0.0389157865 | 0.0203880795 | 0.523902543 | 0.824561404 | 0.944444444 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | all | near | 0.0114445901 | 0.0148345905 | 0.00339000036 | 0.228519983 | 0.684210526 | 0.833333333 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | all | mid | 0.0205099474 | 0.0415646473 | 0.0210546999 | 0.506553076 | 0.824561404 | 0.944444444 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | all | far | 0.0263439405 | 0.0684270923 | 0.0420831518 | 0.615007161 | 0.85 | 0.882352941 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | B_joint | full | 0.0200833169 | 0.0405182687 | 0.0204349518 | 0.504339215 | 0.8 | 0.941176471 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | B_joint | near | 0.0127549991 | 0.015127038 | 0.00237203891 | 0.15680789 | 0.725 | 0.764705882 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | B_joint | mid | 0.0210828453 | 0.0392293638 | 0.0181465185 | 0.462574887 | 0.8 | 0.882352941 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | B_joint | far | 0.0263439405 | 0.0684270923 | 0.0420831518 | 0.615007161 | 0.85 | 0.882352941 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | all | full | 0.018527707 | 0.0195905632 | 0.00106285627 | 0.0542534821 | 0.526315789 | 0.611111111 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | all | near | 0.0114445901 | 0.0115750424 | 0.000130452268 | 0.0112701331 | 0.456140351 | 0.5 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | all | mid | 0.0205099474 | 0.021315083 | 0.000805135647 | 0.0377730477 | 0.543859649 | 0.555555556 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | all | far | 0.0263439405 | 0.0277833116 | 0.00143937102 | 0.0518070358 | 0.525 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | B_joint | full | 0.0200833169 | 0.0211652301 | 0.0010819132 | 0.0511174789 | 0.45 | 0.529411765 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | B_joint | near | 0.0127549991 | 0.0129110185 | 0.000156019385 | 0.0120842043 | 0.45 | 0.470588235 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | B_joint | mid | 0.0210828453 | 0.0218207495 | 0.000737904221 | 0.0338166304 | 0.475 | 0.470588235 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | B_joint | far | 0.0263439405 | 0.0277833116 | 0.00143937102 | 0.0518070358 | 0.525 | 0.529411765 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | all | full | 0.0389157865 | 0.02284205 | -0.0160737365 | -0.703690628 | 0.421052632 | 0.277777778 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | all | near | 0.0148345905 | 0.0119869886 | -0.00284760184 | -0.237557733 | 0.350877193 | 0.333333333 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | all | mid | 0.0415646473 | 0.026326189 | -0.0152384583 | -0.57883267 | 0.385964912 | 0.333333333 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | all | far | 0.0684270923 | 0.0365877552 | -0.0318393371 | -0.870218381 | 0.375 | 0.235294118 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | B_joint | full | 0.0405182687 | 0.0234792941 | -0.0170389746 | -0.725702166 | 0.375 | 0.235294118 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | B_joint | near | 0.015127038 | 0.0128474454 | -0.0022795926 | -0.177435477 | 0.375 | 0.411764706 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | B_joint | mid | 0.0392293638 | 0.0244384347 | -0.0147909291 | -0.605232261 | 0.325 | 0.294117647 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | B_joint | far | 0.0684270923 | 0.0365877552 | -0.0318393371 | -0.870218381 | 0.375 | 0.235294118 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B - KRR_RAW_B | all | full | 0.018527707 | 0.0229295704 | 0.00440186339 | 0.191973217 | 0.701754386 | 0.722222222 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_B - KRR_RAW_B | all | near | 0.0114445901 | 0.0119492498 | 0.000504659654 | 0.0422335848 | 0.596491228 | 0.555555556 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_B - KRR_RAW_B | all | mid | 0.0205099474 | 0.0220373865 | 0.0015274391 | 0.0693112636 | 0.684210526 | 0.611111111 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_B - KRR_RAW_B | all | far | 0.0263439405 | 0.0320615002 | 0.00571755962 | 0.178331007 | 0.65 | 0.588235294 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_B - KRR_RAW_B | B_joint | full | 0.0200833169 | 0.023292133 | 0.00320881608 | 0.137763943 | 0.65 | 0.647058824 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_B - KRR_RAW_B | B_joint | near | 0.0127549991 | 0.0121311408 | -0.000623858288 | -0.0514261848 | 0.5 | 0.470588235 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_B - KRR_RAW_B | B_joint | mid | 0.0210828453 | 0.0203053367 | -0.000777508507 | -0.0382908453 | 0.625 | 0.588235294 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_B - KRR_RAW_B | B_joint | far | 0.0263439405 | 0.0320615002 | 0.00571755962 | 0.178331007 | 0.65 | 0.588235294 | 40 | 17 | 24492 | COMPLETE |


gain_abs=baseline MAE−candidate MAE，正为改善。电池改善比例先对同电池的配对 seed 风险求平均再判方向，另存每 seed 比例。各 G、seed、source、组支持与预测范围均保存在 CSV；不能用改善最多的域、距离或电池比例替代主表。

| 对照 | G | 全轨迹绝对收益 | 电池 | 点 |
| --- | --- | --- | --- | --- |
| HierMamba_Flow_A - Ridge_RAW_A | G1 | -0.00164025343 | 2 | 773 |
| HierMamba_Flow_A - Ridge_RAW_A | G1 | -0.00524056139 | 3 | 1118 |
| HierMamba_Flow_A - Ridge_RAW_A | G1 | -0.0102665483 | 2 | 5252 |
| HierMamba_Flow_A - Ridge_RAW_A | G2 | -0.00281276405 | 2 | 1209 |
| HierMamba_Flow_A - Ridge_RAW_A | G2 | -0.00402935358 | 4 | 1342 |
| HierMamba_Flow_A - Ridge_RAW_A | G2 | -0.0143450828 | 2 | 2647 |
| HierMamba_Direct_A - Ridge_RAW_A | G1 | -0.0166593843 | 2 | 773 |
| HierMamba_Direct_A - Ridge_RAW_A | G1 | -0.012533806 | 4 | 1600 |
| HierMamba_Direct_A - Ridge_RAW_A | G1 | -0.00144048177 | 3 | 1118 |
| HierMamba_Direct_A - Ridge_RAW_A | G1 | -0.00711018125 | 2 | 5252 |
| HierMamba_Direct_A - Ridge_RAW_A | G2 | -0.0109464908 | 3 | 767 |
| HierMamba_Direct_A - Ridge_RAW_A | G2 | -0.0202314992 | 4 | 1513 |
| HierMamba_Direct_A - Ridge_RAW_A | G2 | -0.00837806078 | 2 | 1209 |
| HierMamba_Direct_A - Ridge_RAW_A | G2 | -0.00806604788 | 4 | 1342 |
| HierMamba_Direct_A - Ridge_RAW_A | G2 | -0.00231171755 | 2 | 2647 |
| HierMamba_Flow_B - Ridge_RAW_B | G1 | -0.00173749008 | 2 | 773 |
| HierMamba_Flow_B - Ridge_RAW_B | G1 | -0.00544911822 | 3 | 1118 |
| HierMamba_Flow_B - Ridge_RAW_B | G1 | -0.00801293167 | 2 | 5252 |
| HierMamba_Flow_B - Ridge_RAW_B | G2 | -0.00136997896 | 2 | 1209 |
| HierMamba_Flow_B - Ridge_RAW_B | G2 | -0.00399383488 | 4 | 1342 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.050221132 | 1 | 1653 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.0617550459 | 2 | 773 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.0638780715 | 4 | 1600 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.0262686562 | 3 | 1473 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.0200948332 | 3 | 1118 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.0155260303 | 4 | 850 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.0473114878 | 3 | 1757 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.00838801457 | 2 | 5252 |
| HierMamba_Direct_B - Ridge_RAW_B | G1 | -0.013905795 | 7 | 7772 |
| HierMamba_Direct_B - Ridge_RAW_B | G2 | -0.00962893106 | 3 | 767 |
| HierMamba_Direct_B - Ridge_RAW_B | G2 | -0.0191883403 | 4 | 1513 |
| HierMamba_Direct_B - Ridge_RAW_B | G2 | -0.00358248335 | 2 | 1209 |
| HierMamba_Direct_B - Ridge_RAW_B | G2 | -0.00692268081 | 4 | 1342 |
| HierMamba_Direct_B - Ridge_RAW_B | G2 | -0.0049931025 | 2 | 2647 |
| HierMamba_Flow_A - HierMamba_Direct_A | G1 | -0.00837825058 | 3 | 1473 |
| HierMamba_Flow_A - HierMamba_Direct_A | G1 | -0.00380007962 | 3 | 1118 |
| HierMamba_Flow_A - HierMamba_Direct_A | G1 | -0.00134982785 | 3 | 1757 |
| HierMamba_Flow_A - HierMamba_Direct_A | G1 | -0.00315636702 | 2 | 5252 |
| HierMamba_Flow_A - HierMamba_Direct_A | G1 | -0.00014464049 | 7 | 7772 |
| HierMamba_Flow_A - HierMamba_Direct_A | G2 | -0.0120333653 | 2 | 2647 |
| HierMamba_Flow_A - HierMamba_Direct_A | G2 | -0.00157981391 | 4 | 1445 |
| HierGRU_Flow_A - HierGRU_Direct_A | G1 | -3.40997364e-05 | 1 | 1653 |
| HierGRU_Flow_A - HierGRU_Direct_A | G1 | -0.00291706175 | 3 | 1473 |
| HierGRU_Flow_A - HierGRU_Direct_A | G1 | -0.00222577235 | 7 | 7772 |
| HierGRU_Flow_A - HierGRU_Direct_A | G2 | -0.000788509054 | 4 | 1342 |
| HierMamba_Flow_A - HierGRU_Flow_A | G1 | -0.00217783266 | 3 | 1473 |
| HierMamba_Flow_A - HierGRU_Flow_A | G1 | -0.00238693045 | 3 | 1118 |
| HierMamba_Flow_A - HierGRU_Flow_A | G1 | -0.000109191542 | 4 | 850 |
| HierMamba_Flow_A - HierGRU_Flow_A | G1 | -0.000548812817 | 3 | 1757 |
| HierMamba_Flow_A - HierGRU_Flow_A | G1 | -0.0058729754 | 2 | 5252 |
| HierMamba_Flow_A - HierGRU_Flow_A | G2 | -0.00240312709 | 2 | 1209 |
| HierMamba_Flow_A - HierGRU_Flow_A | G2 | -0.0118142467 | 2 | 2647 |
| HierMamba_Flow_A - HierGRU_Flow_A | G2 | -0.00106466634 | 3 | 4456 |
| HierMamba_Flow_A - HierGRU_Flow_A | G2 | -0.00155868332 | 4 | 1445 |
| HierMamba_Direct_A - HierGRU_Direct_A | G1 | -0.00142208964 | 1 | 1653 |
| HierMamba_Direct_A - HierGRU_Direct_A | G1 | -0.00529688397 | 2 | 773 |
| HierMamba_Direct_A - HierGRU_Direct_A | G1 | -0.00674272287 | 4 | 1600 |
| HierMamba_Direct_A - HierGRU_Direct_A | G1 | -0.000645494264 | 4 | 850 |
| HierMamba_Direct_A - HierGRU_Direct_A | G1 | -0.00119104878 | 7 | 7772 |
| HierMamba_Direct_A - HierGRU_Direct_A | G2 | -0.00781003402 | 3 | 767 |
| HierMamba_Direct_A - HierGRU_Direct_A | G2 | -0.0139870286 | 4 | 1513 |
| HierMamba_Direct_A - HierGRU_Direct_A | G2 | -0.00648867792 | 2 | 1209 |
| HierMamba_Direct_A - HierGRU_Direct_A | G2 | -0.00467067686 | 4 | 1342 |
| HierMamba_Direct_A - HierGRU_Direct_A | G2 | -0.00261705508 | 3 | 4456 |
| HierMamba_Direct_A - FlatMamba_Direct_A | G1 | -0.000720701773 | 2 | 5252 |
| HierMamba_Direct_A - FlatMamba_Direct_A | G2 | -0.0016485208 | 2 | 1209 |
| HierMamba_Direct_A - FlatMamba_Direct_A | G2 | -9.85290698e-05 | 4 | 1342 |
| HierMamba_Direct_A - FlatMamba_Direct_A | G2 | -0.000618234152 | 3 | 4456 |
| HierMamba_Direct_A - FlatMamba_Direct_A | G2 | -0.000298214571 | 4 | 1445 |
| HierMamba_Flow_B - HierMamba_Direct_B | G2 | -0.000321729182 | 4 | 1445 |
| HierMamba_Flow_B - HierMamba_Flow_A | G1 | -0.000193963298 | 3 | 1473 |
| HierMamba_Flow_B - HierMamba_Flow_A | G1 | -0.000223341326 | 3 | 1118 |
| HierMamba_Flow_B - HierMamba_Flow_A | G1 | -0.000602486939 | 3 | 1757 |
| HierMamba_Flow_B - HierMamba_Flow_A | G1 | -0.0017241081 | 7 | 7772 |
| HierMamba_Flow_B - HierMamba_Flow_A | G2 | -0.00175289404 | 3 | 2664 |
| HierMamba_Flow_B - HierMamba_Flow_A | G2 | -0.000747848627 | 4 | 1445 |
| HierMamba_Flow_B - HierMamba_Flow_A | G2 | -0.00204503995 | 3 | 5192 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.0521512171 | 1 | 1653 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.0449918449 | 2 | 773 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.0514181559 | 4 | 1600 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.0375532279 | 3 | 1473 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.0186691359 | 3 | 1118 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.0174945806 | 4 | 850 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.0520613615 | 3 | 1757 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.00152938765 | 2 | 5252 |
| HierMamba_Direct_B - HierMamba_Direct_A | G1 | -0.0161440538 | 7 | 7772 |
| HierMamba_Direct_B - HierMamba_Direct_A | G2 | -0.00254289075 | 2 | 2647 |
| HierMamba_Direct_B - HierMamba_Direct_A | G2 | -0.0016002901 | 3 | 2664 |
| HierMamba_Direct_B - HierMamba_Direct_A | G2 | -0.00200593336 | 4 | 1445 |
| HierMamba_Direct_B - HierMamba_Direct_A | G2 | -9.34512112e-05 | 3 | 5192 |
| HierMamba_Flow_B - KRR_RAW_B | G1 | -0.00800441906 | 3 | 1473 |
| HierMamba_Flow_B - KRR_RAW_B | G1 | -0.00391091887 | 3 | 1118 |
| HierMamba_Flow_B - KRR_RAW_B | G1 | -0.00347102841 | 2 | 5252 |
| HierMamba_Flow_B - KRR_RAW_B | G2 | -0.00572039618 | 2 | 1209 |
| HierMamba_Flow_B - KRR_RAW_B | G2 | -0.00373635859 | 4 | 1342 |


上表保留所有未改善协议组的数值，组身份在 PAIRED_PROTOCOL_GROUPS.csv 中以稳定哈希提供；逐电池原始身份与风险仅保存在本地私人归档。开发域与重叠训练集产生的历史暴露仍存在，两种子不构成独立泛化证明。

## 预登记门槛与结构归因


主资源门槛为 Flow 对同预算 Ridge_RAW：总体相对 MAE收益≥2%、绝对收益≥0.0005、两G方向均正、两seed总体方向均正、near恶化≤5%。匹配机制门槛为同 encoder 的 Flow 对 Direct 在每个G和每个seed方向严格为正。A优先，否则B；两个门槛同时满足才允许 P3。GRU用于分辨普通状态流与Mamba相关收益，不新增事后硬门槛。

MATR 外部阶段在训练前已登记同时超过同预算 RAW 与 S 强基线的要求；因该来源 S 可能更强，不能只选较弱 RAW 比较。这是内部协议留出复验，不能替代未使用来源的外部部署验证。

| 预算 | 比较 | 门槛 | 通过 | 值/证据 |
| --- | --- | --- | --- | --- |
| A | RAW | each_seed_overall_direction_positive | 是 | {"by_seed": {"3407": {"baseline_mae": 0.021356059099578058, "candidate_mae": 0.018334451718719804, "gain_abs": 0.0030216073808582537, "gain_rel": 0.14148712394778648}, "42": {"baseline_mae": 0.021356059099578058, "candidate_mae": 0.020846674738486278, "gain_abs": 0.0005093843610917796, "gain_rel": 0.023851983117139985}}} |
| A | RAW | each_split_direction_positive | 是 | {"by_split": {"G1": {"baseline_mae": 0.018062177347778326, "candidate_mae": 0.01747861666287765, "gain_abs": 0.0005835606849006747, "gain_rel": 0.03230843511634845}, "G2": {"baseline_mae": 0.02464994085137779, "candidate_mae": 0.02170250979432843, "gain_abs": 0.0029474310570493586, "gain_rel": 0.11957152655336348}}} |
| A | RAW | full_absolute_gain_at_least_0_0005 | 是 | {"threshold": 0.0005, "value": 0.0017654958709750167} |
| A | RAW | full_relative_gain_at_least_2_percent | 是 | {"threshold": 0.02, "value": 0.08266955353246323} |
| A | RAW | near_degradation_at_most_5_percent | 是 | {"maximum": 0.05, "value": -0.04926500259412829} |
| B | RAW | each_seed_overall_direction_positive | 是 | {"by_seed": {"3407": {"baseline_mae": 0.021354037849395612, "candidate_mae": 0.01746318906159605, "gain_abs": 0.0038908487877995605, "gain_rel": 0.18220670091720775}, "42": {"baseline_mae": 0.021354037849395612, "candidate_mae": 0.01959222485412454, "gain_abs": 0.001761812995271072, "gain_rel": 0.08250491114124052}}} |
| B | RAW | each_split_direction_positive | 是 | {"by_split": {"G1": {"baseline_mae": 0.01807258707941662, "candidate_mae": 0.017307823345458332, "gain_abs": 0.0007647637339582881, "gain_rel": 0.04231622902673957}, "G2": {"baseline_mae": 0.024635488619374604, "candidate_mae": 0.019747590570262263, "gain_abs": 0.004887898049112341, "gain_rel": 0.1984088127754141}}} |
| B | RAW | full_absolute_gain_at_least_0_0005 | 是 | {"threshold": 0.0005, "value": 0.0028263308915353162} |
| B | RAW | full_relative_gain_at_least_2_percent | 是 | {"threshold": 0.02, "value": 0.13235580602922414} |
| B | RAW | near_degradation_at_most_5_percent | 是 | {"maximum": 0.05, "value": -0.06025005246088237} |


| 预算 | 匹配Direct收益 | 按G | 按seed | 机制门槛 |
| --- | --- | --- | --- | --- |
| A | 0.00325148674 | {"G1": {"baseline_mae": 0.019776598331170663, "candidate_mae": 0.01747861666287765, "gain_abs": 0.0022979816682930122, "gain_rel": 0.1161970137539313}, "G2": {"baseline_mae": 0.025907501602709274, "candidate_mae": 0.02170250979432843, "gain_abs": 0.004204991808380843, "gain_rel": 0.16230788567976415}} | {"3407": {"baseline_mae": 0.020732345656664132, "candidate_mae": 0.018334451718719804, "gain_abs": 0.002397893937944328, "gain_rel": 0.11565955814428347}, "42": {"baseline_mae": 0.024951754277215805, "candidate_mae": 0.020846674738486278, "gain_abs": 0.004105079538729527, "gain_rel": 0.16452067831070294}} | 是 |
| B | 0.0203880795 | {"G1": {"baseline_mae": 0.05222248335507688, "candidate_mae": 0.017307823345458332, "gain_abs": 0.03491466000961854, "gain_rel": 0.66857525277423}, "G2": {"baseline_mae": 0.025609089560067223, "candidate_mae": 0.019747590570262263, "gain_abs": 0.00586149898980496, "gain_rel": 0.22888353668554134}} | {"3407": {"baseline_mae": 0.038131664451168626, "candidate_mae": 0.01746318906159605, "gain_abs": 0.020668475389572574, "gain_rel": 0.54202919508118}, "42": {"baseline_mae": 0.03969990846397547, "candidate_mae": 0.01959222485412454, "gain_abs": 0.020107683609850928, "gain_rel": 0.5064919388440672}} | 是 |


| 队列 | 窗口 | Head收益交互 | 95%CI | 状态 |
| --- | --- | --- | --- | --- |
| all | full | 0.000846813654 | [-0.002497657983544913, 0.0038609947962435593] | COMPLETE |
| all | near | 0.000108198462 | [-0.000631299837739414, 0.000785127344702035] | COMPLETE |
| all | mid | 0.00209975732 | [-0.001156150493723193, 0.005430508791690332] | COMPLETE |
| all | far | 0.0032091136 | [-0.003815501151760807, 0.010760115569486452] | COMPLETE |
| B_joint | full | -0.000196651974 | [-0.004103751409322226, 0.0038444193913707275] | COMPLETE |
| B_joint | near | -0.000222060747 | [-0.0010197464890220249, 0.0005849185826896124] | COMPLETE |
| B_joint | mid | -1.96162842e-05 | [-0.0035389232183310033, 0.0038714410382595143] | COMPLETE |
| B_joint | far | 0.0032091136 | [-0.004075944063054268, 0.011114474208414707] | COMPLETE |


| 预算 | Direct对RAW收益 | Direct资源5项描述 | 是否P3门槛 |
| --- | --- | --- | --- |
| A | -0.00148599087 | 否 | 否 |
| B | -0.0175617486 | 否 | 否 |


Direct 对同信息 Ridge 的正证据单独保留。即使 Direct 有增益而 Flow 机制门槛失败，也只说明本轮 latent-flow 方案不晋级，不能关闭全部 Mamba 表征方向。

Head收益交互=(Mamba_Direct−Mamba_Flow)−(GRU_Direct−GRU_Flow)。相同 encoder 内 Direct/Flow 的注册结构、参数数量及初值相同，但各自联合训练后权重不同；该交互是匹配预测归因，不能称纯容量因果或物理机制证明。

2000次 bootstrap(seed20261029)先平均同协议组的配对seed风险，再在source×G内重采样同一协议组；CI只描述有限组支持下的不确定性，不将seed视为独立电池，不增加CI排零或多数电池改善的晋级门槛，也不包含训练和选模不确定性。

## 实现代价、梯度与复算身份


| G | 模型 | seed | 注册参数 | 有梯度张量参数 | 非零梯度张量参数 | 训练秒 | 训练峰VRAM字节 | 总峰VRAM字节 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | FlatMamba_Direct_A | 42 | 106160 | 106160 | 106160 | 52.421 | 191761408 | 191761408 |
| G1 | FlatMamba_Direct_A | 3407 | 106160 | 106160 | 106160 | 49.875 | 191761408 | 191761408 |
| G2 | FlatMamba_Direct_A | 42 | 106160 | 106160 | 106160 | 143.406 | 191761408 | 191761408 |
| G2 | FlatMamba_Direct_A | 3407 | 106160 | 106160 | 106160 | 129.562 | 191761408 | 191761408 |
| G1 | HierMamba_Direct_A | 42 | 134376 | 134376 | 134376 | 166.766 | 878365184 | 878365184 |
| G1 | HierMamba_Direct_A | 3407 | 134376 | 134376 | 134376 | 125.656 | 878365184 | 878365184 |
| G2 | HierMamba_Direct_A | 42 | 134376 | 134376 | 134376 | 145.687 | 878365184 | 878365184 |
| G2 | HierMamba_Direct_A | 3407 | 134376 | 134376 | 134376 | 177 | 878365184 | 878365184 |
| G1 | HierMamba_Flow_A | 42 | 134376 | 134376 | 134376 | 78.797 | 878365184 | 878365184 |
| G1 | HierMamba_Flow_A | 3407 | 134376 | 134376 | 134376 | 77.766 | 878365184 | 878365184 |
| G2 | HierMamba_Flow_A | 42 | 134376 | 134376 | 134376 | 94.969 | 878365184 | 878365184 |
| G2 | HierMamba_Flow_A | 3407 | 134376 | 134376 | 134376 | 96.813 | 878365184 | 878365184 |
| G1 | HierGRU_Direct_A | 42 | 124992 | 124992 | 124992 | 133.141 | 525371904 | 525371904 |
| G1 | HierGRU_Direct_A | 3407 | 124992 | 124992 | 124992 | 127.625 | 525371904 | 525371904 |
| G2 | HierGRU_Direct_A | 42 | 124992 | 124992 | 124992 | 125.14 | 525371904 | 525371904 |
| G2 | HierGRU_Direct_A | 3407 | 124992 | 124992 | 124992 | 143.219 | 525371904 | 525371904 |
| G1 | HierGRU_Flow_A | 42 | 124992 | 124992 | 124992 | 87.812 | 525371904 | 525371904 |
| G1 | HierGRU_Flow_A | 3407 | 124992 | 124992 | 124992 | 76.672 | 525371904 | 525371904 |
| G2 | HierGRU_Flow_A | 42 | 124992 | 124992 | 124992 | 125.25 | 525371904 | 525371904 |
| G2 | HierGRU_Flow_A | 3407 | 124992 | 124992 | 124992 | 113.391 | 525371904 | 525371904 |
| G1 | HierMamba_Direct_B | 42 | 134376 | 134376 | 134376 | 44.25 | 878365184 | 878365184 |
| G1 | HierMamba_Direct_B | 3407 | 134376 | 134376 | 134376 | 50.437 | 878365184 | 878365184 |
| G2 | HierMamba_Direct_B | 42 | 134376 | 134376 | 134376 | 151.453 | 878365184 | 878365184 |
| G2 | HierMamba_Direct_B | 3407 | 134376 | 134376 | 134376 | 168.485 | 878365184 | 878365184 |
| G1 | HierMamba_Flow_B | 42 | 134376 | 134376 | 134376 | 95 | 878365184 | 878365184 |
| G1 | HierMamba_Flow_B | 3407 | 134376 | 134376 | 134376 | 89.172 | 878365184 | 878365184 |
| G2 | HierMamba_Flow_B | 42 | 134376 | 134376 | 134376 | 101.235 | 878365184 | 878365184 |
| G2 | HierMamba_Flow_B | 3407 | 134376 | 134376 | 134376 | 131.828 | 878365184 | 878365184 |


梯度计数以完整 parameter tensor 计，不是逐元素有效容量。A 的 metadata 输入列可能不活跃；零初始化输出投影造成首次上游梯度为零是预期行为，后续实际路径及计数由合成验收和正式receipt核对。初值、encoder/head与选中权重 SHA256保存在执行记录，不以“同参数量”取代真正相同初值核验。

| G | 模型 | seed | 初值SHA256 | encoder初值SHA256 | head初值SHA256 | 选中checkpointSHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| G1 | FlatMamba_Direct_A | 42 | ee9ccae3ced1057a99c981320d8e3badca40d8cddb1710d9bf6d5d0583e2c32c | 576c4243bdde885db648556e89394b77500e3fb9742ae86b1d717eaef0f1650c | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 843737008e4d5ec8964f31791d700895fe67e9921a5f2836772ce2e1671d3b9a |
| G1 | FlatMamba_Direct_A | 3407 | e8160e64110fa6216bd6c9f4045bc0f3bdce6b31f04dce81bdfb395aacb9bf8c | 89fada8c019b32c46c157b1f1b0eae4e61a1a8a36bae44e300d935418a7c6598 | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | b36d3fd530124a62c367e3ea0789ba6f90dddd5b799d19f3493e3d24debde699 |
| G2 | FlatMamba_Direct_A | 42 | ee9ccae3ced1057a99c981320d8e3badca40d8cddb1710d9bf6d5d0583e2c32c | 576c4243bdde885db648556e89394b77500e3fb9742ae86b1d717eaef0f1650c | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 23c68deec32b198edabd7d4ef70f2043c0bd0ce89fbff60e37c5c65d323629ca |
| G2 | FlatMamba_Direct_A | 3407 | e8160e64110fa6216bd6c9f4045bc0f3bdce6b31f04dce81bdfb395aacb9bf8c | 89fada8c019b32c46c157b1f1b0eae4e61a1a8a36bae44e300d935418a7c6598 | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 29665d945b9af9d3b0947848273f163906772f3aca4231223f72dbc70022cc54 |
| G1 | HierMamba_Direct_A | 42 | 011c75f80ad1286d9a84232c345a4d71bba75b8450884b6cd20516df1ad278cb | 0ef516551679080102ce4e91390c2433d6f0ddf5fcb03f5396740d85441d1f82 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | e4917b8c05ba58c660cc4df1e9cca3d57837fe5a6b0f8614a4f761cbf0c4fedf |
| G1 | HierMamba_Direct_A | 3407 | a455623db731d37c076bea5631ed9056889bc55e604495f97fd11daf28ebadcc | 321ec75bfddfe0611199488c7b30189bbd4cf37a91f363f36c556f8e886a575b | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | e3e4ef2db45aa596156b54f5d409760356d4677927a799c1d72fcbbc511bd5bb |
| G2 | HierMamba_Direct_A | 42 | 011c75f80ad1286d9a84232c345a4d71bba75b8450884b6cd20516df1ad278cb | 0ef516551679080102ce4e91390c2433d6f0ddf5fcb03f5396740d85441d1f82 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 174c3eeb120f3b6e3862c9c94eb47dfca9b39bdd1422487ff0c36370a3f3e42a |
| G2 | HierMamba_Direct_A | 3407 | a455623db731d37c076bea5631ed9056889bc55e604495f97fd11daf28ebadcc | 321ec75bfddfe0611199488c7b30189bbd4cf37a91f363f36c556f8e886a575b | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | f93ad895e2502184214bdb9e3e9049569c45d04551cda19f9aaae0fbfc82dbb0 |
| G1 | HierMamba_Flow_A | 42 | 011c75f80ad1286d9a84232c345a4d71bba75b8450884b6cd20516df1ad278cb | 0ef516551679080102ce4e91390c2433d6f0ddf5fcb03f5396740d85441d1f82 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 8d99113db9bcc2e82495fbeade00595a1f1694070bc613bb04c3670e86918698 |
| G1 | HierMamba_Flow_A | 3407 | a455623db731d37c076bea5631ed9056889bc55e604495f97fd11daf28ebadcc | 321ec75bfddfe0611199488c7b30189bbd4cf37a91f363f36c556f8e886a575b | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 5429ab9f1aebb2148a4f2453814396888e21047f7b61b039130439b4139b7aa6 |
| G2 | HierMamba_Flow_A | 42 | 011c75f80ad1286d9a84232c345a4d71bba75b8450884b6cd20516df1ad278cb | 0ef516551679080102ce4e91390c2433d6f0ddf5fcb03f5396740d85441d1f82 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 7df11c633ec6dfae747420648f122c4e8b2562c6cb055f869dec8142e9bff265 |
| G2 | HierMamba_Flow_A | 3407 | a455623db731d37c076bea5631ed9056889bc55e604495f97fd11daf28ebadcc | 321ec75bfddfe0611199488c7b30189bbd4cf37a91f363f36c556f8e886a575b | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 3ae91a78abd95bb66aac101405c70b7fdeea09b06cf30c3ea79564e94e80ec96 |
| G1 | HierGRU_Direct_A | 42 | c8423d1f330981dbe8df759b8e50b482d85b7a3013bc5f4045e45c8f09abc7bf | 293e799d59df2227964b67e9d6b4384939b41b51513442ca1795f96031353941 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 47f9f9234a3fe982968590414cb10ba2cd812a6db70e782bf5ae45169001c89d |
| G1 | HierGRU_Direct_A | 3407 | b4957d07f1ba9988005516feb3b59f49131bc1bfe980c06a6723a19793921b22 | aafe55c4383402ef89b33210745332b9ebefd9a1a0ac53a310e85239fe40d86c | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 299e6ca497dd28e5884d04de709b72d7baa9d3385c2e694f4d961143a1d32eb0 |
| G2 | HierGRU_Direct_A | 42 | c8423d1f330981dbe8df759b8e50b482d85b7a3013bc5f4045e45c8f09abc7bf | 293e799d59df2227964b67e9d6b4384939b41b51513442ca1795f96031353941 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 3be538dd47442198154458cd53c2bd357bea1a996395b946e7c024adbc59d231 |
| G2 | HierGRU_Direct_A | 3407 | b4957d07f1ba9988005516feb3b59f49131bc1bfe980c06a6723a19793921b22 | aafe55c4383402ef89b33210745332b9ebefd9a1a0ac53a310e85239fe40d86c | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 0eae340d15fd55906f7bb42f514d9cf38a47b5b4a304b60bdde4008f4ad120f7 |
| G1 | HierGRU_Flow_A | 42 | c8423d1f330981dbe8df759b8e50b482d85b7a3013bc5f4045e45c8f09abc7bf | 293e799d59df2227964b67e9d6b4384939b41b51513442ca1795f96031353941 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 4a8a54c1726df5b260dac2d9d6f8bd3d2d0ca5012963914035e58ab69a2c0e82 |
| G1 | HierGRU_Flow_A | 3407 | b4957d07f1ba9988005516feb3b59f49131bc1bfe980c06a6723a19793921b22 | aafe55c4383402ef89b33210745332b9ebefd9a1a0ac53a310e85239fe40d86c | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 531b15355095c7c37c6912cbbb920269f71634e40b935044865f599c731516fc |
| G2 | HierGRU_Flow_A | 42 | c8423d1f330981dbe8df759b8e50b482d85b7a3013bc5f4045e45c8f09abc7bf | 293e799d59df2227964b67e9d6b4384939b41b51513442ca1795f96031353941 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | fc5dd3c426e5f00e7a69da430d09c951c02ea173452b4a3469b50e48b1494bc7 |
| G2 | HierGRU_Flow_A | 3407 | b4957d07f1ba9988005516feb3b59f49131bc1bfe980c06a6723a19793921b22 | aafe55c4383402ef89b33210745332b9ebefd9a1a0ac53a310e85239fe40d86c | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 644ed7542a2a7851f2d87539b926c735563f22af809f1c7f5cc3debaa080eec2 |
| G1 | HierMamba_Direct_B | 42 | 011c75f80ad1286d9a84232c345a4d71bba75b8450884b6cd20516df1ad278cb | 0ef516551679080102ce4e91390c2433d6f0ddf5fcb03f5396740d85441d1f82 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 661f4e6077e9b0918db590d50474a00c25a3c8a7efa1b3b662bf9fe3df94e2c6 |
| G1 | HierMamba_Direct_B | 3407 | a455623db731d37c076bea5631ed9056889bc55e604495f97fd11daf28ebadcc | 321ec75bfddfe0611199488c7b30189bbd4cf37a91f363f36c556f8e886a575b | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 032683d6c723babf08cfc6579dc8214cf21d9ad77557491e792cf60b21cc0102 |
| G2 | HierMamba_Direct_B | 42 | 011c75f80ad1286d9a84232c345a4d71bba75b8450884b6cd20516df1ad278cb | 0ef516551679080102ce4e91390c2433d6f0ddf5fcb03f5396740d85441d1f82 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | ac8db7b0d8796971f03aa7c038f7ac6969ef9390e3566f1f9432d5f54f46c4d4 |
| G2 | HierMamba_Direct_B | 3407 | a455623db731d37c076bea5631ed9056889bc55e604495f97fd11daf28ebadcc | 321ec75bfddfe0611199488c7b30189bbd4cf37a91f363f36c556f8e886a575b | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 65452dba11456553b2f31e637d5daeaf99c7b97e3f3e002d16122dd9254a8f9d |
| G1 | HierMamba_Flow_B | 42 | 011c75f80ad1286d9a84232c345a4d71bba75b8450884b6cd20516df1ad278cb | 0ef516551679080102ce4e91390c2433d6f0ddf5fcb03f5396740d85441d1f82 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 666026e5d7b9d91ae26999e025246ffe78d6f0eb8d1ac854e14876bd9112b090 |
| G1 | HierMamba_Flow_B | 3407 | a455623db731d37c076bea5631ed9056889bc55e604495f97fd11daf28ebadcc | 321ec75bfddfe0611199488c7b30189bbd4cf37a91f363f36c556f8e886a575b | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | 9b7ff5ab68785fbfe63467aaf2db0a8c6c3aca1dae32c0b0e658080ca148ecb5 |
| G2 | HierMamba_Flow_B | 42 | 011c75f80ad1286d9a84232c345a4d71bba75b8450884b6cd20516df1ad278cb | 0ef516551679080102ce4e91390c2433d6f0ddf5fcb03f5396740d85441d1f82 | 40d2b536c6724618cbd9862b3cac6bf7d1fa89aabd50e021f19870edf9b64feb | 0a101ffb965b85ebf39e7aaed306d540899a0bf226090a40cbf27246b2a6c2d1 |
| G2 | HierMamba_Flow_B | 3407 | a455623db731d37c076bea5631ed9056889bc55e604495f97fd11daf28ebadcc | 321ec75bfddfe0611199488c7b30189bbd4cf37a91f363f36c556f8e886a575b | 6741b76a06a9a37fb3564bb0612c83f67873fbf3c710b9453031239303110d2f | cb0d2bc72bd19a13aac7ef9cdc3fe37d79604e47f5ecf28ac9b4cc48519e69ce |


当前 Mamba2 scan 是为可核验性实现的纯 PyTorch dense SSD，序列项计算为O(L²)，没有使用 fused linear-time 官方训练内核。不能据此声称线性时间、部署加速或FLOPs优势；训练实际峰显存与耗时按上表报告。

合成剖析/FLOPs口径：{"actual_optimizer_updates": 0, "analytical_count_definition": {"front": "B*100*2*15*40*d + B*100*(2*d+4+m)*d", "gru": "seqs*L*6*d^2", "head": "B*((d+m)*d+d*2*d)+(B*Q+B)*((3*d+2+m)*128+128)", "mamba": "seqs*L*(d*(2*inner+2*N+H)+inner*d)+seqs*(L+3)*(inner+2*N)*4+seqs*L^2*N+seqs*H*L^2*P"}, "cuda_device": "NVIDIA GeForce RTX 4060 Laptop GPU", "cumulative_actual_synthetic_optimizer_updates": 4, "identity": {"batch": 32, "dtype": "CUDA_BF16_training_FP32_SSD_and_flow", "measurement": "synthetic_only", "numeric_policy": {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"}, "source_sha256": "1ac751e937580af39ba610d7283a1832005b3e204d2a997231dc49546633b158"}, "previous_profile_identity": {"batch": 32, "dtype": "CUDA_BF16_training_FP32_SSD_and_flow", "measurement": "synthetic_only", "source_sha256": "1ac751e937580af39ba610d7283a1832005b3e204d2a997231dc49546633b158"}, "profile_refresh_reason": "prelock source-only numerical parity check required TF32-off policy; no validation/test outcome tuning", "profiles": [{"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 1295482880, "analytical_linear_conv_kernel_MACs_batch32": 647741440, "architecture": "FlatMamba", "batch32_forward_backward_ms_median": 36.67269996367395, "batch32_forward_backward_ms_samples": [57.351799914613366, 57.230700040236115, 34.85019993968308, 24.504899978637695, 36.67269996367395], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 1318894722, "head": "Direct", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 190543872, "registered_parameters": 106160}, {"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 7067770880, "analytical_linear_conv_kernel_MACs_batch32": 3533885440, "architecture": "HierMamba", "batch32_forward_backward_ms_median": 73.17580003291368, "batch32_forward_backward_ms_samples": [80.32949990592897, 70.62210002914071, 73.17580003291368, 71.52720005251467, 80.2933000959456], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 7036750722, "head": "Direct", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 890165760, "registered_parameters": 134376}, {"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 7067770880, "analytical_linear_conv_kernel_MACs_batch32": 3533885440, "architecture": "HierMamba", "batch32_forward_backward_ms_median": 78.7425001617521, "batch32_forward_backward_ms_samples": [76.8860001116991, 78.872200101614, 77.73310015909374, 78.87289999052882, 78.7425001617521], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 7037537410, "head": "Flow", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 890165760, "registered_parameters": 134376}, {"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 5788549120, "analytical_linear_conv_kernel_MACs_batch32": 2894274560, "architecture": "HierGRU", "batch32_forward_backward_ms_median": 25.932899909093976, "batch32_forward_backward_ms_samples": [37.3409001622349, 24.475200101733208, 25.397100020200014, 26.708600111305714, 25.932899909093976], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 783233922, "head": "Direct", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 536081408, "registered_parameters": 124992}, {"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 5788549120, "analytical_linear_conv_kernel_MACs_batch32": 2894274560, "architecture": "HierGRU", "batch32_forward_backward_ms_median": 22.97680010087788, "batch32_forward_backward_ms_samples": [23.64319982007146, 22.53980003297329, 22.032400127500296, 24.568600114434958, 22.97680010087788], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 784020610, "head": "Flow", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 536081408, "registered_parameters": 124992}], "real_data_or_targets_used": false, "torch": "2.4.1+cu121", "zero_start_gradient_check_note": "Inherited from earlier four synthetic optimizer updates, before explicit final TF32-off policy. This final-policy timing uses no optimizer and is not an additional learning check.", "zero_start_then_learning_gradients": [{"frontend_abs_gradient": 0.0, "head_context_abs_gradient": 0.0, "step": 1}, {"frontend_abs_gradient": 0.18244689446873963, "head_context_abs_gradient": 0.11368365539237857, "step": 2}]}

## 结论强度、局限与停止


**P3状态：**APPROVED；选中预算=A。 P3执行回执：{"budget": "A", "status": "COMPLETE"}

仅执行已冻结的 MATR 双划分 Direct/Flow 复验，不追加架构或把普通状态流称创新。

可以写：当前冻结数据与信息预算下的强基线对照、全矩阵正负结果、Head与encoder匹配比较、每G/seed及近远端代价、执行及复算证据。只有门槛通过才能将受控预测结构列为后续研究候选。

不能写：普通Mamba/稳定潜在流就是新机制；潜变量识别LLI/LAM或电化学因果；latent稳定等于SOH稳定/单调；Query一致性只属于Flow；本轮已经解决未知未来工况、跨来源零样本泛化、实际部署或达到CCF等级。B正结果也不能弥补缺失的GRU_B。

优势：信息预算明确、合法前缀与训练域统计、强同信息线性/核基线、Direct/Flow同初值匹配、统一封存后评分、完整恢复及失败保留。风险：两seed、组数有限、开发暴露、source内部留组而非零样本迁移、有限800更新预算、固定摘要/encoder归纳偏置，以及未观测未来控制的不可识别性。执行可靠性的置信度由哈希/测试/独立复算确定；新颖性、物理解释与真实部署可迁移性置信度低。

本轮遵循已冻结的条件阶段与停止规则，不追加网络、seed、校准、损失、数据清洗或outer评估。无门槛时停止神经扩展；有门槛也仅执行精确批准的8单元P3，然后停止。全部权重、逐电池预测/标签/mask、scaler、训练历史、哈希及复算本地留存；公开仅代码、配置、匿名聚合报告及脱敏运行身份。
