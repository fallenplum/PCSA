# Mamba 前缀表征与未来状态流：受控研究报告


**本轮来源：MATR；研究出口：EXTERNAL_SUPPORT_NOT_ESTABLISHED。**

**主要后续决定：**按预登记外部范围报告所有正负结果；必须同时对照 RAW 与较强 S 基线，不继续追加模型。

| 信息预算 | RAW基线MAE | Flow MAE | 绝对收益 | 相对收益 | 资源门槛 | 匹配Direct门槛 | 双强基线均通过 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.0132310038 | 0.0256512337 | -0.0124202299 | -0.938721669 | 否 | 否 | 否 |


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
| 8 | 8 | 8 | 0 | 0 | 0 | 12 | 12 | 0 |


神经终态：{"COMPLETE": 8}；失败身份保留，不能静默缩减矩阵。仅合成数据的工程测试不计入真实 source 调试或正式训练。

| 有效成功 | 物理成功 | 物理尝试 | AMP跳步 | 未决/作废 | 物理计费 |
| --- | --- | --- | --- | --- | --- |
| 1950 | 1950 | 1950 | 0 | 0 | 1950 |


每单元最多800次成功优化更新，每25次验证，至少200次后按patience6早停。固定 AdamW lr=3e-4、weight_decay=1e-4、clip=1、batch32、原 mask Query MSE；BF16投影、FP32 scan/flow、FP32评估；不按 test 结果变精度、改预算或追加超参数。每个验证事件保存完整 checkpoint，best/last/resume 及优化器、RNG、批次顺序可恢复，独立复算选中验证结果。

| G | 模型 | seed | 状态 | 有效更新 | best | 完整遍历 | late best | 验证checkpoint完整 | 独立复算 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MG1 | HierMamba_Direct_A | 42 | COMPLETE | 250 | 100 | 125 | 否 | 是 | PASS |
| MG1 | HierMamba_Direct_A | 3407 | COMPLETE | 275 | 125 | 137 | 否 | 是 | PASS |
| MG1 | HierMamba_Flow_A | 42 | COMPLETE | 200 | 25 | 100 | 否 | 是 | PASS |
| MG1 | HierMamba_Flow_A | 3407 | COMPLETE | 200 | 50 | 100 | 否 | 是 | PASS |
| MG2 | HierMamba_Direct_A | 42 | COMPLETE | 325 | 175 | 162 | 否 | 是 | PASS |
| MG2 | HierMamba_Direct_A | 3407 | COMPLETE | 300 | 150 | 150 | 否 | 是 | PASS |
| MG2 | HierMamba_Flow_A | 42 | COMPLETE | 200 | 50 | 100 | 否 | 是 | PASS |
| MG2 | HierMamba_Flow_A | 3407 | COMPLETE | 200 | 50 | 100 | 否 | 是 | PASS |


| G | 基线 | 状态 | alpha | eta | 新拟合数 |
| --- | --- | --- | --- | --- | --- |
| MG1 | Ridge_RAW_A | COMPLETE | 1000 | NA | 1 |
| MG1 | Ridge_S_A | COMPLETE | 10 | NA | 1 |
| MG2 | Ridge_RAW_A | COMPLETE | 10 | NA | 1 |
| MG2 | Ridge_S_A | COMPLETE | 1 | NA | 1 |


## 同信息强基线、近远端与反例


误差为 .2*(encoded prediction−target)，单位是真实容量保持率；0.0005等于0.05个百分点。依次按点→电池→协议组→来源→G→seed平均风险，不集成预测。RMSE 先逐电池开方，再按同样层级平均。确定性 Ridge 只保留一份身份，不能把与两种子配对当作两个独立基线。

all 为全注册评分队列；B_joint 为同时具有 near 与 far 支持的同电池子集。near=101–200、mid=201–500、far=501–5000。无支持须显式不可估，不补值或删掉一域后继续声称完整比较。

| 模型 | 队列 | 窗口 | MAE | RMSE | bias | 电池 | 协议组 | 点 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HierMamba_Direct_A | B_joint | far | 0.0626960787 | 0.0721907614 | 0.0591257506 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Direct_A | B_joint | full | 0.0215302317 | 0.0368877621 | 0.0131925759 | 12 | 7 | 7362 | COMPLETE |
| HierMamba_Direct_A | B_joint | mid | 0.0126682583 | 0.016048085 | -0.000664561071 | 12 | 7 | 3600 | COMPLETE |
| HierMamba_Direct_A | B_joint | near | 0.00248682487 | 0.00283975184 | -0.00247163137 | 12 | 7 | 1200 | COMPLETE |
| HierMamba_Direct_A | all | far | 0.0626960787 | 0.0721907614 | 0.0591257506 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Direct_A | all | full | 0.0249748039 | 0.0419911398 | 0.0207778154 | 20 | 15 | 10343 | COMPLETE |
| HierMamba_Direct_A | all | mid | 0.0262114658 | 0.0369637653 | 0.0201491046 | 20 | 15 | 5781 | COMPLETE |
| HierMamba_Direct_A | all | near | 0.00225745858 | 0.00261475695 | -0.0010636096 | 20 | 15 | 2000 | COMPLETE |
| HierMamba_Flow_A | B_joint | far | 0.0638496469 | 0.0736142043 | 0.0608685018 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Flow_A | B_joint | full | 0.0218609278 | 0.0378530502 | 0.0143597531 | 12 | 7 | 7362 | COMPLETE |
| HierMamba_Flow_A | B_joint | mid | 0.012112594 | 0.0154641726 | 0.000117996108 | 12 | 7 | 3600 | COMPLETE |
| HierMamba_Flow_A | B_joint | near | 0.00234778987 | 0.00268799279 | -0.00227072443 | 12 | 7 | 1200 | COMPLETE |
| HierMamba_Flow_A | all | far | 0.0638496469 | 0.0736142043 | 0.0608685018 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Flow_A | all | full | 0.0256512337 | 0.0427340528 | 0.0214657583 | 20 | 15 | 10343 | COMPLETE |
| HierMamba_Flow_A | all | mid | 0.0269074335 | 0.0375683824 | 0.0208908109 | 20 | 15 | 5781 | COMPLETE |
| HierMamba_Flow_A | all | near | 0.00238453383 | 0.00276745024 | -0.000863372372 | 20 | 15 | 2000 | COMPLETE |
| Ridge_RAW_A | B_joint | far | 0.0472737804 | 0.0555536042 | 0.032135667 | 12 | 7 | 2562 | COMPLETE |
| Ridge_RAW_A | B_joint | full | 0.0201591663 | 0.0312536236 | -0.000242496266 | 12 | 7 | 7362 | COMPLETE |
| Ridge_RAW_A | B_joint | mid | 0.0161795943 | 0.0198628929 | -0.0106072136 | 12 | 7 | 3600 | COMPLETE |
| Ridge_RAW_A | B_joint | near | 0.00233820995 | 0.00270163858 | -0.000567302386 | 12 | 7 | 1200 | COMPLETE |
| Ridge_RAW_A | all | far | 0.0472737804 | 0.0555536042 | 0.032135667 | 12 | 7 | 2562 | COMPLETE |
| Ridge_RAW_A | all | full | 0.0132310038 | 0.0213789748 | 0.00409671457 | 20 | 15 | 10343 | COMPLETE |
| Ridge_RAW_A | all | mid | 0.0124825453 | 0.016909665 | 0.000766278279 | 20 | 15 | 5781 | COMPLETE |
| Ridge_RAW_A | all | near | 0.0016498318 | 0.00191296568 | -0.000275128207 | 20 | 15 | 2000 | COMPLETE |
| Ridge_S_A | B_joint | far | 0.054816053 | 0.0628316668 | 0.0395819748 | 12 | 7 | 2562 | COMPLETE |
| Ridge_S_A | B_joint | full | 0.0174158604 | 0.0308246321 | 0.00379023997 | 12 | 7 | 7362 | COMPLETE |
| Ridge_S_A | B_joint | mid | 0.0081352531 | 0.01139865 | -0.00510173891 | 12 | 7 | 3600 | COMPLETE |
| Ridge_S_A | B_joint | near | 0.000690392181 | 0.000835786117 | -9.23810234e-05 | 12 | 7 | 1200 | COMPLETE |
| Ridge_S_A | all | far | 0.054816053 | 0.0628316668 | 0.0395819748 | 12 | 7 | 2562 | COMPLETE |
| Ridge_S_A | all | full | 0.0105289483 | 0.0192679651 | 0.00275632005 | 20 | 15 | 10343 | COMPLETE |
| Ridge_S_A | all | mid | 0.00731354057 | 0.0110832273 | -0.000657678676 | 20 | 15 | 5781 | COMPLETE |
| Ridge_S_A | all | near | 0.000679571085 | 0.000822232539 | -0.000402127745 | 20 | 15 | 2000 | COMPLETE |


| 对照(candidate−baseline) | 队列 | 窗口 | candidate MAE | baseline MAE | 收益 | 相对收益 | 改善电池比例 | 改善协议比例 | 电池 | 组 | 点 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HierMamba_Flow_A - Ridge_RAW_A | all | full | 0.0256512337 | 0.0132310038 | -0.0124202299 | -0.938721669 | 0.2 | 0.2 | 20 | 15 | 10343 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | near | 0.00238453383 | 0.0016498318 | -0.000734702036 | -0.445319358 | 0.3 | 0.266666667 | 20 | 15 | 2000 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | mid | 0.0269074335 | 0.0124825453 | -0.0144248882 | -1.15560472 | 0.3 | 0.266666667 | 20 | 15 | 5781 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | far | 0.0638496469 | 0.0472737804 | -0.0165758665 | -0.350635518 | 0 | 0 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | full | 0.0218609278 | 0.0201591663 | -0.00170176147 | -0.0844162621 | 0.333333333 | 0.428571429 | 12 | 7 | 7362 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | near | 0.00234778987 | 0.00233820995 | -9.57992777e-06 | -0.00409712044 | 0.333333333 | 0.285714286 | 12 | 7 | 1200 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | mid | 0.012112594 | 0.0161795943 | 0.00406700027 | 0.251366023 | 0.5 | 0.571428571 | 12 | 7 | 3600 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | far | 0.0638496469 | 0.0472737804 | -0.0165758665 | -0.350635518 | 0 | 0 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | all | full | 0.0249748039 | 0.0132310038 | -0.0117438001 | -0.887597066 | 0.2 | 0.266666667 | 20 | 15 | 10343 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | all | near | 0.00225745858 | 0.0016498318 | -0.000607626782 | -0.3682962 | 0.2 | 0.2 | 20 | 15 | 2000 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | all | mid | 0.0262114658 | 0.0124825453 | -0.0137289205 | -1.09984944 | 0.2 | 0.266666667 | 20 | 15 | 5781 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | all | far | 0.0626960787 | 0.0472737804 | -0.0154222983 | -0.326233658 | 0 | 0 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | B_joint | full | 0.0215302317 | 0.0201591663 | -0.00137106536 | -0.0680120071 | 0.333333333 | 0.571428571 | 12 | 7 | 7362 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | B_joint | near | 0.00248682487 | 0.00233820995 | -0.000148614922 | -0.063559272 | 0.25 | 0.285714286 | 12 | 7 | 1200 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | B_joint | mid | 0.0126682583 | 0.0161795943 | 0.00351133591 | 0.217022495 | 0.333333333 | 0.571428571 | 12 | 7 | 3600 | COMPLETE |
| HierMamba_Direct_A - Ridge_RAW_A | B_joint | far | 0.0626960787 | 0.0472737804 | -0.0154222983 | -0.326233658 | 0 | 0 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | all | full | 0.0256512337 | 0.0249748039 | -0.000676429817 | -0.0270844896 | 0.25 | 0.333333333 | 20 | 15 | 10343 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | all | near | 0.00238453383 | 0.00225745858 | -0.000127075255 | -0.0562912896 | 0.2 | 0.2 | 20 | 15 | 2000 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | all | mid | 0.0269074335 | 0.0262114658 | -0.000695967758 | -0.0265520351 | 0.35 | 0.4 | 20 | 15 | 5781 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | all | far | 0.0638496469 | 0.0626960787 | -0.0011535682 | -0.0183993675 | 0.583333333 | 0.571428571 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | B_joint | full | 0.0218609278 | 0.0215302317 | -0.000330696105 | -0.0153596166 | 0.25 | 0.428571429 | 12 | 7 | 7362 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | B_joint | near | 0.00234778987 | 0.00248682487 | 0.000139034994 | 0.0559086392 | 0.25 | 0.285714286 | 12 | 7 | 1200 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | B_joint | mid | 0.012112594 | 0.0126682583 | 0.000555664355 | 0.0438627268 | 0.416666667 | 0.571428571 | 12 | 7 | 3600 | COMPLETE |
| HierMamba_Flow_A - HierMamba_Direct_A | B_joint | far | 0.0638496469 | 0.0626960787 | -0.0011535682 | -0.0183993675 | 0.583333333 | 0.571428571 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | full | 0.0256512337 | 0.0105289483 | -0.0151222854 | -1.43625792 | 0.1 | 0.0666666667 | 20 | 15 | 10343 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | near | 0.00238453383 | 0.000679571085 | -0.00170496275 | -2.50888065 | 0.1 | 0.0666666667 | 20 | 15 | 2000 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | mid | 0.0269074335 | 0.00731354057 | -0.0195938929 | -2.67912549 | 0.05 | 0.0666666667 | 20 | 15 | 5781 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | far | 0.0638496469 | 0.054816053 | -0.00903359386 | -0.164798328 | 0.25 | 0.142857143 | 12 | 7 | 2562 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | full | 0.0218609278 | 0.0174158604 | -0.00444506736 | -0.255230994 | 0.166666667 | 0.142857143 | 12 | 7 | 7362 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | near | 0.00234778987 | 0.000690392181 | -0.00165739769 | -2.40066116 | 0.0833333333 | 0 | 12 | 7 | 1200 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | mid | 0.012112594 | 0.0081352531 | -0.0039773409 | -0.488901925 | 0.0833333333 | 0.142857143 | 12 | 7 | 3600 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | far | 0.0638496469 | 0.054816053 | -0.00903359386 | -0.164798328 | 0.25 | 0.142857143 | 12 | 7 | 2562 | COMPLETE |


gain_abs=baseline MAE−candidate MAE，正为改善。电池改善比例先对同电池的配对 seed 风险求平均再判方向，另存每 seed 比例。各 G、seed、source、组支持与预测范围均保存在 CSV；不能用改善最多的域、距离或电池比例替代主表。

| 对照 | G | 全轨迹绝对收益 | 电池 | 点 |
| --- | --- | --- | --- | --- |
| HierMamba_Flow_A - Ridge_RAW_A | MG1 | -0.0270129299 | 1 | 386 |
| HierMamba_Flow_A - Ridge_RAW_A | MG1 | -0.0242391647 | 1 | 388 |
| HierMamba_Flow_A - Ridge_RAW_A | MG1 | -0.0237600383 | 1 | 376 |
| HierMamba_Flow_A - Ridge_RAW_A | MG1 | -0.0236409229 | 1 | 393 |
| HierMamba_Flow_A - Ridge_RAW_A | MG1 | -0.0132821417 | 1 | 328 |
| HierMamba_Flow_A - Ridge_RAW_A | MG1 | -0.0134156575 | 1 | 355 |
| HierMamba_Flow_A - Ridge_RAW_A | MG2 | -0.0179035688 | 1 | 401 |
| HierMamba_Flow_A - Ridge_RAW_A | MG2 | -0.0206338166 | 1 | 391 |
| HierMamba_Flow_A - Ridge_RAW_A | MG2 | -0.017098948 | 1 | 364 |
| HierMamba_Flow_A - Ridge_RAW_A | MG2 | -0.0053146969 | 2 | 1667 |
| HierMamba_Flow_A - Ridge_RAW_A | MG2 | -0.0103803082 | 2 | 1038 |
| HierMamba_Flow_A - Ridge_RAW_A | MG2 | -3.16640091e-05 | 2 | 1148 |
| HierMamba_Direct_A - Ridge_RAW_A | MG1 | -0.0251536692 | 1 | 386 |
| HierMamba_Direct_A - Ridge_RAW_A | MG1 | -0.0224014486 | 1 | 388 |
| HierMamba_Direct_A - Ridge_RAW_A | MG1 | -0.0219628771 | 1 | 376 |
| HierMamba_Direct_A - Ridge_RAW_A | MG1 | -0.0217813596 | 1 | 393 |
| HierMamba_Direct_A - Ridge_RAW_A | MG1 | -0.0117771416 | 1 | 328 |
| HierMamba_Direct_A - Ridge_RAW_A | MG1 | -0.0123668888 | 1 | 355 |
| HierMamba_Direct_A - Ridge_RAW_A | MG2 | -0.0183525261 | 1 | 401 |
| HierMamba_Direct_A - Ridge_RAW_A | MG2 | -0.0208606306 | 1 | 391 |
| HierMamba_Direct_A - Ridge_RAW_A | MG2 | -0.0172960664 | 1 | 364 |
| HierMamba_Direct_A - Ridge_RAW_A | MG2 | -0.00475431782 | 2 | 1667 |
| HierMamba_Direct_A - Ridge_RAW_A | MG2 | -0.0103338833 | 2 | 1038 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG1 | -0.00185926066 | 1 | 386 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG1 | -0.00183771606 | 1 | 388 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG1 | -0.00179716124 | 1 | 376 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG1 | -0.00185956331 | 1 | 393 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG1 | -0.00150500007 | 1 | 328 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG1 | -0.00104876865 | 1 | 355 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG1 | -0.00139733224 | 3 | 1896 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG2 | -0.000560379083 | 2 | 1667 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG2 | -4.64249148e-05 | 2 | 1038 |
| HierMamba_Flow_A - HierMamba_Direct_A | MG2 | -9.51772938e-05 | 2 | 1148 |
| HierMamba_Flow_A - Ridge_S_A | MG1 | -0.0234493916 | 1 | 386 |
| HierMamba_Flow_A - Ridge_S_A | MG1 | -0.0316587732 | 1 | 388 |
| HierMamba_Flow_A - Ridge_S_A | MG1 | -0.0319592246 | 1 | 376 |
| HierMamba_Flow_A - Ridge_S_A | MG1 | -0.00523701525 | 1 | 778 |
| HierMamba_Flow_A - Ridge_S_A | MG1 | -0.030450255 | 1 | 393 |
| HierMamba_Flow_A - Ridge_S_A | MG1 | -0.0148258981 | 1 | 328 |
| HierMamba_Flow_A - Ridge_S_A | MG1 | -0.0161005662 | 1 | 355 |
| HierMamba_Flow_A - Ridge_S_A | MG2 | -0.0248881881 | 1 | 401 |
| HierMamba_Flow_A - Ridge_S_A | MG2 | -0.0192139938 | 1 | 391 |
| HierMamba_Flow_A - Ridge_S_A | MG2 | -0.00198940802 | 1 | 434 |
| HierMamba_Flow_A - Ridge_S_A | MG2 | -0.0170414408 | 1 | 364 |
| HierMamba_Flow_A - Ridge_S_A | MG2 | -0.00530270356 | 2 | 1667 |
| HierMamba_Flow_A - Ridge_S_A | MG2 | -0.0074946891 | 2 | 1038 |
| HierMamba_Flow_A - Ridge_S_A | MG2 | -0.00649459559 | 2 | 1148 |


上表保留所有未改善协议组的数值，组身份在 PAIRED_PROTOCOL_GROUPS.csv 中以稳定哈希提供；逐电池原始身份与风险仅保存在本地私人归档。开发域与重叠训练集产生的历史暴露仍存在，两种子不构成独立泛化证明。

## 预登记门槛与结构归因


主资源门槛为 Flow 对同预算 Ridge_RAW：总体相对 MAE收益≥2%、绝对收益≥0.0005、两G方向均正、两seed总体方向均正、near恶化≤5%。匹配机制门槛为同 encoder 的 Flow 对 Direct 在每个G和每个seed方向严格为正。A优先，否则B；两个门槛同时满足才允许 P3。GRU用于分辨普通状态流与Mamba相关收益，不新增事后硬门槛。

MATR 外部阶段在训练前已登记同时超过同预算 RAW 与 S 强基线的要求；因该来源 S 可能更强，不能只选较弱 RAW 比较。这是内部协议留出复验，不能替代未使用来源的外部部署验证。

| 预算 | 比较 | 门槛 | 通过 | 值/证据 |
| --- | --- | --- | --- | --- |
| A | RAW | each_seed_overall_direction_positive | 否 | {"by_seed": {"3407": {"baseline_mae": 0.013231003770109202, "candidate_mae": 0.025180158480210376, "gain_abs": -0.011949154710101174, "gain_rel": -0.9031177768308165}, "42": {"baseline_mae": 0.013231003770109202, "candidate_mae": 0.02612230893581388, "gain_abs": -0.01289130516570468, "gain_rel": -0.9743255606069774}}} |
| A | RAW | each_split_direction_positive | 否 | {"by_split": {"MG1": {"baseline_mae": 0.013781717091967039, "candidate_mae": 0.028723586133463187, "gain_abs": -0.014941869041496149, "gain_rel": -1.084180508262307}, "MG2": {"baseline_mae": 0.012680290448251365, "candidate_mae": 0.022578881282561074, "gain_abs": -0.009898590834309709, "gain_rel": -0.7806280837734866}}} |
| A | RAW | full_absolute_gain_at_least_0_0005 | 否 | {"threshold": 0.0005, "value": -0.012420229937902929} |
| A | RAW | full_relative_gain_at_least_2_percent | 否 | {"threshold": 0.02, "value": -0.9387216687188971} |
| A | RAW | near_degradation_at_most_5_percent | 否 | {"maximum": 0.05, "value": 0.44531935808393114} |
| A | S | each_seed_overall_direction_positive | 否 | {"by_seed": {"3407": {"baseline_mae": 0.010528948328651136, "candidate_mae": 0.025180158480210376, "gain_abs": -0.01465121015155924, "gain_rel": -1.39151695822181}, "42": {"baseline_mae": 0.010528948328651136, "candidate_mae": 0.02612230893581388, "gain_abs": -0.015593360607162746, "gain_rel": -1.4809988728627765}}} |
| A | S | each_split_direction_positive | 否 | {"by_split": {"MG1": {"baseline_mae": 0.010254018083145246, "candidate_mae": 0.028723586133463187, "gain_abs": -0.018469568050317943, "gain_rel": -1.8012029918961012}, "MG2": {"baseline_mae": 0.010803878574157025, "candidate_mae": 0.022578881282561074, "gain_abs": -0.011775002708404049, "gain_rel": -1.0898866205854962}}} |
| A | S | full_absolute_gain_at_least_0_0005 | 否 | {"threshold": 0.0005, "value": -0.015122285379360995} |
| A | S | full_relative_gain_at_least_2_percent | 否 | {"threshold": 0.02, "value": -1.4362579155422934} |
| A | S | near_degradation_at_most_5_percent | 否 | {"maximum": 0.05, "value": 2.5088806515201805} |


| 预算 | 匹配Direct收益 | 按G | 按seed | 机制门槛 |
| --- | --- | --- | --- | --- |
| A | -0.000676429817 | {"MG1": {"baseline_mae": 0.02732499488185429, "candidate_mae": 0.028723586133463187, "gain_abs": -0.001398591251608898, "gain_rel": -0.05118358695604589}, "MG2": {"baseline_mae": 0.022624612899455575, "candidate_mae": 0.022578881282561074, "gain_abs": 4.5731616894501004e-05, "gain_rel": 0.0020213215181949682}} | {"3407": {"baseline_mae": 0.02486570011827704, "candidate_mae": 0.025180158480210376, "gain_abs": -0.00031445836193333757, "gain_rel": -0.012646270180914842}, "42": {"baseline_mae": 0.025083907663032826, "candidate_mae": 0.02612230893581388, "gain_abs": -0.001038401272781056, "gain_rel": -0.041397109522588064}} | 否 |


没有可核验记录；不视为完成。


| 预算 | Direct对RAW收益 | Direct资源5项描述 | 是否P3门槛 |
| --- | --- | --- | --- |
| A | -0.0117438001 | 否 | 否 |


Direct 对同信息 Ridge 的正证据单独保留。即使 Direct 有增益而 Flow 机制门槛失败，也只说明本轮 latent-flow 方案不晋级，不能关闭全部 Mamba 表征方向。

Head收益交互=(Mamba_Direct−Mamba_Flow)−(GRU_Direct−GRU_Flow)。相同 encoder 内 Direct/Flow 的注册结构、参数数量及初值相同，但各自联合训练后权重不同；该交互是匹配预测归因，不能称纯容量因果或物理机制证明。

2000次 bootstrap(seed20261029)先平均同协议组的配对seed风险，再在source×G内重采样同一协议组；CI只描述有限组支持下的不确定性，不将seed视为独立电池，不增加CI排零或多数电池改善的晋级门槛，也不包含训练和选模不确定性。

## 实现代价、梯度与复算身份


| G | 模型 | seed | 注册参数 | 有梯度张量参数 | 非零梯度张量参数 | 训练秒 | 训练峰VRAM字节 | 总峰VRAM字节 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MG1 | HierMamba_Direct_A | 42 | 134632 | 134632 | 134632 | 52.828 | 878371328 | 878371328 |
| MG1 | HierMamba_Direct_A | 3407 | 134632 | 134632 | 134632 | 60.281 | 878371328 | 878371328 |
| MG1 | HierMamba_Flow_A | 42 | 134632 | 134632 | 134632 | 43.171 | 878371328 | 878371328 |
| MG1 | HierMamba_Flow_A | 3407 | 134632 | 134632 | 134632 | 36.953 | 878371328 | 878371328 |
| MG2 | HierMamba_Direct_A | 42 | 134632 | 134632 | 134632 | 58.969 | 878371328 | 878371328 |
| MG2 | HierMamba_Direct_A | 3407 | 134632 | 134632 | 134632 | 74.453 | 878371328 | 878371328 |
| MG2 | HierMamba_Flow_A | 42 | 134632 | 134632 | 134632 | 48.938 | 878371328 | 878371328 |
| MG2 | HierMamba_Flow_A | 3407 | 134632 | 134632 | 134632 | 43.39 | 878371328 | 878371328 |


梯度计数以完整 parameter tensor 计，不是逐元素有效容量。A 的 metadata 输入列可能不活跃；零初始化输出投影造成首次上游梯度为零是预期行为，后续实际路径及计数由合成验收和正式receipt核对。初值、encoder/head与选中权重 SHA256保存在执行记录，不以“同参数量”取代真正相同初值核验。

| G | 模型 | seed | 初值SHA256 | encoder初值SHA256 | head初值SHA256 | 选中checkpointSHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| MG1 | HierMamba_Direct_A | 42 | 90bfd874ee0db1a0149de36fb930b028db67414fc74897a8fe049ce6def1bc4f | 5ce96afe4c3c2d84791ae9faa3c63d96ea8dfcc4d0a72b11c9344dd2cb225255 | c9608b2f6b495ffa6c74d63ff5c7b780d1cc82fda54aaf12ac8190be6a085556 | 3d07c11dd4f1dfb7bae2f656e80af7769d7ca181402ad9f27779f9d00386f589 |
| MG1 | HierMamba_Direct_A | 3407 | 98522436527c7b250d50aa681f67e4f3e43c4dd04c833dcc442830ee05460593 | 48065b005c8b5098eb703ca1955826ec8f2c36b20390970457057a89f5a852a4 | be6274d7125736db6cd7b72a1dbf0f2d27a09f80c0e90da71d6e7ea4de262b39 | 89a2fa47a6a3d7cdbcd2171cd53619bc1468c7e1281f0de3ecfe568a132dd632 |
| MG1 | HierMamba_Flow_A | 42 | 90bfd874ee0db1a0149de36fb930b028db67414fc74897a8fe049ce6def1bc4f | 5ce96afe4c3c2d84791ae9faa3c63d96ea8dfcc4d0a72b11c9344dd2cb225255 | c9608b2f6b495ffa6c74d63ff5c7b780d1cc82fda54aaf12ac8190be6a085556 | 79cb05db024277e8afd7a1abc213b9f832a3f9722b50ee1a594d90d2d3d9c6d1 |
| MG1 | HierMamba_Flow_A | 3407 | 98522436527c7b250d50aa681f67e4f3e43c4dd04c833dcc442830ee05460593 | 48065b005c8b5098eb703ca1955826ec8f2c36b20390970457057a89f5a852a4 | be6274d7125736db6cd7b72a1dbf0f2d27a09f80c0e90da71d6e7ea4de262b39 | 9a2e29b63239dd9e7e244b71d05b10699534dafd2aec0c26f00186137077a19c |
| MG2 | HierMamba_Direct_A | 42 | 90bfd874ee0db1a0149de36fb930b028db67414fc74897a8fe049ce6def1bc4f | 5ce96afe4c3c2d84791ae9faa3c63d96ea8dfcc4d0a72b11c9344dd2cb225255 | c9608b2f6b495ffa6c74d63ff5c7b780d1cc82fda54aaf12ac8190be6a085556 | d3c0e01c8437c3ca472ea94d9c3f88fb00f03913872cf2beac8d5ba803ac1fa2 |
| MG2 | HierMamba_Direct_A | 3407 | 98522436527c7b250d50aa681f67e4f3e43c4dd04c833dcc442830ee05460593 | 48065b005c8b5098eb703ca1955826ec8f2c36b20390970457057a89f5a852a4 | be6274d7125736db6cd7b72a1dbf0f2d27a09f80c0e90da71d6e7ea4de262b39 | 8c65bb2196b3d61f95e3db6749b9f516fd4ae59128d06da271353c9857839b61 |
| MG2 | HierMamba_Flow_A | 42 | 90bfd874ee0db1a0149de36fb930b028db67414fc74897a8fe049ce6def1bc4f | 5ce96afe4c3c2d84791ae9faa3c63d96ea8dfcc4d0a72b11c9344dd2cb225255 | c9608b2f6b495ffa6c74d63ff5c7b780d1cc82fda54aaf12ac8190be6a085556 | ed49e70fab366b560c7b83a0252cd1bb807cb8f9fd669a362a6832c6a9f08060 |
| MG2 | HierMamba_Flow_A | 3407 | 98522436527c7b250d50aa681f67e4f3e43c4dd04c833dcc442830ee05460593 | 48065b005c8b5098eb703ca1955826ec8f2c36b20390970457057a89f5a852a4 | be6274d7125736db6cd7b72a1dbf0f2d27a09f80c0e90da71d6e7ea4de262b39 | a339209b2d55d1fb6332e57d2626ba3c287a204c93245b52a097eea1e5561edf |


当前 Mamba2 scan 是为可核验性实现的纯 PyTorch dense SSD，序列项计算为O(L²)，没有使用 fused linear-time 官方训练内核。不能据此声称线性时间、部署加速或FLOPs优势；训练实际峰显存与耗时按上表报告。

合成剖析/FLOPs口径：{"actual_optimizer_updates": 0, "analytical_count_definition": {"front": "B*100*2*15*40*d + B*100*(2*d+4+m)*d", "gru": "seqs*L*6*d^2", "head": "B*((d+m)*d+d*2*d)+(B*Q+B)*((3*d+2+m)*128+128)", "mamba": "seqs*L*(d*(2*inner+2*N+H)+inner*d)+seqs*(L+3)*(inner+2*N)*4+seqs*L^2*N+seqs*H*L^2*P"}, "cuda_device": "NVIDIA GeForce RTX 4060 Laptop GPU", "cumulative_actual_synthetic_optimizer_updates": 4, "identity": {"batch": 32, "dtype": "CUDA_BF16_training_FP32_SSD_and_flow", "measurement": "synthetic_only", "numeric_policy": {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"}, "source_sha256": "1ac751e937580af39ba610d7283a1832005b3e204d2a997231dc49546633b158"}, "previous_profile_identity": {"batch": 32, "dtype": "CUDA_BF16_training_FP32_SSD_and_flow", "measurement": "synthetic_only", "source_sha256": "1ac751e937580af39ba610d7283a1832005b3e204d2a997231dc49546633b158"}, "profile_refresh_reason": "prelock source-only numerical parity check required TF32-off policy; no validation/test outcome tuning", "profiles": [{"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 1295482880, "analytical_linear_conv_kernel_MACs_batch32": 647741440, "architecture": "FlatMamba", "batch32_forward_backward_ms_median": 36.67269996367395, "batch32_forward_backward_ms_samples": [57.351799914613366, 57.230700040236115, 34.85019993968308, 24.504899978637695, 36.67269996367395], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 1318894722, "head": "Direct", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 190543872, "registered_parameters": 106160}, {"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 7067770880, "analytical_linear_conv_kernel_MACs_batch32": 3533885440, "architecture": "HierMamba", "batch32_forward_backward_ms_median": 73.17580003291368, "batch32_forward_backward_ms_samples": [80.32949990592897, 70.62210002914071, 73.17580003291368, 71.52720005251467, 80.2933000959456], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 7036750722, "head": "Direct", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 890165760, "registered_parameters": 134376}, {"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 7067770880, "analytical_linear_conv_kernel_MACs_batch32": 3533885440, "architecture": "HierMamba", "batch32_forward_backward_ms_median": 78.7425001617521, "batch32_forward_backward_ms_samples": [76.8860001116991, 78.872200101614, 77.73310015909374, 78.87289999052882, 78.7425001617521], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 7037537410, "head": "Flow", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 890165760, "registered_parameters": 134376}, {"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 5788549120, "analytical_linear_conv_kernel_MACs_batch32": 2894274560, "architecture": "HierGRU", "batch32_forward_backward_ms_median": 25.932899909093976, "batch32_forward_backward_ms_samples": [37.3409001622349, 24.475200101733208, 25.397100020200014, 26.708600111305714, 25.932899909093976], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 783233922, "head": "Direct", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 536081408, "registered_parameters": 124992}, {"FLOPs_limitation": "PyTorch profiler reported multiply-add FLOPs; elementwise ops, softmax-like reductions, convolution1d and cuDNN GRU may be uncounted; not a fused Mamba complexity claim", "analytical_FLOPs_limit": "2 FLOPs per MAC; linear/depthwise_conv/dense_SSD/GRU_gates included; nonlinear/elementwise/reductions/flow_exp not counted.", "analytical_linear_conv_kernel_FLOPs_batch32": 5788549120, "analytical_linear_conv_kernel_MACs_batch32": 2894274560, "architecture": "HierGRU", "batch32_forward_backward_ms_median": 22.97680010087788, "batch32_forward_backward_ms_samples": [23.64319982007146, 22.53980003297329, 22.032400127500296, 24.568600114434958, 22.97680010087788], "finite_queries": true, "forced_nonzero_readout_only_for_gradient_timing": true, "forward_profiler_covered_FLOPs_batch32": 784020610, "head": "Flow", "optimizer_updates_in_this_timing": 0, "peak_allocated_bytes": 536081408, "registered_parameters": 124992}], "real_data_or_targets_used": false, "torch": "2.4.1+cu121", "zero_start_gradient_check_note": "Inherited from earlier four synthetic optimizer updates, before explicit final TF32-off policy. This final-policy timing uses no optimizer and is not an additional learning check.", "zero_start_then_learning_gradients": [{"frontend_abs_gradient": 0.0, "head_context_abs_gradient": 0.0, "step": 1}, {"frontend_abs_gradient": 0.18244689446873963, "head_context_abs_gradient": 0.11368365539237857, "step": 2}]}

## 结论强度、局限与停止


**P3状态：**EXTERNAL_REVALIDATION_TERMINAL；选中预算=None。 P3执行回执：{"budget": "A", "status": "COMPLETE"}

按预登记外部范围报告所有正负结果；必须同时对照 RAW 与较强 S 基线，不继续追加模型。

可以写：当前冻结数据与信息预算下的强基线对照、全矩阵正负结果、Head与encoder匹配比较、每G/seed及近远端代价、执行及复算证据。只有门槛通过才能将受控预测结构列为后续研究候选。

不能写：普通Mamba/稳定潜在流就是新机制；潜变量识别LLI/LAM或电化学因果；latent稳定等于SOH稳定/单调；Query一致性只属于Flow；本轮已经解决未知未来工况、跨来源零样本泛化、实际部署或达到CCF等级。B正结果也不能弥补缺失的GRU_B。

优势：信息预算明确、合法前缀与训练域统计、强同信息线性/核基线、Direct/Flow同初值匹配、统一封存后评分、完整恢复及失败保留。风险：两seed、组数有限、开发暴露、source内部留组而非零样本迁移、有限800更新预算、固定摘要/encoder归纳偏置，以及未观测未来控制的不可识别性。执行可靠性的置信度由哈希/测试/独立复算确定；新颖性、物理解释与真实部署可迁移性置信度低。

本轮遵循已冻结的条件阶段与停止规则，不追加网络、seed、校准、损失、数据清洗或outer评估。无门槛时停止神经扩展；有门槛也仅执行精确批准的8单元P3，然后停止。全部权重、逐电池预测/标签/mask、scaler、训练历史、哈希及复算本地留存；公开仅代码、配置、匿名聚合报告及脱敏运行身份。
