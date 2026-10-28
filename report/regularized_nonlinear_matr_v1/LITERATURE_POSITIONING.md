# 文献定位与本轮信息边界

训练前定向核查；只用于界定合同与已有方法，不构成论文完整复现。没有将下述论文报告的百分数与本轮 native MAE 排名。访问日期为 2026-10-29；论文与代码采用作者／官方来源，未据文献增加核、带宽、平滑或监督候选。

| 来源 | 输入与未来坐标／目标 | 划分与关键观测条件 | 与当前合同的实质差别 |
| --- | --- | --- | --- |
| scikit-learn 官方 KernelRidge | 核空间平方损失加 L2 正则；非线性核对应原输入的非线性函数，固定核与正则可解线性方程。 | 是通用算法文档，没有电池信息预算或本轮分组协议。 | 本轮线性加固定尺度 RBF 是标准核基线，不是新算法；逐 query 缺失支持、子集截距中心化、own anchor 及验证规则由本任务显式实现，不把通用 API 默认参数当成本合同。 |
| Richardson, Osborne & Howey, 2017 | 已观测容量对循环／时间，外推未来容量及 EOL；含显式均值函数和多输出 GP。 | 以观察截止点前的本电池数据拟合；多输出例还使用参考电池完整容量历史。容量测量可由周期性低倍率测试获得，未把原始 VIQ 曲线作为本模型输入。 | 属于容量历史函数外推及跨电池 GP；不是固定前 100 条记录的 S/F/M 共享监督映射，也不是当前 protocol-group 留出；不能将核、指数均值或跨电池相关本身称作创新。 |
| Li et al., CRPS 2024, 101891 | 初始与早期周次 RPT 的 Q–V／增量容量等特征，含 DoD 等工况信息；预测寿命标量（周），非 128 个未来记录查询。 | 周期性低倍率完整 RPT；按工况组划分，高 DoD 训练／测试、低 DoD 留出；层级模型区分工况层与电池层。论文使用实际测量 DoD，不等同本轮两列规定倍率。 | 早期窗口按周／RPT，不是 supplied-record 前 100 条；不要求输入完整未来 Ah-throughput 来输出寿命标量，但其 RPT、DoD 和标签合同不能视作本轮信息相同。 |
| Li et al., Applied Energy 2025, 125703；作者代码 | 早期 RPT 特征经训练侧标准化／PCA，学习三项经验衰退参数并端到端匹配曲线。主研究用 Ah-throughput 为函数坐标，并在等间隔容量节点构造监督。 | ISU-ILCC 主研究按工况组、高／低 DoD 分区；作者代码有 train-only PCA 和 10-fold CV。原研究的 RPT 与快衰退资格不同于本轮。 | 作者评估代码显式在各 test 的真实 Ah-throughput 坐标 `N_true` 上计算经验函数值；这是其监督／评估坐标合同，不能直接等价于本轮已知未来 provided-record 索引。不能据此自动判为输入泄漏，也不能把其分数当作同协议基线。 |

依据：[官方 KernelRidge 说明](https://scikit-learn.org/stable/modules/kernel_ridge.html)、[官方 API](https://scikit-learn.org/stable/modules/generated/sklearn.kernel_ridge.KernelRidge.html)；[Richardson 2017 全文](https://arxiv.org/html/1703.05687v2)（§2、§3.3、§5、附录）；[Li 2024 出版社全文](https://www.cell.com/cell-reports-physical-science/fulltext/S2666-3864(24)00127-9)及[作者预印本](https://arxiv.org/abs/2307.08382)；[Li 2025 DOI](https://doi.org/10.1016/j.apenergy.2025.125703)、[作者托管论文](https://wzy.ece.iastate.edu/CV/c230.pdf)、[作者仓库](https://github.com/tingkai-li/empirical_early_prediction)、[输入输出准备代码](https://github.com/tingkai-li/empirical_early_prediction/blob/main/Main_study/input_output_preparation.ipynb)、[端到端学习与评估代码](https://github.com/tingkai-li/empirical_early_prediction/blob/main/Main_study/end_to_end.ipynb)。2025 出版社跳转及 13 MB PDF 整文读取受访问工具限制；关键坐标、输入和测试函数调用由作者原代码交叉核对，未宣称逐项重现其全部实现。

## MATR 计划策略的可解释范围

原作者团队向 DOE 提交的 2019 年报告第 4 页明确 C1、C2 为第一／第二电流，Q1 为切换 SOC；两段快充到 80% SOC，随后以 1C 到 3.6 V，再恒压充电。此来源支持把合法原串的 C 倍率与百分比切换位置作为计划字段；不能据此把实际电极状态或每次实测 SOC 当作已知。[作者团队原报告](https://www.energy.gov/eere/vehicles/downloads/data-driven-prediction-battery-cycle-life-any-capacity-degradation)

本轮只用旧严格 parser 能核实的原计划字段；单段或退化两段的原串字段是否保留，由训练前统一 schema 固定。Q1 的单位缩放（百分比或除以 100 的比例）必须明确，不能由模型表现决定。原策略相同不意味着批次、温度轨迹与全部物理条件相同。来源数据已经有历史开发暴露，新 MG 留出不能抹去该事实。

## 与旧 PCSA 负结果的边界

读取独立版本 `6e78844d3cf22fcde40e55189c13c29fe533e533` 的 `report/smht/SMHT_S0_FINDINGS.md`，没有合并其实现。SMHT 的 H_FULL 相对 F_DENSE 平均增益为 -0.001817 pp，只有 2/4 域、1/2 种子方向有利；F_DENSE 相对 F_QUERY 为 -0.011316 pp。低支持细节能量虽下降 79.8%，总体 MAPE 仍更差。由此不能将普通密集监督、层级坐标或支持平滑重新命名为本轮候选，也不能把数值行为变化等同预测价值。

既有 guard 任务已经完成 4 次必要重建和 4 条旧轨迹复用，正确选模 MLP-AM 的 MAE 为 0.033807333882，弱于同信息 Ridge-A+M 的 0.021354037849；RAW 特征消融与 MATR 策略恢复是既有证据，不在本轮重复。当前核比较只检验固定表示下的一类受约束非线性，MATR 只检验第二来源内部协议留出范围。优势是信息、监督、表示与候选预算受控；风险是固定表示可能不足、样本及协议组有限、划分和文献有历史开发暴露，不能外推全部非线性方法或物理因果。

核方法及文献定位置信度高；未核实字段、未复现协议、跨来源因果与论文新颖性不作肯定结论。K 退回 eta=0 必须明确标注线性；即使 K 胜出，也只把它作为更强基线，不能据本轮比较识别此前 MLP 失败的唯一原因。
