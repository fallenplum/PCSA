# 最终研究决定


**NO_CONSISTENT_EXTRA_MODEL_GAIN_IN_CURRENT_KERNEL_SCOPE。**

保留全部来源与信息预算的结果，关闭本轮核扩展；不能据此宣称 VIQ 无信息、任务不可做或所有非线性无效。

| 来源 | 范围 | K-FULL MAE | L-FULL MAE | 绝对收益 | 相对收益 | 全部资源门槛通过 |
| --- | --- | --- | --- | --- | --- | --- |
| ISU_ILCC | TWO_SPLIT_INTERNAL_PROTOCOL_HOLDOUT | 0.02292957035 | 0.02135403785 | -0.001575532502 | -0.07378147934 | 否 |
| MATR | TWO_SPLIT_INTERNAL_PROTOCOL_HOLDOUT | 0.01252760219 | 0.01304556189 | 0.0005179597047 | 0.03970390152 | 否 |


| 网格单元 | 成功 | 失败 | val候选总数 | 复用线性候选 | 新增核候选 | 新增神经训练 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 8 | 0 | 216 | 36 | 180 | 0 |


ISU 和 MATR 分别独立训练和选模；没有将两个来源平均掩盖反例，也没有跨来源零样本迁移。MATR 的 RAW 线性增量与 K 的非线性主比较分开解释，不能互相代替。

本次两份 MATR 划分存在合法的跨 MG 角色重叠：MG1 的 10 块 test 电池全部属于 MG2 train；MG2 的 10 块 test 中，8 块属于 MG1 train，2 块属于 MG1 val。每个模型内部仍按物理身份和策略隔离，但 test-role 数值解码屏障仅约束 test 入口，不能表述为这些电池的未来数据在所有模型中全局从未被读取。全部来源选模后统一 test 评分的顺序保持不变；这不构成新的盲测。

近远端、B_joint、选 eta/alpha、逐组反例和 2000 次条件 bootstrap 见 [MAIN_REPORT.md](MAIN_REPORT.md)。完整输入边界见 [LITERATURE_POSITIONING.md](LITERATURE_POSITIONING.md)，MATR 资格与划分见 [MATR_SCOPE_AND_SPLITS.md](MATR_SCOPE_AND_SPLITS.md)。

既有开发曝光未消除；普通混合核、Ridge 与恒零守卫均不是论文创新。按本任务停止，不依据 test 再加候选、改分组或增加预算。
