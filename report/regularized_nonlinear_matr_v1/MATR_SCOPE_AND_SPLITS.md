# MATR 范围与固定协议留出


**状态：TWO_SPLIT_INTERNAL_PROTOCOL_HOLDOUT。** 这是第二来源内部协议留出，不是 ISU→MATR 零样本迁移。

既有 72 个非 b4 原串候选中，55 个通过未修改的严格 parser；另 17 个未知后缀原样保留并不入组，31 个 b4 不属本轮范围。55 个候选经既有前缀与 V1.1 资格后，保留 55 个物理电池、38 个规范化有效策略组。

物理续测 alias 按既有官方五项映射绑定；本次重复记录去重数=0。同策略跨 batch 整组绑定，未将 batch 输入模型。

M 固定为原计划第一倍率 C1、第二倍率 C2（单位 C-rate）与原计划 SOC 切换分数 Q1/100。严格原串定义 C1(Q1%)-C2；9 条单段原串本身均完整保留相同两倍率和 80% 切换，没有从简化有效策略反推。有效策略键删除零长度与冗余切换，分组不依赖全寿命实测曲线。[原作者2019 DOE报告第4页](https://www.energy.gov/eere/vehicles/downloads/data-driven-prediction-battery-cycle-life-any-capacity-degradation) 明确 C1/C2 为前两段电流、Q1 为切换 SOC；80%后使用公共1C充电至3.6V再恒压。原串绑定和哈希复用上一轮已恢复工件。

## 候选生成与选择


seed=20261029；固定生成 4096 个候选。每候选先对策略组数量做 multinomial(组数,[.7,.1,.2])，再随机排列全部组整体分配 train/val/test。最低 cell 数为20/6/8，组数为8/3/4。验证、测试在可比 single/two-stage 家族内，每项 M 均落入该家族 train 的逐维范围；这不表示位于联合凸包内。

目标为 cell 比例及 group 比例相对7:1:2的绝对偏差和；先选两份 test 策略互斥的可行划分，再按两份目标和最小、sorted 组键字典序打破平局；若联合不可行才选同池最优单份。全部候选、目标和选择身份在本地冻结，没有根据寿命、曲线形状或预测结果选择。

候选可行数=96，选中候选编号=[2153, 1406]。

| 划分 | train cell / group | val cell / group | test cell / group |
| --- | --- | --- | --- |
| MG1 | 39 / 27 | 6 / 3 | 10 / 8 |
| MG2 | 39 / 27 | 6 / 4 | 10 / 7 |

## 数据与评估边界


每份 MG 独立拟合前缀 RAW/SOH scaler、S/F 特征 scaler 和 M3 scaler，均仅来自其 train。特征为 S520+四段绝对 VIQ 摘要 F360+M3=883；使用新适配器，旧 ISU 的 882 维实现不改。后续 guard 从当前 FULL FP64 train 严格恒零列拟合。没有差分、输出 clipping、平滑或新模态。

复用既有 canonical supplied-cycle 前100输入、SOH100锚定、V1.1标签支持和128 query。test 特征工件不含未来 target_encoded，全部来源选模封存后才通过受控入口解码既有目标；资格只检查既有标签可用性。

优势：来源独立、按完整策略留出、物理 alias 与跨 batch 策略绑定、输入与监督规则相同。局限：55候选不是原论文全队列；单来源内部留出仍不证明跨来源迁移；batch 与未输入温度等条件可能混杂；逐维范围内不等于纯组合泛化，历史开发暴露仍保留。
