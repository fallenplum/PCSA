# 统一评分与轨迹图说明

状态为 `FINAL_COMPLETE_CANDIDATE_POOL`。本轮独立复算390个正式评价单元，固定576块电池、10个LODO域及三个种子。

公开图展示SR-111与按预定目标域MAPE排序选出的五个完整baseline，分别为Mamba3-Direct、Mamba3-Flow、TimeMixerPP-VIQ、Vanilla-Mamba2-Flow、BatteryMFormer-VIQ。全候选排序表同时保留。该展示选择使用已有曝光目标结果。

主要风险先对同电池三个种子风险取均值，再对域内电池取均值，最后十域等权。MAE及RMSE保持真实SOH单位。六窗口可能相互重叠，远端窗口的可评分电池数同时报告。

次要范围诊断使用预先封存的source-train K100最大有监督query边界。范围内与范围外保持各自原合法目标标签支持。此边界只描述训练监督覆盖。

anchor与变化量分解使用独立保存的learned_anchor、anchor_label_encoded及anchor_capacity_state，合法anchor状态为1。query101不会代替anchor100。MSE交叉项用于记录两类误差的补偿。

私有轨迹固定按电池标识哈希选取每域前三块、UL_PUR两块，共29块，并附全576块图册。曲线为三种子预测均值，阴影为三种子最小至最大范围。真值缺口保持断开，坐标为provided-record。

公开域级轨迹逐坐标使用全部比较模型共同的合法标签支持。n(h)随标签支持变化，曲线均值发布条件为n(h)≥2；完整n(h)仍覆盖单电池尾段。阴影为三个种子的域均值预测范围。元信息与域风险并列表采用描述性解释。

公开文件只含域级聚合和身份哈希。逐电池标签、预测、误差及真实标识均留私有归档。
