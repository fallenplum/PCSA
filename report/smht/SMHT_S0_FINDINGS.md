# SMHT S0 结果解读

**完整执行，H_FULL 主候选不晋级。** 以下数值从已冻结 CSV 计算，不增加模型、选模或门槛。

H_FULL 相对 F_DENSE 的平均增益为 -0.001817pp，低于0.03pp门槛；只有2/4个域及1/2个seed宏均值为正。配对条件区间 [-0.196396, 0.175185]pp 跨零。

相对原 F_QUERY 的平均增益为 -0.013133pp；相对 H0 为 -0.020563pp。超过宽 MLP 并不足以抵消未超过同容量强基线的事实。F_DENSE 相对 F_QUERY 为 -0.011316pp，本轮没有证明 dense 监督单独带来稳定总体收益。

逐电池在两seed平均后，H_FULL 相对 dense 有218/415个电池改善；总体仍无增益。这是分布描述，不是成功比例门槛或统计显著性。四个域增益和完整分段保存在 S0_DOMAIN_GAINS.csv、S0_HORIZON_SEGMENTS.csv。

低支持细节对角能量相对 H0 降低 79.8%（计算式1−H_FULL/H0），恢复变化与曲率代理的平均MSE也较低，但整体MAPE更差。因此能确认输出约束改变了数值行为，不能确认其提升预测准确度。S0没有把delta与support分离，也没有uniform/permuted/F_EQ；不能把变化单独归因于正确支持位置。没有标注真实拐点，本轮不能证明真实拐点被保留或被损害。

H0 相对 dense 的微小均值优势仅涉及完整同函数空间的坐标、AdamW与weight decay效应；域/seed一致性不足，不能据此宣称新表达能力或稳定通用收益。

八个 H_FULL 均按原patience正常停止，训练轨迹完整，未发现工程性提前终止。仅F_QUERY与F_DENSE在outer_ISU_ILCC/inner_MATR/seed42达到300轮上限，选中轮分别282与275。不能由本轮轨迹证明全局训练最优，也不延长预算补救负结果。

优势是同信息、同容量/预算对照和独立选中状态重放完整；风险是四域历史开发暴露、两个优化seed、非随机删失和未运行的必要机制控制。对本轮STOP判定的置信度高，对跨域普适性及单项机制归因尚无充分证据。

S1、seed3407、outer/Na/Zn保持未运行；保留全部负结果、selected/budget40/resume本地权重与身份，不据此自动生成后续训练矩阵。详细验收见 S0_DELIVERY_VERIFICATION.json，I/O恢复和指标单位见 EXECUTION_NOTES.md。
