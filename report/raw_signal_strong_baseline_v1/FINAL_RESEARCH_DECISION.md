# 最终研究决定


**主比较：Summary-MLP-AM - Ridge-A+M；DOES_NOT_EXCEED_SAME_FEATURE_RIDGE。**

同特征小型 MLP 未达到超越 Ridge 的预定资源门槛。保留同信息 Ridge 为最低强基线，不自动加宽、加深或增加训练预算；利用本轮完整通道/时间对照登记具体表示问题，不能据此关闭全部跨工况研究。

| baseline MAE | candidate MAE | gain abs | gain rel | near baseline | near candidate |
| --- | --- | --- | --- | --- | --- |
| 0.021354038 | 10.070975 | -10.049621 | -470.61922 | 0.012178335 | 3.4150756 |


完整通道与时间对照、每 G/seed 反例、平方误差分解覆盖、所有资源门槛及限制见 MAIN_REPORT.md。普通 MLP 或特征消融不能作为论文创新命名；主比较不通过也不能据此关闭全部跨工况研究。

本轮为已暴露 ISU 开发队列；不声明新的盲测、跨来源泛化或已识别物理退化机制。所有后续训练本轮均未授权。
