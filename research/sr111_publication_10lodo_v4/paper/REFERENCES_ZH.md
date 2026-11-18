# 论文引用与证据边界

| 文献 | 本稿引用依据 | 对应章节及范围 |
|---|---|---|
| Severson、Attia、Jin 等，Nature Energy，2019，DOI 10.1038/s41560-019-0356-8 | 通过公共电压坐标比较早期放电电量曲线。论文的 variance model 使用第100圈和第10圈的电量曲线差异方差。 | 引言及相关工作。预测任务是循环寿命。原研究的其他模型还使用了内阻或温度等测量。[期刊记录](https://www.nature.com/articles/s41560-019-0356-8) · [作者机构全文](https://web.mit.edu/braatzgroup/Severson_NatureEnergy_2019.pdf) |
| Ibraheem、Wu、Lyons、dos Reis，Applied Energy 352，121974，2023 | 根据前100圈的恒流放电电压构造路径签名，预测容量和内阻的演化，并考察时间下采样。 | 相关工作。恒流放电观测及论文的原结果依赖其自身测量和评分合同。[作者机构全文与元数据](https://strathprints.strath.ac.uk/86945/) |
| Li、Liu、Thelen、Mishra、Yang、Wang、Hu，Applied Energy 389，125703，2025 | 将早期特征到经验衰减参数的映射和容量曲线拟合联合优化，包含分布外评价。 | 相关工作。为结构化曲线输出提供先例。潜变量的电化学解释仍取决于观测和状态模型。[作者机构记录](https://pure.psu.edu/en/publications/coupling-a-capacity-fade-model-with-machine-learning-for-early-pr/) |
| Tan 等，BatteryLife，KDD 2025，DOI 10.1145/3711896.3737372 | 提供跨来源的电池数据整理与寿命基准。 | 数据。本稿使用PCSA已冻结的576块电池以及该队列的角色和标签，版本身份见执行锁。[论文记录](https://researchportal.hkust.edu.hk/en/publications/batterylife-a-comprehensive-dataset-and-benchmark-for-battery-lif/) · [官方代码](https://github.com/Ruifeng-Tan/BatteryLife) |
| Dao、Gu，ICML 2024，PMLR 235，10041–10071 | 结构化状态空间对偶性及Mamba-2计算方式。 | 方法。说明继承的状态空间骨干。F_phys路由依照实际普通融合实现。[会议原文](https://proceedings.mlr.press/v235/dao24a.html) |
| Lahoti 等，ICLR 2026，Mamba-3 | 通过重构递推、复值状态及SISO/MIMO实现改进序列建模。 | 基线。采用已认证的SISO算子、独立起点和直接轨迹头，固定本任务的VIQ与合法输出。[会议原文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html) · [官方代码](https://github.com/state-spaces/mamba) |
| Wang 等，ICLR 2025，TimeMixer++ | 在多尺度及多频率分辨率下混合时间序列表示。 | 基线。使用历史认证的TimeV2适配，附表披露训练和推理的FFT轴及作用范围。[会议原文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2b187165e28fdfdc0ffb34d1bfff2b0c-Abstract-Conference.html) |
