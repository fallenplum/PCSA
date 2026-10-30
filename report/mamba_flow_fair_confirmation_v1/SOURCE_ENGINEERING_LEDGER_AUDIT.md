# Source 最终工程台账审核

**通过：12 个原注册轨迹与冻结执行身份一致。** 本审核未读取 target、RAW 或权重，未调用模型或优化器。

| 单元 | 成功更新 | 逻辑尝试 | AMP跳过 | 选中更新 | 恢复物化 | 原物理执行未知 |
|---|---:|---:|---:|---:|---:|---:|
| HUST_B0-FAIR_seed42 | 4000 | 4000 | 0 | 3000 | 60 | 0 |
| HUST_CPTransformer-VIQ-FAIR_seed42 | 3800 | 3801 | 1 | 2800 | 0 | 0 |
| HUST_BatteryMFormer-VIQ-FAIR_seed42 | 2600 | 2601 | 1 | 1600 | 0 | 0 |
| RWTH_B0-FAIR_seed42 | 4000 | 4000 | 0 | 3700 | 0 | 0 |
| RWTH_CPTransformer-VIQ-FAIR_seed42 | 3700 | 3701 | 1 | 2700 | 0 | 0 |
| RWTH_BatteryMFormer-VIQ-FAIR_seed42 | 2800 | 2801 | 1 | 1800 | 0 | 0 |
| ISU_ILCC_B0-FAIR_seed42 | 3300 | 3300 | 0 | 2300 | 0 | 0 |
| ISU_ILCC_CPTransformer-VIQ-FAIR_seed42 | 2800 | 2802 | 2 | 1800 | 24 | 1 |
| ISU_ILCC_BatteryMFormer-VIQ-FAIR_seed42 | 3300 | 3301 | 1 | 2300 | 57 | 0 |
| MATR_B0-FAIR_seed42 | 2600 | 2600 | 0 | 1600 | 0 | 0 |
| MATR_CPTransformer-VIQ-FAIR_seed42 | 3700 | 3702 | 2 | 2700 | 0 | 0 |
| MATR_BatteryMFormer-VIQ-FAIR_seed42 | 2900 | 2901 | 1 | 1900 | 0 | 0 |

合计成功更新 39500 / 上限 48000；逻辑尝试 39510，AMP 跳过 10。
恢复物化 141 步单列，未增加逻辑更新、前向或样本；其中 1 个无 COMMIT 的原尝试是否已执行物理更新不可确定。

实际执行经历三次正式中断或暂停：HUST 状态写入权限错误、ISU CP 外部 KeyboardInterrupt、ISU BMF 用户授权的资源暂停。另有一次 MATR B0 在导入 torch 时发生的 WinError 1455，此次未创建 BEGIN、未构建科学模型、未产生正式更新。

调度从串行改为用户授权的并行独享 GPU；两个已运行 worker 被接管，模型没有重启。执行资源和调度条件发生变化，不能写成全部条件未变。冻结的信息、计算图、监督、种子与成功更新预算保持原合同；不额外声称并发执行逐位等价。

HUST B0 在4000次成功更新处同时达到更新上限与 patience10；其原 stop_reason 按实现优先记为 PATIENCE10_AFTER1500，两个停止条件均保留。

已核对：原始参数哈希、12个 BEGIN、封存 receipt、逐步样本顺序与真实尾批、step/commit 哈希、有效更新预算、每100成功更新验证、1500后 patience、最早并列选模和恢复计数。

优势：计数不依赖训练进程的最终汇总，可由逐步归档独立重建。局限：本审核不重算预测、梯度或权重，不单独证明位级恢复或泛化效果；这些属于另行保存的复算证据。

旧队列的陈旧 QUEUED 文件不能证明进程存活或正常退出；原无 COMMIT 尝试的物理执行未知状态予以保留。

台账一致性的置信度：高；关于性能增益和机制的结论由统一评分报告给出。
