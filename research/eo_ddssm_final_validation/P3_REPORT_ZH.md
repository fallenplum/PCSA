# P3 十域 LODO 报告

## 状态

P3 尚未启动。十域 `physical_viq` binding、canonical battery ID、十个 LODO split 和 P0 bridge target archive 已审计通过，共 576 个单元。物理输入形状为 `[100,2,150,3]`，point-level mask 为 `[100,2,150]`，bridge target 的三个数组均为 `[5000]`。当前仍缺少十域 EO 版本的 R1 source role、source-train-only scaler、物理校准、静态 cache 和目标 cache。

`P3_DATA_IDENTITY_AUDIT.csv` 记录了十域 binding 的 cell 数、物理文件存在性、schema、canonical ID 对齐和 LODO split count，当前状态为 `PHYSICAL_CANONICAL_IDENTITY_READY_R1_CACHE_PENDING`。BDTF corpus 的 `cycle_curve_data` 只作为 ID/split 交叉审计，不能直接替代 EO R1 输入。十域标签合同应使用 canonical corpus 的 `soh_trajectory` 与 `trajectory_mask`，P0 bridge target 只承担 `processed_ordinal_index` 到 capacity-state 的 ordinal 映射支持，不直接替换 canonical labels 或 masks。`P3_BASELINE_COMPARABILITY.csv` 和 `P3_BASELINE_COMPARISON.csv` 仅导出已认证历史 baseline 的 seed=2024、full 窗口背景表，baseline 训练配方差异标记为 `TASK_MATCHED_TRAINING_DIFFERENT`。Route-10 两个主模型行保留 NA 并标记 `NOT_RUN_SERVER_BLOCKED`。

## 不能提前回答的项目问题

没有 P3 训练和一次性目标评价，就不能报告 Route-10 的十域等域 MAPE、MAE、RMSE、胜负域数、距离窗口、Anchor–Change 分解、超源支持外推或逐电池 Bootstrap，也不能据此决定是否补齐另外两个种子。

## 优势与风险

- 优势：十域 physical binding、canonical ID、LODO split 和历史 baseline 归档均有紧凑审计表，现有 ISU_ILCC、MATR、HUST 物理/scaler 复核可作为重建基线。
- 风险：bridge target 与 canonical corpus 存在逐 cell 的 mask/value 差异，bridge archive 只能用于 ordinal support 映射，且除既有折外没有现成 EO fold scaler。未经逐折 geometry、reference、mask、scaler 和 source-only calibration 审计，直接转换会改变信息合同并造成不可比结果。

## 启动门槛

先完成十域 EO label/mask 投影、fold scaler、R1 static cache、source-role builder 和 P3 identity/support audit，再恢复服务器 GPU SSH 并进行十折 source training，最后统一封存后开启目标评价。
