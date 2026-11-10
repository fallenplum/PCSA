# BatteryMFormer 与 IC2ML 的部署计数边界

## 已核实的静态结构

本轮比较的模型是已登记的 VIQ-only 任务适配实现。下表按导出的 selected 权重注册参数逐项计数，没有新增训练，也没有改变原训练辅助监督。

| 模型 | 完整训练包装器注册参数 | 可跳过的辅助分支参数 | 本次预测导出注册参数 |
|---|---:|---:|---:|
| BatteryMFormer-VIQ | 2,581,234 | 85,232 | 2,496,002 |
| IC2ML-VIQ | 7,415,907 | 349,282 | 7,066,625 |

BatteryMFormer 的 `base.trajectory_encoder` 含 19,568 个参数，`base.trajectory_decoder` 含 65,664 个参数。两个模块只在 `training_auxiliary()` 读取 source 标签后使用。预测前向由输入编码、查询解码、可学习记忆、门控融合和轨迹预测头生成 query 与 anchor，仍然保留记忆相关模块。

IC2ML 的 `base.soh_predictor` 含 33,281 个参数，`base.intraintercycle_embedding` 含 52,576 个参数，`base.cnn_projection` 含 33,024 个参数，`base.cross_attention` 含 197,376 个参数，`base.RUL_predictor` 含 33,025 个参数。原包装器在 eval 中仍计算这些分支，但 query 与 anchor 直接读取 context。预测导出仅跳过这些辅助输出计算，保留原 context、trajectory 和 anchor 路径。

证据位于 `scripts/viq10lodo/bmf_ic2ml.py` 的 BatteryMFormer 第 208–262 行和 IC2ML 第 280–318 行。完整注册计数已通过 portable selected 权重严格加载核对。

## 三类计数必须区分

- **注册参数量**统计模型携带的所有参数。完整训练模型和预测导出的注册参数分别报告。
- **可训练标志参数量**仅统计 `requires_grad=True`。旧元数据的 `active_parameters` 实际使用这一口径，不能据此宣称所有参数都参与部署预测。
- **预测输出梯度路径参数量**来自 source-only eval 前向，对 128 个 query 与 anchor 执行一次 `autograd.grad`。`None` 表示该次输出图没有连接，零梯度另行统计。该审计不能证明全输入空间中的最小必要参数量，也不能替代消融验证模块收益。

## 导出验收与效率测试

`baseline_audit/deployment_views.py` 复用同一 selected 参数和 buffers，不加入可学习参数。BatteryMFormer 调用原预测前向，删除 teacher encoder 与 decoder。IC2ML 按原顺序执行 context 到 query 与 anchor 的共同计算，跳过辅助支路。

`baseline_audit/run_deployment_cost.py` 首先对同一份 32 块 source-validation 电池的 query 和 anchor 进行逐位相等验收，再核查完整包装器与预测导出的输出梯度路径和状态哈希。只有验收通过才进行效率测试。固定 batch 为 1、8、32，每项为 3 轮各 30 个计时样本，并保留与原测试相同的 FP32、eager、预处理和 dense 输出边界。

本文件中的结构计数已核实。逐位验收、梯度审计与导出运行时间由对应 JSON 实测回执确定，不能仅凭本文件的静态结构表宣称已全部通过。

### 实际验收与纯推理复测

两份导出均已在同一32块source电池上通过query和anchor逐位相等验收，最大差为零。原模型与导出模型状态保持不变。BatteryMFormer输出图连接2,496,002个参数，IC2ML连接7,066,625个参数，导出后未连接参数计数均为零。

验收反向检查与最终计时分属独立进程。纯推理进程验证原selected文件、输入与scaler哈希，在CPU构造并移除已登记辅助模块后，单独将预测导出送入GPU。原验收回执及同进程pilot另行保留。

| 预测导出 | B1前向中位数 ms | 物理输入到dense5000中位数 ms | B32同步吞吐 电池/s |
|---|---:|---:|---:|
| BatteryMFormer-VIQ | 6.54 | 8.14 | 3047 |
| IC2ML-VIQ | 1.18 | 3.00 | 15623 |

同阶段控制复测保存在DEPLOYMENT_PHASE_CONTROLS.json。共享桌面的阶段波动、原包装器与预测导出之间的计算边界分别保留，结果未按最快轮次组合。

## 对论文效率表的影响

SR-111 注册参数为 100,525。上述两种预测导出仍显著更大，因此相对于这两个实现的参数规模优势有静态依据。推理延迟、吞吐和显存应依据同设备的预测导出实测比较，保留完整训练包装器的结果供核查。

预测导出改变了计算边界，必须在表格中标注。它保留 selected 权重，无法修正历史监督尺度、选模或架构身份问题。准确率结论仍受 `PRIOR_RESULT_CORRECTION.md` 的范围约束。
