# N46 推理资源口径补充

## 身份与执行边界

本附件是**事后资源测量**，不参与模型、超参数、epoch、预算或任何晋级 gate 的选择；不修改主 MAPE 表。它复用已经完成并选定的权重，**不是新增 fit、Baseline 或独立重复实验**。

`benchmark_inference_scope.py` 只有在以下条件同时满足时才允许执行：

1. 四任务的 52 个 S 阶段神经配置均有有效 `DONE.json`，且训练 manifest 为 `COMPLETE`。
2. 全部 S 阶段不存在 `RUNNING` manifest；没有活动 `run_n46.py` 训练进程，没有其他 CUDA 计算进程。
3. 每任务 B0、B1、C_POOL、P_FULL 的 selected checkpoint 均存在，文件 SHA、模型状态 SHA、选中 epoch 和登记锁可核对。
4. 当前训练源码通过原有活动执行锁校验。此附件不改动任何锁定源码、配置或旧锁。

本附件脚本及其结果由最终交付 manifest 收录；**不能将附件脚本称为训练前登记代码**。

## 实际执行状态：BLOCKED

S 阶段 52 个神经 fit 已全部完成，原训练 Runner 已正常退出。本附件尝试执行两次，但都在资源 guard 阶段停止，**没有执行额外推理测量，计划的 64 行没有生成**。

1. 默认权限执行时，Windows 拒绝只读 CIM 进程查询。失败回执保留在 `verification_history/INFERENCE_CIM_PERMISSION_FAILURE.json`。
2. 经授权提高执行权限后，CIM 核验通过；但 NVIDIA 查询返回其他 GPU context，触发 `OTHER_CUDA_PROCESS_ACTIVE`。第二次失败回执保留在 `verification_history/INFERENCE_WDDM_GUARD_FAILURE.json`。
3. 独立只读核对的厂商 XML 与普通进程表分别保留在 `verification_history/INFERENCE_WDDM_VENDOR_PROCESSES.xml`、`verification_history/INFERENCE_WDDM_VENDOR_TABLE.txt`。本机 WDDM 的 XML 将桌面进程均列为 `C+G`，普通进程表为空，不能据进程名或空表把这些条目改判为纯图形进程。

[NVIDIA 官方文档](https://docs.nvidia.com/deploy/nvidia-smi/)在 Processes/Type 中将 `C` 定义为计算 context、`G` 为图形 context、`C+G` 为同时存在两者；WDDM 下逐进程显存还可能不可用。这些说明不能支持“所有桌面应用都是纯 G”的推断。因而本附件**不宣称没有其他计算 context**，也不关闭用户应用、不放松 guard。

活动源码锁检查、52 份完成回执及 manifest 哈希检查通过。逐 selected 权重加载、必要/匹配输出等价与新增计时均尚未运行，不能报为通过。原资源脚本保持不变，SHA256 为 `221768273ebc5531bff015aebfbbab2d4cea6b02fc9269d7694ed4b5a31093cc`；没有实施所谓 E03 训练或架构修正。

## 两种成本必须分开

原训练 Runner 为控制额外计算、调用顺序及公共主干路径，对所有核心组统一执行三次真实前缀编码：`100 → 50 → 75`。其既有 `inference_cost.csv` 因而是**匹配三回合执行路径的成本**。

部署时，B0、B1、C_POOL 的最终预测并不使用 50/75 回合：

| 组 | 必要部署路径 | 匹配路径 | 必须验证 |
|---|---|---|---|
| B0_SADT | K100 编码及 Direct Head | K100/K50/K75 | 最终查询逐元素一致 |
| B1_AUX_SADT | K100 编码及 Direct Head | K100/K50/K75 | 最终查询逐元素一致 |
| C_POOL | K100 编码及普通修正 Head | K100/K50/K75 | 最终查询逐元素一致 |
| P_FULL | K100/K50/K75、基函数、响应与 GLS | 同一完整三回合路径 | 不得省略支持编码 |

因此，**P_FULL 新增 7,653 参数不是其推理成本**。完整成本包含三次主干编码、条件基函数计算及解析求解。与 B1 比较时，应同时说明匹配三回合口径与各自必要部署路径；后者本次未测，不能用前者掩盖部署时的额外回合成本。

## 已有正式 Runner 的真实三回合成本

下表直接汇总已有 `SCREEN_INFERENCE_COST.csv` 四任务结果：时延是四任务平均时延的等权均值；比值为两个等权均值之比。新增峰值列取四任务最大值，常驻显存包含原 Runner 缓存输入。每条原始记录均使用 FP32、warmup 3 次、重复 10 次；这些已经完成的原 Runner 测量与被 guard 阻止的额外测量是不同工件。

| Batch | B1 三回合时延 ms | P_FULL 三回合时延 ms | 三回合比值 | 两者新增峰值最大 MiB | B1 常驻 MiB 范围 | P_FULL 常驻 MiB 范围 |
|---|---:|---:|---:|---:|---|---|
| 1 | 13.968 | 18.301 | 1.310 | 2.291 | 243.442–302.898 | 243.577–303.040 |
| 32 | 13.683 | 18.475 | 1.350 | 74.688 | 258.424–317.880 | 258.559–318.022 |

B1 活跃/总参数为 690,784/807,652；P_FULL 为 698,437/815,305，差额 7,653。这些参数数和三回合测量均有正式工件支持，但**以上时延比不是 P_FULL 相对 B1 必要单回合部署的延迟比**。必要单回合延迟及其比值保持未测，不填推测数字。

## 被阻止的附加测量原定协议

- 设备：训练所用同一 GPU，FP32、eval、`torch.no_grad()`；不同步运行训练。
- 权重：四任务各四组，共 16 个已选定状态，不另选 epoch。
- 输入：每任务 source-train 的前 1/32 块电池；只向设备传递前 100 圈曲线、physical、循环掩码、encoded SOH 与观测掩码。无目标、future mask、EOL、dataset ID 或未来曲线进入测量路径。
- Batch：B1、B32；每条路径 warmup 3 次，正式重复 10 次。
- 顺序：每对交替执行“必要→匹配”“匹配→必要”，按重复编号固定奇偶顺序；保存全部样本，汇报均值和总体标准差，**不挑最快重复**。
- 时间：每次调用前后 `torch.cuda.synchronize()`，计时包含完整 Python/网络推理路径。
- 显存：分别记录当次常驻 tensor allocation、总峰值和相对常驻 allocation 的新增峰值；常驻包括模型与测量输入。PyTorch allocation 不含全部驱动/显示上下文开销，不能当作整卡显存。
- 预测一致性：加载 selected state 后，对必要与匹配路径验证 `torch.equal`，不评分标签。

原计划输出 `INFERENCE_NECESSARY_VS_MATCHED.csv` 与 JSON；成功时应有 64 个测量行：16 个选中状态 × 2 个 batch × 2 个成本口径。**实际只有失败/阻止 JSON，没有测量 CSV、原始时延或 64 行结果。**

运行命令（仅在 S 全部完成且 GPU 空闲之后）：

```powershell
& D:/Anaconda/envs/tslib/python.exe report/n46/benchmark_inference_scope.py
```

## 优势与限制

**优势：** 在不改预测和主实验的前提下，明确区分公平训练所需的匹配调用与部署时真正必要的调用。原定附加方案包含逐状态输出一致性核验及保存全部测量；本次在进程 guard 处停止，这两项没有执行，不记为通过。

**限制：** 只衡量当前硬件、FP32、B1/B32 和固定 source-train 输入的推理成本，不等于其他设备、AMP、不同并发或完整部署系统的成本。GPU 热状态和系统调度仍会造成波动；不由这项资源测量推断预测收益、机制有效性或统计显著性。
