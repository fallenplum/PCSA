# N46 推理资源口径补充

## 身份与执行边界

本附件是**事后资源测量**，不参与模型、超参数、epoch、预算或任何晋级 gate 的选择；不修改主 MAPE 表。它复用已经完成并选定的权重，**不是新增 fit、Baseline 或独立重复实验**。

`benchmark_inference_scope.py` 只有在以下条件同时满足时才允许执行：

1. 四任务的 52 个 S 阶段神经配置均有有效 `DONE.json`，且训练 manifest 为 `COMPLETE`。
2. 全部 S 阶段不存在 `RUNNING` manifest；没有活动 `run_n46.py` 训练进程，没有其他 CUDA 计算进程。
3. 每任务 B0、B1、C_POOL、P_FULL 的 selected checkpoint 均存在，文件 SHA、模型状态 SHA、选中 epoch 和登记锁可核对。
4. 当前训练源码通过原有活动执行锁校验。此附件不改动任何锁定源码、配置或旧锁。

本附件脚本及其结果由最终交付 manifest 收录；**不能将附件脚本称为训练前登记代码**。编写此说明时尚未执行资源测量，没有待填或预期时延数字。

## 两种成本必须分开

原训练 Runner 为控制额外计算、调用顺序及公共主干路径，对所有核心组统一执行三次真实前缀编码：`100 → 50 → 75`。其既有 `inference_cost.csv` 因而是**匹配三回合执行路径的成本**。

部署时，B0、B1、C_POOL 的最终预测并不使用 50/75 回合：

| 组 | 必要部署路径 | 匹配路径 | 必须验证 |
|---|---|---|---|
| B0_SADT | K100 编码及 Direct Head | K100/K50/K75 | 最终查询逐元素一致 |
| B1_AUX_SADT | K100 编码及 Direct Head | K100/K50/K75 | 最终查询逐元素一致 |
| C_POOL | K100 编码及普通修正 Head | K100/K50/K75 | 最终查询逐元素一致 |
| P_FULL | K100/K50/K75、基函数、响应与 GLS | 同一完整三回合路径 | 不得省略支持编码 |

因此，**P_FULL 新增 7,653 参数不是其推理成本**。完整成本包含三次主干编码、条件基函数计算及解析求解。与 B1 比较时，既列匹配三回合口径，也列各自必要部署路径，不能用前者掩盖部署时的额外回合成本。

## 固定测量协议

- 设备：训练所用同一 GPU，FP32、eval、`torch.no_grad()`；不同步运行训练。
- 权重：四任务各四组，共 16 个已选定状态，不另选 epoch。
- 输入：每任务 source-train 的前 1/32 块电池；只向设备传递前 100 圈曲线、physical、循环掩码、encoded SOH 与观测掩码。无目标、future mask、EOL、dataset ID 或未来曲线进入测量路径。
- Batch：B1、B32；每条路径 warmup 3 次，正式重复 10 次。
- 顺序：每对交替执行“必要→匹配”“匹配→必要”，按重复编号固定奇偶顺序；保存全部样本，汇报均值和总体标准差，**不挑最快重复**。
- 时间：每次调用前后 `torch.cuda.synchronize()`，计时包含完整 Python/网络推理路径。
- 显存：分别记录当次常驻 tensor allocation、总峰值和相对常驻 allocation 的新增峰值；常驻包括模型与测量输入。PyTorch allocation 不含全部驱动/显示上下文开销，不能当作整卡显存。
- 预测一致性：加载 selected state 后，对必要与匹配路径验证 `torch.equal`，不评分标签。

输出 `INFERENCE_NECESSARY_VS_MATCHED.csv` 与 JSON；后者保留完整命令、分析脚本 SHA、活动/原始锁 SHA、选中 checkpoint SHA、设备版本、原始时延/显存样本以及前缀调用核验。最终应有 64 个测量行：16 个选中状态 × 2 个 batch × 2 个成本口径。

运行命令（仅在 S 全部完成且 GPU 空闲之后）：

```powershell
& D:/Anaconda/envs/tslib/python.exe report/n46/benchmark_inference_scope.py
```

## 优势与限制

**优势：** 在不改预测和主实验的前提下，明确区分公平训练所需的匹配调用与部署时真正必要的调用；逐状态验证输出一致，并保存全部测量。

**限制：** 只衡量当前硬件、FP32、B1/B32 和固定 source-train 输入的推理成本，不等于其他设备、AMP、不同并发或完整部署系统的成本。GPU 热状态和系统调度仍会造成波动；不由这项资源测量推断预测收益、机制有效性或统计显著性。
