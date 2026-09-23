# 旧 vGPU 吞吐诊断（2026-09-24）

## 范围

这是对服务器 `HUST/CPMLP/seed42` 正式配置的短时 profiling，不启动正式训练单元，不修改模型、数据划分、batch size 或评价协议。每个设置测量 12 个训练 batch 和至多 12 个 validation batch；当前正式单元仍在独立进程中运行，因此这些数字是定位证据，不是隔离环境下的性能基准。

## 分段结果

| 阶段 | `num_workers=0` (s/batch) | `num_workers=4` (s/batch) |
|---|---:|---:|
| 等待下一批（DataLoader + collate） | 0.3064 | 0.1539 |
| Host→GPU | 0.0454 | 0.0546 |
| Forward | 0.0076 | 0.0052 |
| Loss | 0.0014 | 0.0002 |
| Backward | 0.0092 | 0.0079 |
| Optimizer step | 0.0023 | 0.0012 |
| `loss.item()` 同步 | 0.00014 | 0.00004 |
| Validation 数据等待 | 0.2937 | 0.2137 |

GPU 为 `NVIDIA vGPU-32GB`。在 `num_workers=0` 时，数据等待时间约为 forward+backward 的 18 倍；这解释了 GPU utilization 长时间接近 0–10%，而训练 Python 进程单核接近 100%。`getitem` 会对每个 prefix 做数组转换、拷贝、拼接和遮罩，`collate_fn_soh` 还逐样本 `vstack/cat`，主进程承担了主要数据准备工作。

正式 scheduler 还设置了 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1` 和 `NUMEXPR_NUM_THREADS=1`。在该实际环境下复测时，`num_workers=0` 的取数均值为 0.7663 s/batch，`num_workers=4` 的主循环等待均值为 0.0550 s/batch；后者受预取和并行 profiling 竞争影响，不能直接作为隔离加速比，但确认 worker 预取能隐藏 CPU 数据准备。对应的 forward 均约 0.005–0.008 s。

## 已实施的待切换优化

远端已保留串行版本备份。当前单元完成后重启 scheduler 时使用：

- `num_workers=4`；
- train DataLoader `pin_memory=True`、`prefetch_factor=2`、`persistent_workers=True`；
- validation/test worker 不保持常驻，避免同时保留三组预取 batch；
- Accelerate `DataLoaderConfiguration(non_blocking=True)`；
- 最多并行 4 个轻量模型；DLinear 单独运行，不与其他模型混批。

这些设置只改变数据供给和调度，不改变随机种子、数据划分、模型超参数或 K=100 评价口径。正式切换后还要以实际 GPU memory/utilization、DONE 数量和失败日志复核；若显存或失败率异常，将并行度降为 2。

## 并行运行实测

4 个轻量 cell 加上保留的旧 cell 运行后，连续 12 次 `nvidia-smi dmon` 采样得到：SM 利用率均值 **64.6%**（多次 99–100%），显存控制器均值 **62.2%**，功耗均值约 **160 W**，显存稳定在 **21.1/32.8 GiB**。这组实测支持把并行度固定在 4；继续增加到 6 没有必要，且会增加显存和失败风险。

## 限制

本次短 profiling 与正式单元并行，GPU 阶段可能受轻微竞争影响。下一批数据等待与代码审计结论是一致的；正式吞吐提升以重启后的实际运行日志为准。
