# 正式 baseline 训练性能审计（2026-09-21）

## 结论

- 已将训练与逐 epoch validation 的 MAPE/MAE/RMSE 改为 GPU 上累计充分统计量；每个 epoch 仅把 5 个标量同步回 CPU。一次性的最终详细评测仍走原始数组导出路径，以维持论文数值口径与审计产物。
- `run_paper_cell.py` 不再写死 `num_workers=0`，提供 `num_workers`、`pin_memory`、`persistent_workers` 与 `prefetch_factor` 配置，接口默认 `num_workers=4`。
- Windows 下正式 batch=512 的单批曲线数据约 250 MiB。4 worker 虽把 GPU 采样利用率从 35.98% 提到 39.18%，却把稳态 epoch 从 45.09 s 拉长到 63.54 s（慢 40.9%）。因此正式 CPTransformer-FM 当前应显式使用 `--num-workers 0`；不能仅为提高利用率数字而接受更慢的训练。
- `num_workers=0` 的三组配对试验有明显桌面负载波动：两组加速 8.4%–10.7%，一组减速 10.7%。配对变化的中位数是加速 8.4%，但 GPU 利用率未呈现稳定提升。因此性能收益置信度为“中”，数值等价性置信度为“高”。

## 协议边界

基准使用 Na-ion、CPTransformer-FM、seed=42、batch=512、3 epochs、validation-only。模型结构、语料与划分、seed、学习率、optimizer、loss、AMP、early stopping、评测代码和最终数值口径均未改变；测试集保持 sealed。

## Benchmark

`seconds/epoch` 为除首 epoch 后的稳态均值；GPU 利用率以 1 秒间隔采样。正的时间变化表示变慢。

| 试验 | 执行顺序/loader | 原版 s/epoch | 优化版 s/epoch | 时间变化 | GPU 利用率（原→优） | peak VRAM MiB（原→优） |
|---|---|---:|---:|---:|---:|---:|
| v4 | legacy→optimized, workers=4 | 45.088 | 63.540 | +40.9% | 35.98→39.18 | 5447→5404 |
| v5 | legacy→optimized, workers=0 | 42.939 | 38.342 | -10.7% | 33.80→31.77 | 5394→5396 |
| v6 | legacy→optimized, workers=0 | 45.948 | 50.853 | +10.7% | 32.92→28.49 | 5567→5428 |
| v7 | optimized→legacy, workers=0 | 67.779 | 62.106 | -8.4% | 24.82→25.95 | 5424→5529 |

汇总后的机器可读结果已封存为
`docs/BASELINE_RUNTIME_BENCHMARK_20260921.json`。完整日志与原始 JSON 位于本机隔离审计目录：

- `D:/develop/patchtst/battery_ai/battery-tsfm-bdtf-paper-perf-opt/outputs/runtime_benchmark_na_seed42_20260921_v4/benchmark.json`
- `D:/develop/patchtst/battery_ai/battery-tsfm-bdtf-paper-perf-opt/outputs/runtime_benchmark_na_seed42_20260921_v5_workers0/benchmark.json`
- `D:/develop/patchtst/battery_ai/battery-tsfm-bdtf-paper-perf-opt/outputs/runtime_benchmark_na_seed42_20260921_v6_final/benchmark.json`
- `D:/develop/patchtst/battery_ai/battery-tsfm-bdtf-paper-perf-opt/outputs/runtime_benchmark_na_seed42_20260921_v7_reverse/benchmark.json`

## 数值一致性

- 四组基准的最终 validation MAPE/MAE/RMSE 差异均为 0：
  - MAPE: 3.082212060689926%
  - MAE: 0.027886714786291122
  - RMSE: 0.037069693207740784
- v5 的 legacy/optimized 最优 checkpoint SHA-256 完全相同：
  `D9BFB7E1FE178066B298BA82B40506C5FEDAB0C174525438B6904D0BBA90E6D1`
- v5 导出的 prediction、target、mask、file name 与 context arrays 均逐元素完全一致，最大数值差为 0。
- 流式逐 epoch 指标因 GPU float32 reduction 顺序与 NumPy reduction 顺序不同，展示值可能有约 `1e-6` 的舍入差；它不参与梯度、模型选择规则未改变，最终正式详细评测仍使用原实现。

## DataLoader 安全性

- `num_workers=0` 时不传 `persistent_workers/prefetch_factor`，保持 PyTorch 参数兼容，并沿用原始内存加载路径。
- `num_workers>0` 时，压缩 NPZ 会一次性展开为按源文件 size/mtime 标识的只读 `.npy` sidecar；worker 用 copy-on-write mmap 打开，避免 Windows spawn 序列化截断及每 worker 重复解压整份语料。
- 仅训练 loader 保持 persistent；validation/test worker 每轮退出，避免多个约 250 MiB 预取队列同时常驻。
- persistent train loader 显式补偿 PyTorch 每轮少消耗的一次 CPU RNG，使 shuffle 顺序与旧的非 persistent loader 一致。

## 建议执行方式

接口默认值按要求保留为 4，但当前正式 CPTransformer-FM（batch=512）应通过调度器显式传入：

```powershell
D:\Anaconda\envs\tslib\python.exe scripts\run_cptransformer_pcsa_comparison.py --resume --gpu 0 --seeds 42 --num-workers 0
```

优势：避免每 batch 大数组同步、结果完全一致、对 `num_workers=0` 与多 worker 均有安全路径。风险：桌面 GPU/WDDM 负载使短基准方差较大；4 worker 在该大 batch 协议上会增加系统内存和 IPC 压力，不能用于正式续跑。
