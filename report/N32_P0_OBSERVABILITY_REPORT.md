# N32 P0 输入可观测性报告

状态：**PASS**

## 数据与语义

- 统计对象是四个 source-internal task 的 source-train 电池去重集合；没有把 inner holdout 或 outer test 标签用于统计或选择。
- canonical `cycle_curve_data` 落盘 dtype 为 float16，形状 `[battery,100,4,300]`；通道顺序为 V/I/Q/normalized_coordinate。第 4 通道是合成曲线位置，不是 SOC。
- delta 分支在 cast 到 float32 后计算；这不会恢复 float16 落盘前已经丢失的微小变化。
- 300 点是固定采样坐标，跨数据集不保证同一 SOC 或同一电化学区间；局部差分只能称为 canonical-coordinate local variation。
- 首五圈参考是 K=100 任务下的已观测参考，不是严格 prefix-anytime 表示。

## 交付文件

- `results/n32_local_cycle/P0/patch_channel_statistics.csv`：固定 15 个 patch、V/I/Q、早晚差分、量化步长和零差分率。
- `results/n32_local_cycle/P0/probe_summary.csv`：固定 alpha=1 的 source-train 内部 3-fold Ridge 辅助诊断，不能解释为跨域预测成绩。
- `report/figures/n32_local_cycle/p0_domain_patch_variation.png` 与 `p0_patch_quantization_reliability.png`。
