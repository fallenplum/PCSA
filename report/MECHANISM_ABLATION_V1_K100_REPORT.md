# 特征工程与结构算法消融（K=100）

实验固定 seed=2024，复用 clean LoRA/features，仅重训 heads。它回答“主要收益更像同源描述符特征，还是 PCSA 结构”，但不估计 seed uncertainty。

| Chemistry | A0-PM−A0-FM | A0-FM−Full | NoPattern−Full |
|---|---:|---:|---:|
| Li-ion | +0.3065 [0.1368, 0.4736] | +1.0740 [0.7216, 1.4206] | +0.0085 [-0.0520, 0.0689] |
| Na-ion | +1.9311 [1.8098, 2.0535] | +4.3013 [3.6763, 4.9415] | -0.1855 [-0.3036, -0.0837] |
| Zn-ion | +0.0154 [-0.5463, 0.5975] | +1.4196 [0.0957, 2.7222] | +0.4680 [0.1326, 0.7953] |

结论：Li/Na 的结构化算法效应大于特征效应，但 pattern branch 不是跨域稳定的单一机制。详见 `docs/04_RESULTS_AND_LIMITATIONS.md`；事实源为 `results/MECHANISM_ABLATION_V1_K100.json`。
