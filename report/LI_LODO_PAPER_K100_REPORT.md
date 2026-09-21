# Li LODO paper fixed-K evaluation

## Primary endpoint

主指标仅为 **K=100**：每块电池在观察前 100 个循环后，对其后直到 EOL 的未来 SOH 轨迹计算 MAPE（数组切片为 `[100:eol)`，即物理 cycle 101 onward）；先对三个 seed 求电池级均值，再做等数据集权重的层次 bootstrap。K=1--100 聚合结果不再作为论文主结果。

| Model | K=100 MAPE (%) | 95% CI | Datasets |
|---|---:|---:|---:|
| A0-PM | 4.993146 | [4.678840, 5.302059] | 10 |
| Full | 3.672834 | [3.550019, 3.790553] | 10 |
| Final | 3.614087 | [3.495680, 3.727861] | 10 |

## Primary K=100 comparisons

正值表示 Final 的 MAPE 更低。相对降幅仅以 bootstrap 点估计除以 comparator 点估计，用于描述效应量；显著性边界以绝对差的层次 bootstrap CI 为准。

| Comparison | Absolute MAPE reduction (pp) | 95% CI | Relative reduction |
|---|---:|---:|---:|
| Final_vs_A0-PM | 1.379059 | [1.043746, 1.714709] | 27.619% |
| Final_vs_Full | 0.058747 | [0.045676, 0.071508] | 1.600% |

## Auxiliary fixed-prefix endpoints

### K=10

| Model | MAPE (%) | 95% CI |
|---|---:|---:|
| A0-PM | 4.932492 | [4.645314, 5.216106] |
| Full | 4.104197 | [3.954967, 4.254205] |
| Final | 4.059229 | [3.911539, 4.204534] |

### K=25

| Model | MAPE (%) | 95% CI |
|---|---:|---:|
| A0-PM | 4.916946 | [4.619392, 5.210165] |
| Full | 3.887469 | [3.762573, 4.012193] |
| Final | 3.847531 | [3.724030, 3.972186] |

### K=50

| Model | MAPE (%) | 95% CI |
|---|---:|---:|
| A0-PM | 4.920243 | [4.616365, 5.221003] |
| Full | 3.833934 | [3.712543, 3.953877] |
| Final | 3.790043 | [3.669786, 3.910008] |

## Scope and precision

A0-PM、Full 与 Final 的固定 K 指标由 sealed test 的 float16 预测导出离线重建；没有重新训练、重新选模或再次开启测试集。A0-PM/Full 共 240 个原始 float32 context 指标对照的最大绝对偏差为 0.000193 MAPE 百分点，低于 0.01 门限。Final 没有原始 per-context CSV，按 sealed evaluator 相同的插值与乘法 correction 公式重建。全模型论文结论仍需 baseline 180/180 回传后再生成。
