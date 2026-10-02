# Selected local baselines: first 90 cells

## Scope

- Stage: `li_lodo`; context: `K=100`; cells: **90/90**.
- Datasets: CALCE, HUST, ISU_ILCC, MATR, MICH, RWTH, SNL, Stanford_2, Tongji, UL_PUR.
- Models: BatteryMFormer, CPTransformer, iTransformer; seeds: 42, 2024, 3407.
- Cross-chemistry cells are excluded from this first-90 summary; the observed 3 completed cross-chemistry cells remain pending in the 108-cell matrix.

## Model summary

| Model | K=100 MAPE (%) | 95% bootstrap CI | Datasets |
|---|---:|---:|---:|
| BatteryMFormer | 4.852440 | [4.628284, 5.076727] | 10 |
| CPTransformer | 7.325997 | [7.004912, 7.641300] | 10 |
| iTransformer | 8.930293 | [8.425902, 9.440266] | 10 |

## Aggregation

每个电池先在 3 个 seed 上取均值，再对每个数据集取电池宏平均，最后对 10 个数据集等权取宏平均。置信区间使用固定 seed 的 10,000 次层次 bootstrap。

所有 90 个 cell 的 DONE.json、主预测文件、数据哈希、切分哈希、配置哈希和 formal_table_eligible 均已核验；K=100 指标读取 per_sample.csv 的 context_cycles=100 单行，未使用 per_cell.csv 的 all-context 汇总。

## Boundary

该汇总只回答前 90 个 Li-LODO baseline cells；不代表完整 108-cell matrix 已完成。
