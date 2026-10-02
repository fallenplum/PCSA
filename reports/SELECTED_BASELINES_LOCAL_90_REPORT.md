# Selected local baselines: first 90 cells

## Scope

- Stage: `li_lodo`; context: `K=100`; cells: **90/90**.
- Datasets: CALCE, HUST, ISU_ILCC, MATR, MICH, RWTH, SNL, Stanford_2, Tongji, UL_PUR.
- Models: BatteryMFormer, CPTransformer, iTransformer; seeds: 42, 2024, 3407.
- Cross-chemistry cells are excluded from this first-90 summary; the observed 3 completed cross-chemistry cells remain pending in the 108-cell matrix.

## Model summary

| Model | K=100 MAPE (%) | 95% bootstrap CI | Datasets |
|---|---:|---:|---:|
| BatteryMFormer | 4.942930 | [4.709604, 5.171675] | 10 |
| CPTransformer | 7.012526 | [6.689329, 7.332660] | 10 |
| iTransformer | 8.253245 | [7.763937, 8.747929] | 10 |

## Aggregation

每个电池先在 3 个 seed 上取均值，再对每个数据集取电池宏平均，最后对 10 个数据集等权取宏平均。置信区间使用固定 seed 的 10,000 次层次 bootstrap。

所有 90 个 cell 的 DONE.json、主预测文件、数据哈希、切分哈希、配置哈希和 formal_table_eligible 均已核验。

## Boundary

该汇总只回答前 90 个 Li-LODO baseline cells；不代表完整 108-cell matrix 已完成。
