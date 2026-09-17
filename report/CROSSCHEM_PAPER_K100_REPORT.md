# Na/Zn 三种子 K=100 报告

## 协议

仅使用 Li-ion train/validation 进行 battery-specific adaptation，Na-ion 与 Zn-ion 不提供训练标签或选择标签。主指标固定为 K=100；K=10/25/50 仅为辅助切片。

## 结果

| Chemistry | A0-PM MAPE mean±std | Full PCSA mean±std | A0−Full gain | 95% paired CI |
|---|---:|---:|---:|---:|
| Na-ion | 6.0906±1.3936 | 0.9060±0.0834 | +5.1846 | [3.6929, 6.4974] |
| Zn-ion | 14.5917±1.3634 | 13.7930±1.0423 | +0.7987 | [-1.1568, 2.7125] |

Na-ion 支持稳定正收益；Zn-ion 的区间跨零，只能报告点估计改善，不能声明稳健提升。GRU residual 未运行，Full PCSA 是选择后的最终模型。

事实源：`results/CROSSCHEM_PAPER_K100.json`。
