# Na/Zn A0-PM 与 Full PCSA 三种子结果

主指标固定为 **K=100**；K=10/25/50 仅作为辅助切片。

| Chemistry | A0-PM K100 MAPE (%) | Full K100 MAPE (%) | A0→Full gain (pp) |
|---|---:|---:|---:|
| Na-ion | 6.091 ± 1.394 | 0.906 ± 0.083 | 5.185 |
| Zn-ion | 14.592 ± 1.363 | 13.793 ± 1.042 | 0.799 |

## 配对层次 bootstrap

| Chemistry | Gain (pp) | 95% CI (pp) | P(Full better) |
|---|---:|---:|---:|
| Na-ion | 5.185 | [3.693, 6.497] | 1.0000 |
| Zn-ion | 0.799 | [-1.157, 2.713] | 0.7801 |

## 辅助固定 K

| Chemistry | Model | K=10 | K=25 | K=50 |
|---|---|---:|---:|---:|
| Na-ion | A0-PM | 4.391 | 4.720 | 5.135 |
| Na-ion | Full | 1.819 | 1.720 | 1.506 |
| Zn-ion | A0-PM | 9.410 | 9.880 | 10.866 |
| Zn-ion | Full | 9.097 | 9.981 | 13.549 |

## 解释边界

- Na-ion：Full 相对 A0 降低 85.1%，配对层次 bootstrap 95% CI 为 [3.693, 6.497] pp。
- Zn-ion：Full 相对 A0 降低 5.5%，配对层次 bootstrap 95% CI 为 [-1.157, 2.713] pp。它在 K=100 有改善，但绝对误差仍高，不能表述为 Zn-ion 已解决。
- Zn-ion 在辅助 K=50 上 Full 明显差于 A0，说明 PCSA 的收益随可见上下文长度变化；主结论必须继续限定在预先锁定的 K=100。
- Na-ion、Zn-ion 各自只有一个 target dataset，因此这里只能称为 battery-macro 零样本跨 chemistry 结果，不能称为多数据集 chemistry-macro 结论。
- A0 与 Full 使用完全相同的当前源域划分、随机种子和封存 target；历史 Na/Zn 数值不参与本表。
- GRU residual 因历史跨 chemistry 与当前 Li 证据均不足，不参与本轮训练与主表。
