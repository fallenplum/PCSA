# Na/Zn 旧结果复用审计

## 结论

**REUSE-FAIL-FULL-MUST-RERUN**：当前协议必须补跑 Na-ion、Zn-ion 上的 A0-PM 与 Full PCSA 三种子，共 12 个单元；不再运行 GRU residual（历史名称 `Final`）。

## 决定性差异

| 项目 | 历史 Na/Zn Full | 当前论文锁定协议 |
|---|---:|---:|
| Li 源域训练电池 | 429 | 520 |
| Li 源域验证电池 | 103 | 56 |
| 随机种子 | 42/2024/3407 | 42/2024/3407 |
| 可见循环 | 100 | 100 |
| target 标签参与训练/选择 | 否 | 否 |

源域划分变化会同时改变 LoRA 拟合、PCSA 拟合、训练域归一化统计和 early stopping。因此，即使模型超参数与 K=100 评价形式相近，历史 Full 数值也不能与当前 A0 数值拼成同一张正式表。

## GRU 退出依据

历史同一协议下，K=100 三种子均值为：Na-ion 的 Full PCSA 2.114%，GRU 版本 2.334%；Zn-ion 的 Full PCSA 12.734%，GRU 版本 12.854%。两种 chemistry 上 GRU 均未改善 Full，因此后续矩阵只调度 A0-PM 与 Full。

历史结果仅用于机制与方案选择旁证，不复用为当前主表数值。
