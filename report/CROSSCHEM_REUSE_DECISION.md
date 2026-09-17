# Na/Zn 旧结果复用决策

旧 cross-chemistry 实验与当前论文协议在 target corpus、模型选择和主指标上不完全一致，因此不直接复用为当前主表。

- 可复用：代码路径、兼容性审计、域偏移诊断和历史负结论。
- 不可复用：把旧 K=50、旧 residual 或不同 source split 的数值当作当前 K=100 主结果。
- 当前事实源：`results/CROSSCHEM_PAPER_K100.json`，A0-PM 与 Full 均已按三种子重跑。
