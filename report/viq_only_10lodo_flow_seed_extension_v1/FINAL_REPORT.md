# SR-111 与 Vanilla Mamba2-Flow 十种子十域结果

新增8个种子，复用旧3407、2024，Flow评价单元共200个，新增source fit 160个。

| 模型 | MAPE | MAE | RMSE |
| --- | ---: | ---: | ---: |
| SR-111 | 5.905055 | 0.053869 | 0.057699 |
| Vanilla-Mamba2-Flow | 6.336411 | 0.057897 | 0.061840 |

逐电池十种子平均后，SR-111相对Vanilla的改善数为383，变差数为193。

完整逐域与时距结果写入FINAL_SUMMARY.json。
## 逐种子结果补充


逐种子对照表见同目录PER_SEED_REPORT.md。20条模型×种子汇总见PER_SEED_METRICS.json，1200条模型×种子×目标域×窗口记录见PER_SEED_DOMAIN_WINDOW_METRICS.json。200份预测数组独立复算均通过，原十种子均值一致。
