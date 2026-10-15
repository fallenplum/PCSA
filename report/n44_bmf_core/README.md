# N44：BatteryMFormer 完整母体与局部统计恢复

基于 N43 `a52865ac3ca92a65bf77f9b7b6f508f5e64b4473`；独立分支 `codex/n44-batterymformer-core-audit`。本目录与此前差分注意力 N44 是不同研究记录，旧分支和结果不覆盖。

## 先读什么

- `N44_BMF_RESEARCH_REPORT.md`：实际完成阶段、逐域结果、停止/晋级判断。
- `MECHANISM_AUDIT.md`：公开论文与固定版本源码的小网络、数学、张量接口及证据边界。
- `PROTOCOL.md`、`PHASE_B_EXECUTION.md`、`NATIVE_ABS_CONTROL.md`：训练前协议、必要条件先行停止规则、原生完整 ABS 强对照。
- `PRIMARY_SOURCES.json`、`SEARCH_RESULTS.json`、`CODE_EQUIVALENCE.json`：来源与源码版本复核。
- `DELIVERY_MANIFEST.json`：交付文件 SHA256、实际完整 fit 数、文件范围。

## 复现入口

使用安装 torch/CUDA 的 Python；原机器为 `D:\Anaconda\envs\tslib\python.exe`。必须自行提供原项目外部 BatteryLife canonical corpora，数据不在 Git 中。可设置 `PCSA_N44_CORPUS_CACHE` 指向包含 `HUST.npz` 等原始 fold corpora 的目录。源码根据锁文件验证源分割、scaler、corpus SHA；未经相同源数据的复现不能声称 exact reproduction。

```powershell
python scripts/run_n44b.py --stage diagnostic
python scripts/run_n44b_native_absolute.py
python scripts/continue_n44b.py
python scripts/plot_n44b.py
python scripts/package_n44b.py
```

`native_absolute` 的运行入口在原执行中等待独立 task3 队列；若从零复现，先完成 diagnostic 后会具备同样的 task3 manifest，但仍需运行 `python scripts/run_n44b_independent_task.py` 生成其完整回执，再运行 native。也可在独立终端先运行独立队列，再运行 native 与主队列。并行队列仅分配已登记的独立任务，调用相同 fit，不增加搜索次数。

主训练和 native 完成后，continuation 才开始 C0。C0 必须先通过完整母体和强基线的所有必要条件，才运行 C1/C2；失败则明确不运行。不要跳过停止条件直接扩展六域三种子。`finalize_n44b.py` 重算结果并核对 hash。

完整训练权重和优化器仅保留 RAM，按磁盘约束不保存；manifest 中的 selected hash 是审计回执，不是可下载的 checkpoint。保留的曲线和逐电池指标足以复核统计结果，精确重现网络预测需要重新训练。

## 比较边界

本轮保留完整 BatteryMFormer 5000 点输出与原生 recovery/alignment 目标。所有新增神经网络共享 dense prediction MSE 和 300/30 上限/早停预算。SADT 保留 128 点头，经原插值后计算 dense loss。历史 N43 的 query-loss 训练结果另外标注，不能称为相同优化下的复现。

PCSA 零元信息向量不包含个体工况；命名为 SOC 的第四坐标并非实测 SOC。没有补造条件或真实 SOC，不从此协议否定原论文真实文本条件模块。所有实验是 source-internal；外层测试没有参与架构选择。单种子负结果不证明不存在任何有效改进，也不能包装为已形成论文创新闭环。
