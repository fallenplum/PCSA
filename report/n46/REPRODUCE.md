# N46 复核与执行入口

## 固定身份

分支：`codex/n46-prefix-response-function-adapter`，仓库 `fallenplum/PCSA`。
本轮 S 阶段包括 32 个核心神经 fit、20 个神经参考 fit 和 16 个解析 Ridge 拟合；不包含确认阶段或正式外层测试。

实验包原文位于 `experiment_packages/n46_v0_1/`。原执行锁及其远端回执永久保留；E02 只修正 SOH-only MLP 的输入接口，其等价性证据、原六个核心 fit 的复用边界及活动锁分别见 `N46_E02_EQUIVALENCE.json`、`N46_E02_SWITCH_RECEIPT.json` 和 `configs/N46_E02_EXECUTION_LOCK.json`。不要重新生成锁来消除不匹配。

## 环境与外部数据

实际环境为 Windows、Python 3.11.14、PyTorch 2.4.1+cu121、NumPy 1.26.4、SciPy 1.11.4；设备为 RTX 4060 Laptop GPU。完整环境、数据及递归源码 SHA 以执行锁为准。

本机工作区：`D:/develop/patchtst/battery_ai/_n45_retrieval_memory_worktree`。
四份只读 fold corpus 默认复用相邻 N40 工作区的 `cache/fold_corpora/{HUST,ISU_ILCC,RWTH,MATR}.npz`；也可通过环境变量 `PCSA_N46_CORPUS_CACHE` 指向含相同文件的目录。必须保持文件字节、canonical lineage、划分和 scaler 与锁一致；不会自动生成替代数据。

原始数据、corpus 和权重不随 Git 发布。52 个神经 fit 的 selected 与 budget40 权重保存在本机 `.cache/n46/S/`，相应路径、文件 SHA、模型 tensor SHA 与 selected epoch 见各 run 的 manifest 和 DONE。换机仅凭 Git 不能完成权重复核，必须合法取得同字节数据及对应选中权重。运行时不会把缺失权重当作已完成。

## 复核现有结果

在上述工作区使用 PowerShell：

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' scripts/run_n46.py status
& 'D:/Anaconda/envs/tslib/python.exe' scripts/finalize_n46.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/verify_n46_delivery.py --require-complete
```

`status` 仅计数，不能替代 verifier。`finalize` 从逐电池工件重算汇总、七项 gate、配对 bootstrap、source-validation 选择的 FE 参考和 Markdown；不训练或重新选 epoch。`verify` 同时核对登记源码、数据身份、完成工件与本地 checkpoint。主报告为 `N46_RESEARCH_REPORT.md`，独立解释见 `N46_FINDINGS_AND_DECISION.md`；两者的数值来源为同目录 SCREEN CSV/JSON。

## 训练与恢复入口

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' -u scripts/run_n46.py screen
```

该入口只执行锁定 S 矩阵，已有 DONE 的 fit 会跳过；同身份中断通过原子 resume 恢复。仅在没有活动 runner 且身份校验通过时使用，不能同时启动两份。不要为了获得更好分数删除完成工件或重跑弱域。跨环境独立复现实验需另行登记其身份，不能冒充本轮执行锁。

## 推理成本

正式 runner 已记录同一 GPU、FP32、batch 1/32、warmup 3、重复 10 次的实际推理成本，见 `SCREEN_INFERENCE_COST.csv`，核心组使用匹配的三次 prefix forward。后续自加的“必要部署调用 vs 匹配调用”附件及是否成功测量，以 `INFERENCE_COST_SCOPE.md` 与资源回执为准，不能把未测的部署时延填成已有正式成本。

## 研究边界

当前是四个历史 source-internal 开发任务、seed 2024 的筛选结果。六 Baseline 旧结果没有改写，完整 N44 BatteryMFormer 只作明确标注的历史参考。S 阶段结束后停止；确认阶段、外层 LODO、Na/Zn 均未运行。新增参数量、支持拟合误差或数学唯一解性质都不等价于独立预测收益。
