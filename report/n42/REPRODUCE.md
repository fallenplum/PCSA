# N42 复现入口

## 输入与环境

本分支继承 PCSA N41 的完整 BatteryLife 数据管线，不改变数据处理。仍须有原 BatteryLife 数据及既有 source-fold corpus；训练代码按原方式定位这些外部数据。原始电池数据、预测 checkpoint 和论文 PDF 不进入 Git。

- 实测环境：Windows、Python 3.11.14、PyTorch 2.4.1+cu121、NumPy 1.26.4、RTX 4060 Laptop 8 GiB。
- 线程 4，DataLoader workers=0，固定四个内部任务、seed=2024。
- 工况包只含前100圈；原包 SHA256：`eb05b98f7bb0dbcb8e37058b70ec885fc14e29347098c57de3fe5273c50fc1f0`。
- 本机原包：`D:\develop\patchtst\battery_ai\_n36_change_context_worktree\results\li_prefix_operating_features\prefix_operating_features.npz`。
- 本轮不重复提取原始数据。已有 `scripts/extract_li_prefix_operating_features.py` 是原提取入口。它有本机原始数据路径；跨机器应按其既有配置提供数据，不能凭空填补温度或协议。
- 工况缺失只用 source-train 均值填充；归一化统计见 `results/n42/reference_pretraining/*/condition_normalization.json`。

## 恢复输入包

正式锁已交付，**不要再次运行 `prepare_n42.py` 重新生成锁**。将同版本工况包放在 `.cache/n42_inputs/prefix_operating_features.npz`。例如在本机仓库根目录使用 PowerShell：

```powershell
New-Item -ItemType Directory -Force -Path '.cache/n42_inputs'
Copy-Item -LiteralPath 'D:\develop\patchtst\battery_ai\_n36_change_context_worktree\results\li_prefix_operating_features\prefix_operating_features.npz' -Destination '.cache/n42_inputs/prefix_operating_features.npz'
& 'D:\Anaconda\envs\tslib\python.exe' scripts/run_n42.py --preflight
```

该输入包作为外部数据依赖，不属于模型 checkpoint；程序校验完整 SHA，拒绝悄然替换数据。

## 正式实验的原始执行命令

```powershell
& 'D:\Anaconda\envs\tslib\python.exe' scripts/run_n42.py --stage screen
& 'D:\Anaconda\envs\tslib\python.exe' scripts/finalize_n42.py --stage screen
```

正式 runner 从已锁定的 N41 artifacts 复用 B0/B1，新增 B2–B7。已经完成的正式实验不会重复训练。最终检查选中 checkpoint SHA、逐电池指标、初始化、每 epoch 样本顺序、source-train 工况归一化及冻结参考权重。

在新机器上验证已有 artifacts 可从 CSV/JSON 开始；完整 `finalize_n42.py` 还需要本机 checkpoint 缓存。Git 中没有这些大文件，不能将 CSV 已存在当作 checkpoint 检查已执行。

## 可选：全部重新训练，包含 B0/B1

```powershell
& 'D:\Anaconda\envs\tslib\python.exe' scripts/reproduce_n42.py
```

该入口在独立 `results/n42_reproduction/` 和独立预测 checkpoint 命名空间重新训练，参考拟合也写入独立目录；不覆盖正式结果。本轮没有重复运行这一整套复现训练，以避免重复计算。可以通过 `--cells B4 --task-indices 0` 只复核指定 cell。严格数值重现应使用上述实测软件/硬件和同版本输入。

## 文件入口

| 内容 | 文件 |
|---|---|
| 模型 | `src/models/n42_crdf.py` |
| 工况变换、早期参考拟合、冻结与输入包装 | `scripts/n42_common.py` |
| 正式 runner | `scripts/run_n42.py` |
| 训练前冻结配置 | `configs/N42_CRDF_LOCK.json` |
| 初始预测与参数检查 | `scripts/check_n42_architecture.py`、`results/n42/ARCHITECTURE_CHECK.json` |
| 逐域结果 | `results/n42/SCREEN_DOMAIN_RESULTS.csv` |
| 汇总、逐电池、晋级 gate | `results/n42/SCREEN_SUMMARY.csv`、`SCREEN_BATTERY_RESULTS.csv`、`SCREEN_GATE.json` |
| artifact 验证和完成状态 | `results/n42/SCREEN_VERIFICATION.json`、`DONE.json` |
| 参考训练约束、日志、checkpoint hash | `results/n42/reference_pretraining/` |
| 文献来源及访问限制 | `report/n42/PRIMARY_SOURCES.json` |

未通过 screen gate，`run_n42.py --stage confirmation` 会拒绝执行。本轮没有六域三种子、外层目标域评测或新六 Baseline 主表。
