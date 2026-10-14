# N40 复现入口

## 环境和数据

记录环境为 Windows、Python3.11、torch2.4.1+cu121、RTX4060 Laptop 8GiB。实际环境完整版本以 `configs/N40_ADAPTIVE_REFINEMENT_LOCK.json` 为准。本机使用 `D:\Anaconda\envs\tslib\python.exe`。上游 BatteryLife/PCSA 的处理代码、依赖、RAW+SOH construction与外域排除逻辑均继承N39。

Git不包含BatteryLife raw数据、corpus缓存或模型权重。具有原数据访问权限的复现者需要原协议的corpus目录；五个npz的SHA、统计SHA、battery split IDs及任务定义都在锁文件。不要用一个不同预处理或不同划分的缓存绕过哈希检查。

## 预检

在仓库目录运行：

```powershell
python scripts/reproduce_n40.py --preflight --stage screen --cache-source 'D:\path\to\fold_corpora'
python scripts/reproduce_n40.py --preflight --stage revision --cache-source 'D:\path\to\fold_corpora'
```

本机已有缓存时可省略`--cache-source`。预检只检查source code和corpus字节哈希；不训练、不证明预测结果已在新机器重现。当前交付的两项预检记录均为0 fits。

## 完整重新训练

```powershell
python scripts/reproduce_n40.py --stage screen --cache-source 'D:\path\to\fold_corpora'
python scripts/reproduce_n40.py --stage revision --cache-source 'D:\path\to\fold_corpora'
```

首轮固定E0–E5、四任务、seed2024共24 fits；revision固定E3R/E4R同样四任务共8 fits。复现入口使用`results/n40_reproduction/<timestamp>`和独立checkpoint stage名，保留原结果。它输出每个新fit及对原selected state/MAPE的实际差异，不把运行完成自动等同于数值一致。

原训练入口分别是 `scripts/run_n40.py --stage screen` 和 `scripts/run_n40_revision.py --stage revision --cells E3R E4R`。仓库已有完成manifest时它们会验证并跳过已完成fits；因此需要真实重跑时使用上面的`reproduce_n40.py`。

`scripts/_generate_n40_engine.py`记录训练引擎从N39派生的明确文本变更。复现直接使用已锁定的`run_n40.py`，无需重新派生。

## 指标和诊断

MAPE继承decoded real SOH与`real_target>0.01`有效性规则；score在数组100:5000。训练selection沿用原full-future MAPE。`n39_corrected_metrics.py`使辅助窗口也调用同一metric_rows，不再重写分母。

首轮原始门控JSON保留了float32聚合和恒定gate可能出现的NaN correlation，只作原始追溯。正式gate分析使用 `selected_decoder_diagnostics_corrected.json`，后者是固定selected checkpoint的source-validation-only重算；receipt列出全部16项SHA。修正没有使用inner结果选模型或训练路由。实际复现入口直接使用float64诊断adapter，原training source保持不变。

## 本机selected checkpoint

路径是 `.cache/n40_states/{screen,revision}/{cell}/{task}/seed2024.pt`，共32个。每个run manifest含checkpoint SHA、完整selected state hash、split/data/stats SHA及source code SHA。checkpoint未上传Git；可由锁定runner重新训练获得。正式训练history、source order hashes、逐电池指标和selected gate行为已上传。

每个fit正常完成后自动删除对应`.cache/n40_resume`单文件；没有删除任何旧实验或原始数据。

## 汇总

```powershell
python scripts/summarize_n40.py
python scripts/finalize_n40.py
python scripts/check_n40_delivery.py
```

汇总和delivery check不训练新模型。完整LODO、更多域与三个种子没有执行，因为两个dynamic候选未通过事先锁定的强对照晋级标准。
