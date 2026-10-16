# N45 可复现交付

主报告：[N45_RETRIEVAL_REPORT.md](N45_RETRIEVAL_REPORT.md)；[预注册协议](PROTOCOL.md)；[文献和梯度判定](LITERATURE_AND_GRADIENT_AUDIT.md)。

父提交 `b78ebc6f35ae15e69ecc1e3e6c133fb56826ce3a`；独立分支 `codex/n45-forecast-space-retrieval`。本轮Gate A失败，按prompt停止Gate B。旧N1–N44源码及结果保留；四次成功M4精确重放不是四个新架构或多训练种子。

## 数据与环境

沿用原N44环境：本机Python `D:\Anaconda\envs\tslib\python.exe`、Torch2.4.1+cu121、RTX4060 Laptop 8GiB。source-only fold corpora使用原N40缓存，通过 `PCSA_N44_CORPUS_CACHE` 可显式指定其目录；路径及每task SHA在SOURCE_BANK_RECEIPT.json和旧N44 manifest中。原始数据/缓存/权重不纳入Git。

所有源Bank与统计按task独立，不保存巨大未来值数组。SOURCE_BANK_IDS_MASK_AUDIT.csv提供源ID、等价group、key/value/mask SHA、合法future坐标区间及错配value供体；精确重建依赖外部原canonical corpus。PREFIX_EQUIVALENCE_GROUPS.csv和CANDIDATE_ID_AND_FUTURE_DIAGNOSTICS.csv提供查询–候选回执。

## 运行

在仓库根执行，`python`必须解析到原环境：

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
python scripts/run_n45_gate_a.py prepare
python scripts/run_n45_gate_a.py evaluate
python scripts/repair_n45_diagnostics.py
python scripts/audit_n45_literature_gradient.py
python scripts/finalize_n45.py
python scripts/plot_n45.py
python scripts/check_n45_delivery.py
python scripts/package_n45.py
```

`prepare`要求该run还没有SOURCE_BANK_RECEIPT；完整重算请使用另一个独立checkout及空的N45结果目录，保留原交付用于比较。已完成的evaluate在逐项hash核验后跳过；使用 `--task-index 0` 可限定单任务。不要在已交付分支重新生成锁文件或运行一次性 `repair_n45_shape.py`。

官方源读取由 `fetch_n45_sources.py` 提供，网络代理默认本机127.0.0.1:7897；只读访问官方站点，临时PDF/源码不发布。正式结果不依赖重新获取会变化的main：PRIMARY_SOURCES.json保留本次确切commit、URL与SHA。脱机复核可跳过文献抓取，直接检查已交付事实记录。

## 工程修复与费用

保留v0锁及PROTOCOL_REPAIR.json：Ridge单输出reshape修复没有改研究选择；首次已经完成的M4恢复随后丢失RAM权重，因此重算并记录额外成本。旧原始诊断遗漏MAPE数值过滤，正式相关性使用 `diagnostics_corrected` 和 `VALID_SIMILARITY_CORRELATIONS.csv`；DIAGNOSTIC_NUMERICAL_REPAIR.json记录补充修复，主预测/指标/Gate均未改变。保留原始表以便追溯，不能将其中inf当正式相关性。

## 主要文件

- `configs/N45_RETRIEVAL_LOCK.json`：冻结源代码、固定超参数和原选中状态。
- `results/n45/GATE_A_DECISION.json`：所有门槛逐项决定。
- `results/n45/GATE_A_COMPARISON.csv`：逐域完整任务对照。
- `results/n45/*/HORIZON_METRICS.csv`：每个未来坐标的指标及支持。
- `results/n45/ALL_PAIRED_GAIN.csv`：逐电池配对收益。
- `results/n45/COMPUTE_LEDGER.csv`：原训练、恢复和分析成本，类别有重叠不可直接重复相加。
- `results/n45/PARAMETER_GRAPH_COUNTS.csv`：逐参数loss连通性及numel。
- `report/n45/figures`：Python图表、源数据、导出检查；单seed，不伪造置信区间。

Gate失败不代表检索理论无效，也不授权更换key/alpha、启动PCGrad等另一架构。N45尚未提供独立CCF B/A算法收益证据。
