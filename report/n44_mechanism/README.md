# N44 机制后续交付

主报告：[N44_MECHANISM_REPORT.md](N44_MECHANISM_REPORT.md)。锁定方案：[PROTOCOL.md](PROTOCOL.md)。

## 范围

父提交 `bec8abd965c4ecc842f17308b47d2b5b4cf52296`；分支 `codex/n44-mechanism-followup`。
仅恢复原N44四内部任务的M0/M4/M6/M7、seed2024选中状态并作诊断，16/16选中SHA及逐epoch源验证/样本顺序一致。
没有新架构、选模、外层评估或训练三种子结论；没有修改旧N44。

结果目录为 `results/n44_mechanism`。全局与逐run `DONE.json`、`REPLAY_VERIFICATION_MATRIX.csv`、锁文件和交付manifest共同提供复核链。图表数据位于本目录 `figures/source_data.csv`，Python绘制，PNG/SVG/PDF均保留，`figures/QA.json`保存数值和导出校验。

## 复现

使用原N44环境、原BatteryLife canonical corpus和原split文件；它们属于外部数据依赖，不纳入Git。原路径与SHA见原N44锁文件、原run manifest及本次 `configs/N44M_LOCK.json`。不要对新副本重新运行 `prepare_n44m.py` 覆盖锁文件。

Windows PowerShell中使用原环境Python（本机 `D:\Anaconda\envs\tslib\python.exe`），工作目录为本分支仓库根：

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
python scripts/summarize_n44m_existing.py
python scripts/audit_n44m_semantics.py
python scripts/run_n44m_replay.py
python scripts/finalize_n44m.py
python scripts/plot_n44m.py
python scripts/check_n44m_figures.py
python scripts/package_n44m.py
```

请将 `python` 解析到原Torch/CUDA环境。GPU重放默认顺序执行；已完成且hash一致的run会跳过。单项恢复可用 `--task-index 0 --cell M0`（task索引由锁文件定义）；`run_n44m_independent.py`只是可选独立队列，不增加统计样本。要真正重算已交付run，请在另一个独立checkout中使用空的结果目录，保留本交付原件；不混用新生成的锁文件。

原实验没有持久化checkpoint，因此完整机制复现需要重新训练至锁定epoch，在RAM中核对选中SHA，然后做干预。权重、优化器、原始曲线和大表示数组均不保存；不提供可下载预训练模型。

## 解释边界

重训消融不等于同权重推断干预；CKA不等于互信息或因果冗余；局部source-train梯度不等于训练全程更新；域内错配是批次诊断而非部署方法。输入分布差异和误差相关不定位唯一根因。所有负结果和逐域差异均保留。
