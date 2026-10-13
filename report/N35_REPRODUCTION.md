# N35 复现与恢复

在本分支仓库根目录执行。Python记录环境为D:/Anaconda/envs/tslib/python.exe。原始canonical corpus是外部只读数据，Git不包含GB级数据；cache/fold_corpora按固定outer划分生成，SHA见lock/manifest。

```powershell
D:/Anaconda/envs/tslib/python.exe scripts/continue_n35_reporting.py --stage all --resume --max-gpu-hours 48
D:/Anaconda/envs/tslib/python.exe scripts/summarize_n35_evidence.py --final
D:/Anaconda/envs/tslib/python.exe scripts/complete_n35_diagnostics.py
D:/Anaconda/envs/tslib/python.exe scripts/n35_interval_rate_probe.py
D:/Anaconda/envs/tslib/python.exe scripts/audit_n35_delivery.py
D:/Anaconda/envs/tslib/python.exe scripts/finalize_n35.py
D:/Anaconda/envs/tslib/python.exe scripts/render_n35_final_figures.py
```

必须使用序列化修复wrapper；直接原run_n35_batch.py会再次遇NumPy scalar JSON错误。恢复路径先检查完整工件SHA；208个已完成拟合和16条复用不重训、不再次inner forecasting评估。核心P3已有COMPLETE则不重做；额外诊断验证自己输出SHA后幂等返回。原runner会生成简版报告，最后finalize_n35.py恢复完整P2报告，render脚本修复排版。

pytest已经执行6项，记录在P0/TEST_EXECUTION.json；按需重新验证：pytest -q tests/test_n35_*.py。不得将本轮208次新训练说成224次新训练。

只有P3所需selected states保留在ignored .cache/n35_states，checkpoint SHA见manifest。Git克隆缺这些本地权重时应明示BLOCKED_NO_CHECKPOINT；需要真正重新训练并生成独立复现目录，不能用随机权重替代selected表示。缓存清理见LOCAL_CACHE_RETENTION.json。

代码与lock hash检查CODE_HASH_AUDIT.json；逐metric/初始化/DataLoader/scaler/macro重算见DELIVERY_AUDIT.json。正式指标、负例、训练历史、selected state hash和diagnostic probe保留。P3内域的probe评分是固定辅助诊断，不是重复选择forecaster或泄漏输入。
