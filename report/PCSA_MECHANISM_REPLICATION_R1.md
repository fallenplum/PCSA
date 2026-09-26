# PCSA Mechanism Replication R1

## 状态

这是 F0–F2 修复阶段报告。旧 60-cell 结果继续标记 `PROVISIONAL / QUARANTINED`。F1.2 的 CALCE/MICH policy 诊断已完成，外测集保持 sealed。

## 已确认

- clean checkout 在修复前机制测试为 5 failed / 2 passed，原因是测试与未提交机制 API 不一致。
- 旧 run manifest 统一记录执行 commit `43071587a34a39ef688d0e7465d2018d37dd4d99`，但该 commit 不含机制 CLI；机制参数只见于原工作树未提交源码，旧 run 未记录源码 SHA。
- 旧运行使用 all-context `mape_percent` 选 best epoch。60 条 history 中 59 条可做 K100 离线重选，all-context 与 K100 只有 24/59 相同，35/59 不同；旧 checkpoint 不存在，不能重算 test。
- 修复后的 API 支持真实 11D pattern-off conditioner、可移除 summary fusion slot、显式 state modes，并把 K100 selection metric 贯通 runner/manifest。

## 尚未宣称

- F1.2 policy 诊断尚未完成。
- F4 matched state controls 尚未开始；尚无 battery-specific state information 的独立贡献结论。
- F5/F6/F8/F9 均被 gate 阻断，不能报告 Attention/FFN、Stage/Dual 或 latent delta 的机制效果。

## 验证

```text
pytest -q tests/test_pcsa_core_mechanism_v1.py tests/test_mechanism_ablation.py
9 passed
python -m py_compile …
PYCOMPILE_OK
```

优势是修复保持模块结构和旧 checkpoint 兼容路径，风险是新 matched controls 仍需要真实训练验证 source-train mean/shuffle 的端到端行为。


## F1.2 policy diagnostic

同源码 pair 已完成：CALCE all-context epoch 24 vs K100 epoch 40；MICH all-context epoch 31 vs K100 epoch 24。CALCE 的 all-context 选择使 validation K100 高 0.04243 pp，MICH 则低 0.00726 pp；这只是诊断，不能当作机制效果。
