# PCSA F8/F9 Duplicate-Config Forensic R2

> R0 是只读审计，不重新训练。结果用于决定是否进入 R1 exact-repeat gate。

## 结论

- 标准化后的实际执行参数（feature、seed、optimizer、模型开关、K100 选择、split counts、物理统计量）没有发现足以解释 gap 的差异。
- 两个 pair 的 `git_commit` 存在差异；model/probe/source hashes 和 feature SHA 在 pair 内一致。该 provenance 差异不能被忽略，但当前没有证据表明它改变了执行代码。
- 历史 run 没有记录 Python、Torch、CUDA、cuDNN、GPU driver、CUBLAS workspace、TF32、AMP 和电池 ID 列表，因此无法从现有 artifact 证明运行环境相同。
- R0 状态：`DUPLICATE_CONFIG_NOT_ACTUALLY_IDENTICAL`（provenance 层）；执行参数层决定：`PROCEED_R1_UNEXPLAINED_EXECUTION_GAP`。

## Pair 审计

| Fold | 标准化执行参数 | provenance | 下一步 |
|---|---|---|---|
| CALCE | 一致 | 存在差异 | PROCEED_R1_UNEXPLAINED_EXECUTION_GAP |
| MICH | 一致 | 一致 | PROCEED_R1_UNEXPLAINED_EXECUTION_GAP |

## 证据边界

本报告没有把历史 validation MAPE gap 当作配置差异。由于历史环境 fingerprint 不完整，R1 必须在新 Python process 中连续独立运行，并记录 initialization、sampler、batch、forward 和 optimizer-step fingerprint。

详细 canonical fingerprints：`audit/PCSA_F8_F9_RUN_FINGERPRINTS_R2.json`。
