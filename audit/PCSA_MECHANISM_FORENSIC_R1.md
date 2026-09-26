# PCSA Mechanism Forensic R1 — F0 审计

**审计边界。** 本文只记录取证事实；旧 60-cell 结果全部保持 `PROVISIONAL / QUARANTINED`，不作为机制结论。审计在隔离工作树 `codex/pcsa-forensic-r1` 完成，HEAD=`99100a60ce50b3402676d4b50faf39f928063cef`。F0 未训练、未运行新拟合、未改变原工作树。

## F0.1 Git / worktree provenance

| 检查 | 结果 |
|---|---|
| `git status --short` | clean（创建审计文件前） |
| branch | `codex/pcsa-forensic-r1` |
| HEAD | `99100a60ce50b3402676d4b50faf39f928063cef` |
| 历史执行清单 commit | `43071587a34a39ef688d0e7465d2018d37dd4d99` |
| `git reflog -n 30` | 仅显示工作树初始化/HEAD reset，无旧机制工作树指针 |
| `git fsck --lost-found` | 找到 1 个 dangling commit（`9d8df912…`，为 baseline runtime 优化，不含机制源）及 11 个 dangling blob；未找到可证明的旧机制 commit |
| stash / backup branch | 未发现可用于绑定旧机制运行的记录 |

旧机制源码的可见候选有两份：clean commit 源码，以及原工作树当前未提交源码。原工作树未提交 `model.py`/`probe.py` 确实包含机制参数，但旧 `run_manifest.json` 没有源码 SHA、blob、工作树状态或逐文件 mtime；因此只能认定为**候选源码**，不能证明 60 个 run 在执行时使用的字节完全相同。结论：`OLD EXECUTED SOURCE NOT FULLY RECOVERABLE`。

### 源码哈希

| 文件 | clean SHA256 / Git blob | 原工作树未提交 SHA256 / Git blob | 结论 |
|---|---|---|---|
| `src/models/moirai_battery_adapter/model.py` | `ae5091a5…c86289` / `872e4b62…e2bd2` | `218e74a0…a099436` / `1be518f4…e7c4df` | 两份不同；dirty 候选多 4,187 bytes |
| `scripts/run_moirai_battery_adapter_probe.py` | `6ee91722…f36080` / `81a426fd…b116fe6` | `5d4bccc1…22b0d9` / `7f2779f1…b1166a` | 两份不同；dirty 候选多 2,973 bytes |
| `tests/test_pcsa_core_mechanism_v1.py` | `bc1a309b…91265cb` / `18dae8c8…0be2bd2` | 相同 | 测试已提交 |
| `tests/test_mechanism_ablation.py` | `b19d178e…2f5eab` / `a2904189…660cdfa6` | 相同 | 测试已提交 |
| `scripts/run_pcsa_core_mechanism_v1.py` | `b8865063…c092089e` / `d1add6d7…80b4fe9` | 相同 | runner 已提交 |

## F0.2 CLI provenance

对 clean checkout 执行 `python scripts/run_moirai_battery_adapter_probe.py --help`，以下参数均不存在；对原工作树未提交候选存在：

| 参数 | old runner log | executed source（可证明性） | current clean source | verdict |
|---|---:|---|---:|---|
| `--pattern-mode` | 出现 | dirty 候选存在，但未写入 manifest hash | 不存在 | **provenance gap** |
| `--state-modulation-scope` | 出现 | dirty 候选存在，但未写入 manifest hash | 不存在 | **provenance gap** |
| `--state-feature-mask` | 出现 | dirty 候选存在，但未写入 manifest hash | 不存在 | **provenance gap** |
| `--use-state-summary` / `--no-state-summary` | 出现 | dirty 候选存在，但未写入 manifest hash | 不存在 | **provenance gap** |
| `--selection-metric` | 出现 | clean/dirty 均存在 | 存在 | 参数本身可追溯 |

## F0.3 API / test provenance

clean checkout 运行：

```text
pytest -q tests/test_pcsa_core_mechanism_v1.py tests/test_mechanism_ablation.py
5 failed, 2 passed
```

失败原因是测试向 `DegradationConditionedBlock` 传入 `state_modulation_scope`、向 `MoiraiBatteryAdapter` 传入 `pattern_mode` 等参数，而 clean commit API 没有这些参数。原工作树 dirty 候选上此前可通过的测试不能替代 clean checkout 证据。因此判定：`REPRODUCIBILITY FAILURE`。

## F0.4 旧结果完整性抽查

抽查固定 fold `CALCE/HUST/MICH/Stanford_2`，每个检查 `NP-NoState/NP-ModOnly/NP-Both`。12 个目录均有 runner log、manifest、summary、training history、validation context metrics，runner `returncode=0`，test 为 `sealed_not_evaluated`。特征 SHA 与 fold 内一致，split counts 有记录；执行清单均写 `git_commit=4307158…`、`selection_metric=mape_percent`。

发现的完整性限制：

- 12/12 目录均没有 `best_model.pt` 或逐 epoch checkpoint；只有训练曲线，因此不能把历史的 K100 重新选择 epoch 恢复为可评估模型。
- manifest 没有 `source_hashes`、`config_hash`、参数量；不能将运行绑定到实际源码字节，也不能完成参数预算审计。
- `NP-Both` 的部分 summary 没有逐 context K100 值（例如 CALCE），虽然总体曲线存在，说明旧结果记录格式并不完全一致。
- 旧 runner 命令明确使用 `selection_metric=mape_percent` 的默认路径；这与当前主指标 K=100 不一致。

## F0 结论（CONFIRMED FACT）

1. clean checkout 不能复现上一轮机制 CLI/API，测试 5/7 失败。
2. 旧 60-cell 结果记录的执行 commit 与机制参数源码不一致；机制参数只在未提交候选中可见，源码哈希未被记录。
3. 旧结果使用 all-context `mape_percent` 选 best epoch，而不是 K=100 选择；test 保持 sealed。
4. 旧结果没有逐 epoch checkpoint，离线 policy 重选不能恢复为 test 评估。
5. 旧结果及已有机制结论继续保持 `PROVISIONAL / QUARANTINED`。

## LIKELY EXPLANATION / UNRESOLVED

**LIKELY EXPLANATION：** 机制参数、summary/pattern 开关和 K100 汇总是在未提交工作树中加入并运行，随后只提交了部分测试/runner；这可以解释 CLI/API 不一致，但不能证明所有 60 个 run 的实际源文件都相同。

**UNRESOLVED：** 旧运行时的完整源字节、每 epoch checkpoint、真实参数量、RNG 调用路径仍无法从现有 artifacts 证明。

## F0 gate

F0=`COMPLETE`。下一 gate 是 F1 离线 checkpoint policy 审计；由于旧 checkpoint 缺失，F1 的两个 fold 重跑必须在 F2 修复 clean source 后重新执行，不能用旧目录冒充。
