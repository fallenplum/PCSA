# SMHT v0.1 / I01 复现入口

工作树：`D:/develop/patchtst/battery_ai/_smht_support_matched_worktree`；分支：`codex/smht-support-matched-trajectory`。Python：`D:/Anaconda/envs/tslib/python.exe`。原 N46 停止状态不改变。

## 训练前

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' scripts/prepare_smht.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/verify_smht.py p0
& 'D:/Anaconda/envs/tslib/python.exe' scripts/register_smht.py
```

prepare 只执行原包37项、本地38项测试和 source-only 审计；不拟合部署模型。register 拒绝覆盖已有执行锁，保存 dirty patch、源身份、原始统计、信息预算及40项全新 fit 账本。此后提交并推送执行锁，核对 PCSA 远端分支 SHA，再保存 `EXECUTION_REMOTE_RECEIPT.json`。运行器缺少有效回执会报错。

## S0 执行与交付

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' -u scripts/run_smht.py screen
& 'D:/Anaconda/envs/tslib/python.exe' scripts/run_smht.py status
& 'D:/Anaconda/envs/tslib/python.exe' -u scripts/replay_smht.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/verify_smht.py delivery
```

screen 串行完成全部40个 source-validation 选择，登记不可变 barrier 后才开始40个 selected 模型的正式 inner 评价和汇总。中断后使用相同 screen 命令，从每轮 atomic resume 的模型、AdamW、loader/CPU/CUDA/NumPy/Python RNG 恢复；已完成 SELECTED 需全部哈希匹配，不能静默重训。status 只读计数。

原始正式输出在 `results/smht/S0/{variant}/{task}/seed{seed}/`；五个分段每电池均保留，NA 不当零误差。`report/smht/S0_DECISION.json` 是门槛建议，`SMHT_S0_REPORT.md` 是程序生成的解释。replay 另作明确标注的确定性复核，不参与选模或门槛更新。delivery 验证40个完成、同数据次序、每batch单次AdamW更新、source选中epoch、selected/budget40/resume权重、all40 barrier、独立重放和全部轻量工件。

source-only缓存固定复用 `_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora`；缺失即停止，不重建。权重仅保留 `.cache/smht/S0/`，远端仅有哈希和文本/表格，不称为二进制远端备份。不要在训练后重新运行 prepare 覆盖训练前证据；直接使用 verify delivery 复核。重新训练必须新登记身份，不能覆盖本轮锁。

S1、第三seed、outer、Na/Zn、RAW支路和新数据均未由这些命令启动。四个内部域有历史开发暴露，新 split 不能抹去该事实。
