# MS0 + MS1 Random-Stage / Anytime BDTF

## Protocol

一个 shared RAW+SOH GlobalConv + Transformer + direct anchored 128-output 模型。K=25..100 均匀采样；独立 gap 分层 pair 用于 consistency。16-stage 固定评估，76 个整数 cutoff 的 selected-state audit。

prediction loss 只使用 uniform-K 视图；D0/D3 均计算相同三视图，初始 hash 与 schedule hash 相同。optimizer/budget/selection 完全匹配，lambda_c=0.1，不搜索权重。

前 100 cycles 的 canonical target mask 原本关闭；新协议将已存在真实 SOH 按 cycle mask 恢复，再仅评分 K+1..EOL。128 个输出的物理 query 网格随 K 移动，首点严格为 cycle K+1，未使用 EOL 缩放。K 本身通过 prefix mask 和 query 网格表达，没有新增参数。

该协议与固定四阶段 MAST1/固定 K100 的数值不可跨协议排名。source-validation 同时用于 selected checkpoint 与开发审计，outer target/test 未评价。

## Results

| Cell | Anytime MAPE (%) | C integer76 (pp) | C dense16 (pp) | C equal gap-bin (pp) |
|---|---:|---:|---:|---:|
| D0_randomK | 1.717932 | 0.454102 | 0.498159 | 0.549027 |
| D3_randomK_consistency | 1.762294 | 0.451889 | 0.495144 | 0.545454 |

### Fold averages over 3 seeds

| Fold | D0 (%) | D3 (%) | D0-D3 gain (pp) |
|---|---:|---:|---:|
| HUST | 1.647425 | 1.649944 | -0.002519 |
| ISU_ILCC | 1.617867 | 1.707432 | -0.089565 |
| RWTH | 1.908479 | 1.988265 | -0.079786 |
| MATR | 1.697956 | 1.703536 | -0.005580 |

### Seed averages over 4 folds

| Seed | D0 (%) | D3 (%) | D0-D3 gain (pp) |
|---|---:|---:|---:|
| 42 | 1.685597 | 1.767297 | -0.081700 |
| 2024 | 1.687370 | 1.714276 | -0.026906 |
| 3407 | 1.780828 | 1.805310 | -0.024481 |

## Gates

MS0 descriptive audit: {"median_run_battery_spearman": 0.044513805522208884, "mean_run_battery_spearman": 0.07227785493836981, "positive_spearman_runs": 7, "mean_within_domain_centered_spearman": 0.1863704968153269, "mean_D0_integer_C_pp": 0.4541015376647313, "directional_pass": true}

MS0 的 directional_pass 仅代表预注册的描述性均值符号为正。mean battery-level Spearman=0.0723，median=0.0445，只有 7/12 runs 为正；这不足以把 C 宣称为稳定、强预测缺陷。去除 domain 均值差异后的平均 Spearman=0.1864，仍只是描述性诊断。

MS1 preregistered gate: {"overall_mape_improved": false, "positive_seed_means": 0, "positive_fold_means": 0, "overall_integer_C_improved": true, "overall_gap_equal_C_improved": true, "positive_fit_pairs": 6, "mean_gain_mape_pp": -0.04436242462974005, "pass": false}

**Decision: STOP_TASK_TRANSITION: do not implement PRST or rerun baselines**

## Advantages and limitations

优势：random-K prediction risk 与 gap-stratified consistency risk 分开估计；三 seed、四 fold、固定 16-stage 与 all-integer audit 可复核；没有新网络模块或权重搜索。

风险：strict agreement 可能抑制新增观测的合法 revision；C 与 error 共用预测值，并存在三角不等式关联，所以相关性不是因果机制证据。selected-state point-C 诊断只覆盖有至少一个 200/300/500/1000/2000 真实 target 的电池，coverage 已记录；完整 anytime MAPE 则覆盖所有 source-val 电池。固定 target-cycle 跨电池 EOL 可用性不同。

严格地，C=|forecast_a(t)-forecast_b(t)|；transport 中真实的 anchor 增量会抵消。因此严格 consistency 强迫不同信息量下的绝对预测一致，并不是所有合法 forecast revision 都应为零。MS2 的 new-evidence gate 未在本轮执行。

新任务同时恢复了 early future target mask、移动输出 grid 并采用 uniform-K prediction risk；它与旧四-stage 协议不是只改变 K 的 matched 对照。因此本轮可以否定该指定 random-stage 协议下的 D3 gain，不能归因成“随机 K 单独导致旧机制失败”，也不能否定所有 anytime forecasting 或其他 regularizer。

置信度：当前数值/匹配审计高；能否泛化到 outer unseen domains 低，尚未测试。没有运行 baseline 大表、innovation 网络或 PRST。

## Artifacts

`results/ms01_anytime_bdtf/MS01_ARTIFACT_AUDIT.json`, `MS01_DECISION.json`, `paired_contrasts.csv`, `summary_by_fold.csv`, `summary_by_seed.csv`, `C_error_association_by_run.csv`, `consistency_by_target_gap.csv`, `anytime_curve.csv/png/svg`。各 run 保留 compressed selected query diagnostics、hash、训练及采样日志；没有保存 .pt 或临时探索 checkpoint。
