# T1 三种子确认与域内置换控制修正

## 协议与完成范围

锁定 RAW V/I/Q + SOH、GlobalConv、4 层 Transformer、原始 direct head，只改变预测坐标。四个 development folds 为 HUST、ISU_ILCC、RWTH、MATR；seeds 为 42、2024、3407。指标是每个 fold 的 source-validation dataset-macro MAPE，再对四折取均值；**不是 held-out target test 指标**。

复用 seed 2024 的 A0/A1 共 8 个完整结果，不重跑。新增 A0/A1 为 16 fits，A2 域内置换为 12 fits，共 **28 个新增 fits、36 条汇总结果**。A2 三种子运行是对新控制的确认性扩展，旧 global permutation A2 不进入本次汇总。

三组采用相同模型初始化、参数量 807652、AdamW、LR=0.0003、weight decay=0.0001、batch=32、40 epoch 上限、patience=10、gradient clip=1。所有共同训练 epoch 的样本顺序 hash 相同；实际运行 epoch 数允许按同一 early-stop 规则不同。未保存 checkpoint。

## 结果

| Seed | A0 absolute MAPE (%) | A1 true anchor MAPE (%) | A2 within-domain MAPE (%) | A1 相对 A0 改善 (百分点) |
|---|---:|---:|---:|---:|
| 42 | 1.794741108 | 1.779189962 | 3.499780704 | 0.015551146 |
| 2024 | 1.827310993 | 1.757861110 | 3.654496887 | 0.069449883 |
| 3407 | 1.816071779 | 1.702356925 | 3.482601870 | 0.113714854 |
| 三种子均值 | 1.812707960 | 1.746469332 | 3.545626487 | 0.066238628 |

A1 在 3/3 seed 的四折均值上优于 A0，逐 fold-seed 则为 **9/12** 正向；A1 相对 A2 为 **12/12** 正向。seed 2024 A0 的四折指标逐项复用并保持 exact reproduction gate PASS。

## 控制与审计

A2 在各 canonical dataset 内单独对 source-train 和 source-validation 做确定性 derangement。复算 donor map 与运行期 permutation hash 一致，每域 donor index multiset 和 anchor multiset 精确保留，无跨域、跨 split 或 target domain donor；所有 size>=2 域的 fixed points 均为 0。本次 singleton 域记录数为 0。

`within_domain_donor_maps.csv` 提供可复核 source/donor 索引；原始数据未修改。该控制是使用 source-validation 可观察输入 anchor 的诊断性置换，不是实际部署预测器。

运行后的工程修正仅涉及完成计数、aggregate-only 入口与 hash 元数据。运行时锁文件原文单独保存在 `audit/T1_MULTISEED_EXECUTION_LOCK.json`；A2 当时未写入的 lock hash 在完成后记录，并明确标记，不能冒充运行时已落盘证据。旧 2024 artifacts 保持原样。

## 结论、优势与风险

**本轮三种子 development 结果支持 true-state anchor 的平均预测增益，并排除了仅保留 dataset-level anchor distribution 就能获得同等收益的解释。** 置信度：对已完成结果和工程匹配为高；对跨域普遍有效性为中。

优势：同一成熟 raw backbone、相同参数与优化规则、三种子、域内 marginal-preserving 控制，使 battery correspondence 的比较更可解释。

风险：只有四个 development folds；seed 42 均值增益较小，fold-seed 增益不一致。未做 outer LODO test 或统计显著性检验，不能宣称普遍泛化或理论机制已被唯一证明。source-domain risk std 均值由 A0 的 0.686778 增至 A1 的 0.705109，不能把此结果解释为 source-domain risk dispersion 改善。

## 复核入口

- 正式训练：`python scripts/run_t1_multiseed_within_domain.py`（会重新训练新增 fits）
- 仅汇总：`python scripts/run_t1_multiseed_within_domain.py --aggregate-only`
- 审计与报告：`python scripts/audit_t1_multiseed_within_domain.py`（不训练模型）
- 配置：`configs/T1_MULTISEED_WITHIN_DOMAIN_LOCK.json`
- 完成标记：`results/t1_multiseed_within_domain/T1_MULTI_SEED_COMPLETION.json`
- 审计：`audit/T1_MULTISEED_WITHIN_DOMAIN_AUDIT.json`

## 拓展思考与下一步

当前通过的是预测坐标确认门槛。后续如验证 state-conditioned queries 与 history cross-attention，应作为独立架构实验并保留本轮 A1 坐标作为 matched baseline；不能将新 decoder 的收益自动归因于 anchor。
