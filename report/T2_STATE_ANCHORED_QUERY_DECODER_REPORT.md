# T2 State-Anchored Query Decoder matched screening

## 实验定义

本轮固定 T1 A1 的 RAW V/I/Q + SOH、GlobalConv、4 层 Transformer、source-validation 选择规则和训练预算，只比较 decoder。B0 是已完成的 T1 A1；B1 使用

\[q_h=e_h+e_s+\operatorname{FiLM}(e_h,e_s),\qquad \hat Y=S_K+D(q_h).\]

B1 不做 token-level history readout。B2 在完全相同的 state-conditioned query 上加入一次

\[Z_h=\operatorname{CrossAttn}(q_h,H_{1:K},H_{1:K}),\qquad \hat Y=S_K+W_oZ_h.\]

本轮没有加入 multi-scale、MoE、Mamba、physics loss 或 auxiliary supervision。B0 四折直接复用 T1 seed 2024 A1，不重复训练；B1/B2 新增 8 个 fits。

## 四折 source-validation 结果

| Fold | B0 current A1 (%) | B1 state-conditioned query (%) | B2 + history cross-attention (%) |
|---|---:|---:|---:|
| HUST | 1.687502513 | 2.587811127 | 1.973072448 |
| ISU_ILCC | 1.700294070 | 2.877379270 | 1.988998241 |
| RWTH | 1.973151544 | 3.054549252 | 2.192816759 |
| MATR | 1.670496312 | 2.535554465 | 2.061605419 |
| 四折均值 | 1.757861110 | 2.763823528 | 2.054123217 |

相对均值：B1 比 B0 **增加 1.005962419 个百分点**；B2 比 B0 **增加 0.296262107 个百分点**；B2 比 B1 降低 **0.709700312 个百分点**。B2 虽然明显优于 B1，但仍未超过当前 A1，因此本轮决策为 **NO_DECODER_GAIN**。

## 匹配审计

- 4 个 B0 结果来自 `results/t1_target_coordinate_matched/A1_true_anchor/*/seed2024`，没有重新选择或重新训练。
- 每个 fold 的 B1/B2 backbone 初始 hash 与 B0 相同，split hash、AdamW 超参数和 DataLoader source-order hash 在共同 epoch 上一致。
- B1/B2 都没有访问 outer test 或 target label；没有保存 checkpoint。
- B2 只比 B1 多一个 history cross-attention；没有引入其他机制。

## 结论、优势与风险

**当前证据不支持把这个 State-Anchored Query Decoder 作为 A1 的独立改进。** B2 相比 B1 的改善说明 history retrieval 对这个新 query 是有帮助的，但它仍不足以弥补相对当前 A1 direct decoder 的性能损失。

优势：本轮把“state-conditioned query”和“history cross-attention”拆开，能够区分 query 构造与 history retrieval 的贡献；匹配审计通过，且没有引入目标域信息。

风险：本轮是 seed 2024、四个 development folds 的 screening，不是 multi-seed 或 outer LODO confirmation。B1 的 query-only 定义严格不读取 token-level history，性能较差部分反映了历史信息被移除的代价；因此不能把 B1 的失败单独解释为 state conditioning 有害。B2 的新增参数量也高于 B0，结果不是参数量完全相等的比较。

置信度：对本轮四折 source-validation 结果和工程匹配为高；对跨 seed、跨 held-out domain 的结论为低到中。

## 文件

- 配置：[configs/T2_STATE_ANCHORED_QUERY_DECODER_LOCK.json](configs/T2_STATE_ANCHORED_QUERY_DECODER_LOCK.json)
- Runner：[scripts/run_t2_state_anchored_query_decoder.py](scripts/run_t2_state_anchored_query_decoder.py)
- 汇总：[results/t2_state_anchored_query_decoder/summary_by_cell.csv](results/t2_state_anchored_query_decoder/summary_by_cell.csv)
- 审计：[audit/T2_STATE_ANCHORED_QUERY_DECODER_AUDIT.json](audit/T2_STATE_ANCHORED_QUERY_DECODER_AUDIT.json)

## 拓展思考

下一步不应直接堆叠更复杂 decoder。若继续研究，应先做一个严格的 pooled-history matched B1，或把 B2 的 decoder 参数预算压回与 A1 接近，再决定 cross-attention 的负增益是否来自容量/优化不匹配。当前最稳妥的模型仍是 T1 A1。
