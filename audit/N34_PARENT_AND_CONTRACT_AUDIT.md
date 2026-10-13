# N34 父协议与数据合同审计

状态：**PASS（N34 为 source-internal nested development 审计）**。

## 父提交与范围

- 父分支：`codex/n33-input-representation-audit`。
- 父提交：`ec395946db8a97bb0e993149b6a8f4b774f08646`，本分支从该提交创建。
- 本轮不打开 outer test；四个任务只移除 outer 域，并将 inner 域从 train/val、归一化和选择中隔离。
- 原始 corpus 仅在本机未跟踪路径使用，不写入 Git。

## 逐项合同确认

| 项目 | 实际确认 | 证据 |
|---|---|---|
| 可见历史 | `SOH_1:100` 与合法 `V/I/Q/normalized_coordinate` | `run_n1a_input_attribution.py` 的 Dataset 与 `run_n14_source_holdout_coordinates.py` |
| 曲线张量 | `[battery,100,4,300]` | P0 输入审计四个 task 的实际 shape |
| 第四通道 | normalized coordinate，不解释为 SOC | N32/P0 继承报告与数据字段审计 |
| 锚点 | `soh_prefix[99]` | N32 Dataset 明确复制为 `anchor_soh` |
| 目标起点 | target index `100`，query index 由 `n6.QUERY_INDICES` 生成 | N6 query 定义与 P0 runtime audit |
| 单位 | `real_soh = 0.8 + 0.2 * encoded_soh` | `n1.metric_rows` 与 P0 probe/metric code |
| 缺失标签 | 只用 `trajectory_mask` 评分/损失 | `n1a.query_targets`、`n6.masked_loss` |
| EOL | 仅作为有效 mask，不作为 query scale | N34 lock 与 P0 validity audit |
| future leakage | P0 特征只来自前100圈；标签仅作诊断监督 | P0 script 与 validity JSON |

## P0 前置结果

`P0_INPUT_VALIDITY_AUDIT.json` 为 `PASS_WITH_BLOCKED_H0_LATENT`：四个 source-internal task 的 outer 移除、inner 不重叠、anchor 可观测和张量合同均通过。父分支没有保存 H0 选定 checkpoint/state，因此 frozen-H0-latent probe **BLOCKED_NO_CHECKPOINT_ARTIFACT**；没有用随机或未训练 encoder 代替。

## 代码哈希

| 文件 | SHA256 |
|---|---|
| 文件 | SHA256 |
|---|---|
| `configs/N34_INFO_DYNAMICS_BATCH_LOCK.json` | `7d802c5c7599743d548d831beefcc1bd82a06a3dfd2b5cc6500c5d838a669a25` |
| `scripts/run_n14_source_holdout_coordinates.py` | `ca4377cdabef17be8e256423729013a0e72df3b4ca6bfb777e82b0881ca2668d` |
| `scripts/run_n1_candidate_screen.py` | `5db9532f579bf74fe7d3117689280b3534c05d2514d7784e198bc8cbf8b3d32b` |
| `scripts/run_n1a_input_attribution.py` | `ac165b1d8c749db4f7cef5ecff8a233db005c244caf9c6757280b8fc2a390734` |
| `scripts/run_n6_factorized_decoder.py` | `b94850d358d4bc33f31ba5f7e780464964c0a6a2c52cc2ddc15b745094ae2da2` |
| `scripts/run_n7_pretraining_audit.py` | `bc7e8a03b3b78f5840995a9a90c5951d7f2424cecf9bbcf27bf1e7e28eac6b39` |
| `scripts/run_n33_input_representation.py` | `a95066af58db0b8c90d2a9047263fe1a16691f8dcf86ff53ff193245dffb4d6d` |
| `src/models/n33_input_representation/model.py` | `4e576638a3e620a5437ec600177001ffbac3fe97cbdc14f17d846f3291ca0ca7` |
| `src/models/n34_info_dynamics/model.py` | `021895612eb9838885eab1b90c51e3258132d50553106f8ea3ae434675763176` |
| `scripts/run_n34_p0.py` | `a44f5bcdc6cf68614962eaf112be6678d49fcedf8a9b1a98134ff0c5d6f91dda` |
| `scripts/run_n34_batch.py` | `c3e17224ee4a30bde432397c56e5d1c3fa4807c45d1e9755eabcd157870f1a0f` |

## 审计结论

P0 可以继续进入预注册 P1。H0 latent 诊断是证据缺口，不能被宣传为“当前编码器丢失信息”的证据；若后续需要该结论，必须先从同一父协议补充带 state_dict 的 frozen-H0 artifact。

