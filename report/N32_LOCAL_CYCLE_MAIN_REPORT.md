# N32 Local Cycle Information Attribution

## 一页决策摘要

**决策：`N32_STOP_AFTER_P2`。** P0、P0.5、P1 和 P2 的工程与数据隔离门均完成；P1 的 C4（首五圈相对 V/I/Q + K5 跨周期局部混合）在四个 source-internal task 上通过预注册筛选，但三种子 P2 没有稳定复现：相对 B0 的 12 个 task×seed 配对仅 8 个改善，平均 +0.0742 pp，低于锁定的 +0.08 pp；相对 C3 的 temporal 必要对照仅 +0.0102 pp。**因此 N32 不能宣称局部相对+跨周期机制已经成立，也不运行 outer LODO。**

P0 的输入事实支持“canonical 曲线中存在可测局部变化”，但固定 300 点是采样坐标，不保证跨数据集对应同一 SOC 区间；I 通道 float16 差分零值率最高。P1 的 C4 增益主要由 seed 2024 的 RWTH→Stanford_2 task 拉动，seed 42 反向，说明该收益不足以成为论文级稳健机制证据。

## 1. 固定协议与 B0 身份

- 分支：`codex/n32-local-cycle-information-attribution`。
- 父远端 N31 commit：`2a6b77917955a1632d9f46c2be7391b1e24fd81d`；本地实现父 commit：`1f037ca4a48060f339a2c00309c72d977afc09f7`，差异已写入 lock。
- 输入：`N1A-V4_SOH_RAW`，`[B,100,4,300]`，通道 `[V,I,Q,normalized_coordinate]`；固定 128 query、5000 horizon，encoded SOH100 anchor 只加一次。
- B0：原 `GlobalConv/CycleEncoder → 4-layer pre-norm Transformer → masked mean → direct head`，没有新分支。
- C1/C2/C3/C4：只在 CycleEncoder token 与原位置/Transformer 之间加 LocalPatchCycleEncoder；优化器、loss、batch、epoch、patience、source-validation 选模和 inner one-shot 评估完全一致。
- 四个 source-internal tasks：HUST→ISU_ILCC、ISU_ILCC→MATR、RWTH→Stanford_2、MATR→Tongji；outer target 在构造数据前移除。

## 2. P0 与 P0.5

P0 状态为 **PASS**。统计使用 520 个去重 source-train 电池、10 个 canonical 域、固定 15×20 patch。第四通道与 0–1 等距位置网格一致，不能称为实测 SOC。float16 减法后的平均零差分率：V `26.46%`、I `68.87%`、Q `3.58%`；先 cast float32 再减的对应值：V `17.35%`、I `53.13%`、Q `1.48%`。这只是量化审计，不代表 float32 恢复了原始信息。

P0.5 状态为 **PASS**：C1–C4 初始化输出与 B0 最大差异 0；共享主干 hash 一致；K1 对半径 2 的相邻周期无直接响应而 K5 有响应；DELTA 对公共平移严格抵消；零初始化末端投影的首阶梯度范数 `0.35997`；五个 cell DataLoader 顺序 hash 一致。

P1 完成后再核对 B0 的数值 reproduction gate：四个 task 的 inner MAPE 与 N31 C0 reference 的最大绝对差为 `0.0` pp，说明本轮 B0 不是沿用旧数字，而是同代码/同数据口径重训得到的精确复现。

## 3. P1 seed 2024

| cell | inner MAPE (%) | 相对 B0 (pp) |
|---|---:|---:|
| B0_SADT | 3.195469 | 0 |
| C1_ABS_K1 | 3.176541 | +0.018928 |
| C2_ABS_K5 | 3.203889 | −0.008420 |
| C3_DELTA_K1 | 3.192668 | +0.002801 |
| C4_DELTA_K5 | 2.988821 | +0.206648 |

C4 相对 B0、C2、C3 分别为 +0.2066、+0.2151、+0.2038 pp，四个 task 中分别 3/4、3/4、3/4 正向，故 P1 允许 P2。C1 和 C2 本身没有通过对应继续门，不能被包装成普遍的容量或 absolute temporal 增益。

## 4. P2 三种子确认

P2 新增 32 fits（B0/C2/C3/C4 × 4 tasks × seeds 42/3407），合并 P1 后每个主 cell 为 12 fits。

| 比较 | 平均 gain (pp) | 正配对 | 正 task 均值 | 正 seed 均值 | 最差 task gain |
|---|---:|---:|---:|---:|---:|
| B0→C4 | +0.074167 | 8/12 | 3/4 | 2/3 | −0.018011 |
| C2→C4 | +0.057977 | 8/12 | 3/4 | 2/3 | −0.019495 |
| C3→C4 | +0.010208 | 7/12 | 3/4 | 1/3 | −0.023004 |

主门要求 B0→C4 至少 +0.08 pp、9/12 正配对、3/3 正 seed 均值；必要 control 要求至少 +0.03 pp、9/12 正配对。两类门均失败，故 P2 状态为 `N32_STOP_AFTER_P2`。

## 5. 结果边界

- 这是 source-internal development evidence，不是新的 untouched outer test；不能与 N30 的 outer MAPE 混排。
- C4 的 P1 结果不是无效，但 P2 显示它依赖 seed/task：P2 中 seed 2024 平均 +0.2066 pp，seed 3407 +0.0272 pp，seed 42 −0.0114 pp。
- P2 中 C4 相对 C3 只有 +0.0102 pp，不能确认“relative + temporal”两因素的独立可归因增益。
- 局部分支没有 near-zero 工程坍缩：候选 selected state 的 local token norm / history norm 约 `0.020–0.072`，末端投影范数非零，首阶梯度审计通过；因此 P2 失败不能归因于分支未训练，而是泛化稳定性/机制增益不足。
- 没有训练新架构、没有 outer test、没有保留 checkpoint 或 dense predictions。

## 6. 最终建议

`STOP` 当前 N32 局部 patch attribution 路线。可以保留 C4 作为一个有条件的 source-internal exploratory signal，但在独立外测前不应称为最终模型或物理退化状态。下一次若继续，应先锁定新的问题（例如显式审计 canonical coordinate 的跨域语义或做预注册的外部验证），而不是继续增加局部分支复杂度。
