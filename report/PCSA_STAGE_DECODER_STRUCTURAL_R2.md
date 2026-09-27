# PCSA Stage × Decoder Structural R2

状态：**COMPLETE**；reference=`NoExplicitODS-Ref`；outer test=`sealed`。

## Stage effect

定义按 prompt：`M+D-S+D`、`M+A-S+A`。验证 K100 MAPE 上正值表示 mean aggregation 较差、因此 StagePyramid 较好。

| Fold | Seed | Comparison | Effect (pp) |
|---|---:|---|---:|
| CALCE | 42 | M+D-S+D | -0.005515206 |
| CALCE | 42 | M+A-S+A | -0.154487838 |
| CALCE | 2024 | M+D-S+D | 0.042075803 |
| CALCE | 2024 | M+A-S+A | 0.299521242 |
| CALCE | 3407 | M+D-S+D | 0.170573749 |
| CALCE | 3407 | M+A-S+A | -0.116326532 |
| MICH | 42 | M+D-S+D | 0.037866853 |
| MICH | 42 | M+A-S+A | -0.196006299 |
| MICH | 2024 | M+D-S+D | -0.002881833 |
| MICH | 2024 | M+A-S+A | 0.397483570 |
| MICH | 3407 | M+D-S+D | 0.095212102 |
| MICH | 3407 | M+A-S+A | -0.135784816 |

- Mean `M+D-S+D`: 0.05622191139381908
- Mean `M+A-S+A`: 0.015733220838008027

## Matched anchor diagnostic

Dual-TrueAnchor 与 Dual-TrainMeanAnchor 使用同一个完整 DualCoordinate head；只改变 current-SOH anchor 信息。
- parameter matched: `True`
- mean `TrainMeanAnchor-TrueAnchor`: 0.31294616269086223

S+A/M+A 的 absolute-only functional ablation 保留同一 decoder class 但冻结并旁路 residual/gate 参数，因此按 prompt 不标记为 parameter matched；其结果仅作结构分解。
