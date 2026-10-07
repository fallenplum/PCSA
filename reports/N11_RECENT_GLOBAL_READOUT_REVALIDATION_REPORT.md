# N11：Recent / Global Readout 严格复验

## 目的

N4 的旧结果来自不同 checkpoint 与协议，不能直接与当前 H0/T1 三种子结果合并。本实验在当前 H0/T1 协议下，重新审计 recent/global history readout 是否有独立增益。

## 锁定协议

- 4 个 development folds：HUST、ISU_ILCC、RWTH、MATR。
- 3 个 seeds：42、2024、3407。
- 36 个新拟合 + 12 个 H0D0 精确复用行。
- 主干保持 `RAW+SOH -> GlobalConv -> 4-layer pre-norm Transformer -> masked mean -> direct anchored head`。
- R1/R2/R3 只增加同结构的 512->64->128 residual readout adapter；adapter 输出层零初始化。
- H0 参数量 807,652；候选总参数量 848,804；训练、source-validation 选择、DataLoader 顺序与 H0 对齐。
- 未访问 outer test，未使用目标域标签，不保留 checkpoint 或预测数组。

## Cell 定义

| Cell | 读出内容 |
|---|---|
| R0 | 精确复用 H0D0 |
| R1 | `[s_global, s_global, s_global, s_global]`，global-only capacity control |
| R2 | `[s_global, s_50, s_25, s_K]`，recent/global summary |
| R3 | `[s_global, s_50-s_global, s_25-s_global, s_K-s_global]`，recent/global contrast |

## 结果

MAPE 越低越好；gain 定义为 `H0 - candidate`，正值表示候选更好。

| Cell | 3-seed 平均 MAPE (%) | seed 间标准差 (%) | 相对 H0 增益 (pp) | 正配对数/12 | 正 seed 均值/3 | 正 fold 均值/4 |
|---|---:|---:|---:|---:|---:|---:|
| R0 H0D0 | 1.746469 | 0.032385 | 0 | - | - | - |
| R1 Global control | 1.792772 | 0.017114 | -0.046302 | 3 | 1 | 1 |
| R2 Recent summary | 1.782927 | 0.017849 | -0.036458 | 4 | 1 | 1 |
| R3 Recent/global contrast | 1.827568 | 0.019897 | -0.081099 | 2 | 0 | 1 |

R2 的 fold-level gain 为：HUST +0.069618 pp、ISU_ILCC -0.122900 pp、RWTH -0.039527 pp、MATR -0.053022 pp。R2 相对 R1 的平均差也为负，未满足 `R2 > R1`。

## 完整性与审计门

- 48/48 行完成；36/36 新拟合完成。
- 所有候选 fit 的 core initial hash 与配对 H0 一致。
- 所有候选 fit 的零初始化输出差为 0.0。
- outer test 未访问；目标域标签未用于训练；未保留 checkpoint/预测数组。
- promotion gate：**FAIL**。均值增益、正配对数、正 seed 数、正 fold 数均未达到预注册阈值。

## 结论

在当前 H0/T1 三种子严格匹配协议下，recent/global readout 没有可重复的独立收益；R2 反而平均恶化 0.036458 pp。旧 N4 单种子正结果不能作为当前证据。Recent/global summary readout 不晋升为最终架构模块，相关分支停止扩展。

这次失败的解释优先级是：

1. **不是零初始化或主干不匹配问题**：identity gate 全部通过。
2. **不是单纯增加 adapter 容量带来的收益**：R1 global-only control 同样失败。
3. 现有 H0 masked-mean readout 已足够利用其压缩后的历史表示；将 recent token summary 直接旁路到 decoder 会造成跨域不稳定，尤其 ISU_ILCC。

后续架构探索必须先针对一个新的、可审计的 failure mode 设计，并继续采用 baseline-preserving、matched capacity、三种子和 fold-level gate；不再继续 recent/global readout 变体。