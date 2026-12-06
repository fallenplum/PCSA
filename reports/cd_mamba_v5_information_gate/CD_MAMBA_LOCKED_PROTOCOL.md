# CD-Mamba V5 精简版 Phase B 锁定协议 (`CD_MAMBA_LOCKED_PROTOCOL`)

## 1. Phase A 裁决驱动的精简边界
- 基于 Phase A（`CONDITIONAL -> GO-STATIC (Residual-Only)`；`GO-DYNAMIC` 否决）的裁决，精简版 Phase B 移除已证伪的逐圈动态 SSM 微分分支，聚焦检验 **Clean-Base** 与 **严格参数对齐的静态物理网格残差比较编码（Abs / ETC / CTE）**。

## 2. 四组对照架构与参数锁定
- **`Vanilla-Mamba2-Flow (M0 ref)`**：`100525` 参数（含原始 L1 路径长度 `Linear(132, 64)`）。
- **`Clean-Base`**：`100397` 参数（B1 移除 L1 路径长度，`Linear(130, 64)`）。
- **`Static-Align-Abs` / `Static-Align-ETC` / `Static-Align-CTE`**：严格同构 **`103933`** 参数（`diff == 0`，静态 1D Conv + 4-band Masked Pool `grid_encoder` + 有界残差门 `0.25 * tanh(res_head)`，Anchor 通路 100% 物理隔离不接收静态网格）。

## 3. 统一训练契约与损失监督（B2 & B6）
- **监督目标**：`L = (L_full + 1.0 * L_A + 0.25 * L_B)_{K=100} + 0.25 * (L_full + 1.0 * L_A + 0.25 * L_B)_{K_aux}`，`K_aux in (40, 60, 80)`。
- **优化器与早停**：`AdamW(lr=0.0003, wd=0.01, betas=(0.9, 0.999), eps=1e-08)`，`grad_clip=1.0`，`batch_size=32`（`microbatch=16`），`max_updates=4000`，`validate_every=100`，`early_stop_min_step=1500`，`patience=10`。
- **源域选模口径**：`source_val` 全长 `point_MAPE`（严格使用 `dense_from_queries_with_anchor`，A0 修复后口径）。
- **训练域与预算**：`MATR, ISU_ILCC, HUST` × 2 种子 `(2024, 1234)` × 4 组 = **24 单元**，全部运行于同卡 GPU（`NVIDIA GeForce RTX 4060 Laptop GPU`，FP32，`tf32_allowed=False`），严格 `target_reads = 0`。
