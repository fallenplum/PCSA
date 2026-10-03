# N3 Mamba2 Report

## 实现修正

上一版 H1 直接串联四个裸 `Mamba2` mixer，缺少官方多层模型的 residual carry 和逐层 normalization，因此其 1.965823% 结果不作为标准 residual Mamba2 证据。

本轮 H1 使用官方 `mamba_ssm.modules.block.Block` 包装 Mamba2，采用官方 Pre-Norm、residual carry、末端 residual 加和与 LayerNorm，并使用官方 output projection rescaling。H1 仍不加入 learned position embedding。

## 正式结果

正确 residual H1 四折均值为 **1.925552%**，H0 Transformer 为 **1.827311%**；H0→H1 平均差为 **−0.098241 pp**，只有 RWTH 折提升。H1 未通过开发集准确率门槛。

顺序诊断中 reverse content 平均改善 0.002536 pp，shuffle content 平均恶化 0.002600 pp，未形成 reverse/shuffle 都恶化的完整 ordered-degradation 证据。

环境审计见 [N3R_MAMBA_ENVIRONMENT.md](../audit/N3R_MAMBA_ENVIRONMENT.md)，完整修正报告见 [N3R_RESIDUAL_MAMBA2_REPAIR_REPORT.md](N3R_RESIDUAL_MAMBA2_REPAIR_REPORT.md)。
