# CPTransformer 特征公平性与 PCSA 跨骨干验证协议

## 核心问题

现有 CPTransformer 只读取前三通道循环曲线，而 Full PCSA 还读取可见前缀内的 SOH、库仑效率（CE）和能量效率（EE）。因此，原始 CPTransformer 与 Full 的差值同时混合了输入信息、骨干网络和 PCSA 结构三类因素。

新增两个独立模型，不修改或覆盖既有 baseline：

1. **CPTransformer-FM**：保留 CPTransformer 的曲线编码器、时序 Transformer 和预测头，只增加 SOH/CE/EE 投影；三项物理特征仅用训练折有效周期计算均值和标准差。
2. **CPTransformer-PCSA**：冻结配对 CPTransformer-FM 的逐周期曲线编码器，用其前缀因果 token 替换 Full 的 Moirai token；物理输入、stage-conditioned pattern、dual-coordinate decoder、训练损失、split、seed 和评估方式与 Full 相同。

## 正式矩阵

- Li-ion：10 个真实数据集身份 LODO。
- Cross-chemistry：Li-ion source 到 Na-ion、Zn-ion target，target label 不参与训练或选择。
- Seed：42、2024、3407。
- 主指标：K=100；K=10/25/50 仅为辅助。
- 新增规模：12 个目标 × 2 个模型 × 3 seeds = **72 cells**。
- 输出与原 108-cell baseline 矩阵隔离，配置锁为 `configs/cptransformer_pcsa_comparison.json`。

## 解释

| 对比 | 回答的问题 | 正值定义 |
|---|---|---|
| CPTransformer − CPTransformer-FM | 给相同物理输入是否改善 CPTransformer | FM 更好 |
| CPTransformer-FM − CPTransformer-PCSA | 完整 PCSA 结构在 CPTransformer 骨干上贡献多少 | PCSA 更好 |
| CPTransformer-PCSA − Full | 同一 PCSA 结构下，Moirai 与 CPTransformer 骨干的差异 | Full/Moirai 更好 |

## 优势

- 消除了“Full 独占 SOH/CE/EE 信息”的主要公平性疑问。
- CPTransformer-PCSA 的每个周期 token 在时序混合前提取，只依赖该周期曲线；K=10/25/50 不读取后续可见周期。
- 所有新实验使用独立模型名、配置哈希和结果目录，可恢复且不会使既有 DONE 标记失效。

## 局限与风险

- `Full` 的 Moirai 骨干经过电池 LoRA 自监督适配；CPTransformer 骨干来自监督训练的 CPTransformer-FM。最后一个对比不仅改变骨干架构，也改变骨干训练目标，因此只能称为**跨骨干结构迁移证据**，不能写成严格的单因素因果效应。
- CPTransformer-FM 增加少量投影参数；特征收益包含新增参数容量，但参数增量会在最终报告中单列。
- 8 GiB 本机上 CPTransformer 历史显存占用较高，正式补充矩阵必须串行运行；强行与现有 CPTransformer 并发存在 OOM 风险。
