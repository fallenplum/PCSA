# 01｜问题定义与冻结协议

## 1. 第一性问题

目标不是预测一个寿命标量，而是：给定一节电池最早 `K` 个循环的可见信息，预测从 `K+1` 到实测 EOL 的完整 SOH 轨迹。

对主实验，`K=100`。输入可使用前 100 循环的原始曲线派生表征、SOH、coulombic efficiency（CE）和 energy efficiency（EE）；第 101 循环之后的原始曲线不进入模型。未来 SOH 只作为监督标签。

## 2. 数据划分

### Li-ion LODO

- 划分单位：经过身份核验的真实数据集，而不是文件名前缀。
- 数据集：CALCE、HUST、ISU_ILCC、MATR、MICH、RWTH、SNL、Stanford_2、Tongji、UL_PUR。
- `Tongji1/2/3` 合并为一个 Tongji 数据集，避免伪造独立域。
- 每一折只把一个数据集作为 outer test；其余数据集内部固定 train/validation。
- 随机种子：42、2024、3407；各 seed 复用同一套数据划分，只改变优化随机性。

### 跨化学体系

- 训练与验证：仅使用合规 Li-ion 数据。
- 测试：Na-ion 和 Zn-ion 分开做 zero-shot 评估。
- target-domain training labels = 0；target-domain selection labels = 0。
- 目标域标签只在预测与配置锁定后用于一次性评估。

## 3. 指标

对电池 `b`、上下文长度 `K`，仅在 `t > K` 且标签有效的位置计算：

```text
MAPE_b(K) = 100 / |T_b(K)| * sum_t |yhat_b,t - y_b,t| / max(|y_b,t|, epsilon)
```

然后先在每节物理电池内平均三个优化 seed，再在数据集内平均，最后对数据集等权宏平均。这样不会让拥有更多电池的 ISU_ILCC、MATR 或 Stanford_2 支配总体结论。

- 主指标：`K=100`。
- 辅助切片：`K=10/25/50`。
- 禁止：把 `K=1..100` 的所有上下文混在一起当作主指标。
- 不确定性：10,000 次 dataset/battery 分层 bootstrap；三 seed 已先在同一电池内平均。

对应实现：`src/paper_bdtf/k_slice_metrics.py`、`src/paper_bdtf/metrics.py`，防止错误聚合的单元测试见 `tests/test_k_slice_metrics.py`。

## 4. 防泄漏约束

1. 所有归一化统计仅由当前 fold 的 train batteries 估计。
2. LoRA、特征提取和预测头必须共享同一 fold 的 train/val/test 身份集合。
3. validation 只负责 early stopping 与 checkpoint 选择；outer test 不参与选择。
4. 不把未来原始曲线缓存进论文输入语料；未来 SOH 仅作为 label。
5. 任何复用特征都必须有 checkpoint、split 和电池 ID lineage。

历史上曾发现“head split 正确、但复用 LoRA 在旧 split 上训练”的表示层泄漏。该批结果已降级为诊断证据，详见 `history/legacy_evidence/pcsa_universality_audit_v1/`；当前正式结果来自重新构建的 leakage-safe 流程。

## 5. 置信边界

- 对当前协议定义和聚合实现：高置信度，有配置、审计和测试支持。
- 对 zero-shot 的“完全未见化学体系”表述：只能限定为 battery-specific adaptation 未使用 Na/Zn；通用 Moirai 预训练语料是否包含这些体系无法由本仓库独立证明。
