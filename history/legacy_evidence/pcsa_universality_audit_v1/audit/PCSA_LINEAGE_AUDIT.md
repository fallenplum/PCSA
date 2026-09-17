# PCSA Lineage Audit

## Gate

**LINEAGE-DIFFERENT-EXPLAINED**

两个 lineage 的核心 head 结构一致：state-dict 结构、1,483,171 个 head 参数、hidden=128、2 个 temporal layers、128 anchors、stage-conditioned visible-pattern 分支、dual-coordinate decoder 与 last-SOH baseline 相同。差异来自训练和数据 lineage，而不是另一种 PCSA head。

明确不同字段：feature archive hash, validation metric, random seed behavior, feature cache reuse。

未被旧 manifest 完整记录、因此不能反推的字段：Moirai checkpoint hash, Battery-LoRA checkpoint hash, LoRA rank, LoRA alpha, LoRA target modules, train split hash, validation split hash, test split hash, weight decay。

4.757% 与 6.234% 不应解释为纯随机波动；feature archive、split/seed、validation selection 等训练定义发生了变化。后续 canonical head 采用 4.757 主线对应的 standalone PCSA architecture/config，训练 protocol 则显式锁定为当前 family-macro validation 选择规则。完整逐字段状态见 `results/pcsa_lineage_diff.csv`。
