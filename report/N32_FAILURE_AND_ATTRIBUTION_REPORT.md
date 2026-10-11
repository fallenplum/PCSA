# N32 failure and attribution report

## 失败不是实现门失败

P0、P0.5、split/leakage、有限梯度和 branch lineage 均通过。C4 训练后的 local branch 具有非零投影范数和非零梯度，候选 selected state 的 local token/history 范数比为约 `0.020–0.072`。因此没有证据表明 C4 只因 zero-start 没有学到；失败发生在跨 seed、跨 task 的稳定性和机制归因层。

## 哪个因素产生了信号

- **LOCAL/CAPACITY：** C1 相对 B0 的 P1 gain 只有 `+0.0189 pp`，不足以通过 `+0.05 pp` 门；在 P2 中没有跑 C1，因为 P1 没有开放其分支。
- **ABS temporal：** C2 相对 B0 的 P1 gain 为 `−0.0084 pp`；它没有支持单纯增加 absolute local branch 并沿 cycle 混合。
- **RELATIVE：** C3 相对 C1 的 P1 平均为 `−0.0161 pp`，四 task 只有两项正向；P2 中 C3 的均值优于 B0，但这是一个 seed/task 组合结果，不足以单独证明 reference-relative 机制。
- **RELATIVE + TEMPORAL：** C4 在 P1 很强，但 P2 相对 C3 只有 `+0.0102 pp`，7/12 正配对、1/3 seed 均值正向，无法证明 temporal mixing 的独立增益。

## 主要不稳定来源

P1 的 C4→B0 增益主要来自 RWTH→Stanford_2（`+0.7488 pp`），而 P2 该 task 的三 seed 平均增益约 `+0.2200 pp`，仍正向但显著小于 P1；ISU_ILCC→MATR 的 P2 task 平均为 `−0.0180 pp`。seed 42 的 C4→B0 为负，seed 3407 仅小幅正向。这种结构不支持把收益归因给所有未见域都存在的稳定局部退化信息。

## 审计结论

N32 证明了“局部 canonical-coordinate variation 可被测量并可被一个小分支利用”这一较弱命题；没有证明“first-five relative deformation + K5 cross-cycle mixing 是跨域稳定的独立机制”。继续堆叠 attention、门控、Mamba 或物理损失会混淆当前归因，违反 N32 的停止规则。
