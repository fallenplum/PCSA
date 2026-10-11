# N28 MAST1D Consistency Unseen-Domain Screen

## Research question

N28 tests whether the fixed-cutoff cross-anchor consistency loss that was positive on one regular development seed remains useful under the source-internal unseen-domain protocol. The model is the exact H0 direct anchored network; I1 changes only the pre-registered consistency term.

## Matched protocol

- Four nested source-internal tasks: HUST→ISU_ILCC, ISU_ILCC→MATR, RWTH→Stanford_2, and MATR→Tongji. The arrow denotes the inner holdout; outer-test batteries were removed before fitting.
- Three seeds: 42, 2024, 3407.
- Cutoffs 25/50/75/100, six fixed cutoff pairs, consistency weight 0.1.
- Same 807,652-parameter H0, grouped loader order, AdamW budget, source-validation selection and original prediction loss.
- Inner holdout was evaluated once after selection. No inner labels entered training or selection; no checkpoint or dense prediction array was retained.

## Results

| Contrast | Mean inner gain (pp) | Positive pairs | Positive task means | Positive seed means |
|---|---:|---:|---:|---:|
| I1_D3_CONSISTENCY − I0_D0_DIRECT | +0.093443 | 7/12 | 3/4 | 1/3 |

Task mean gains (pp):

- `outer_HUST__inner_ISU_ILCC`: -0.005063
- `outer_ISU_ILCC__inner_MATR`: +0.127624
- `outer_RWTH__inner_Stanford_2`: +0.136161
- `outer_MATR__inner_Tongji`: +0.115051

Seed mean gains (pp):

- seed `42`: -0.004002
- seed `2024`: +0.290080
- seed `3407`: -0.005749

## Decision

**STOP_MAST1D_CONSISTENCY_NO_STABLE_UNSEEN_GAIN**。平均 gain 为正，但只有 7/12 成对提升、3/4 任务均值提升和 1/3 seed 均值提升，未达到预注册的 9/12、3/4、3/3 稳定性 gate。特别是 seed 2024 的 +0.290080 pp 不能替代跨 seed 复现。该 consistency loss 不进入最终网络。

## Independent audit

Artifact audit: **PASS**。检查了 24 个 manifest、锁定文件与 runner 哈希、参数量、每个 task/seed 的初始状态哈希一致性、数据/标签边界、有限数值、summary 唯一性、无 checkpoint/dense arrays 和无持久 smoke 输出。该审计验证代码与 artifacts 的完整性，不重新计算每一步训练梯度。

## Claim boundary

N28 is a source-internal unseen-domain mechanism screen. It does not establish outer LODO improvement, a final architecture, or a general theorem that consistency regularization cannot help under another cutoff or loss protocol.
