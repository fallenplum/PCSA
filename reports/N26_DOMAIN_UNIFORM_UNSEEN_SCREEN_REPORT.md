# N26 Domain-Uniform Unseen-Domain Screen

## Protocol

N26 keeps the N14 H0 architecture, encoded-SOH100 anchor, masked prediction loss, AdamW budget, source-validation checkpoint selection, and data boundary unchanged. I1 changes only source-train sampling to `WeightedRandomSampler(replacement=True, w_i=1/N_domain(train))`. The four source-internal unseen-domain tasks and three seeds were locked before training.

## Result

| Cell | Mean inner-holdout MAPE (%) | Matched parameter count |
|---|---:|---:|
| I0 H0 reused | 3.180597 | 807,652 |
| I1 domain-uniform | 3.240275 | 807,652 |

Gain is defined as I0−I1: **-0.059677 pp**. There are 6/12 positive matched pairs, 2/4 positive task means, and 1/3 positive seed means. Task gains: outer_HUST__inner_ISU_ILCC: -0.090512 pp, outer_ISU_ILCC__inner_MATR: +0.008448 pp, outer_RWTH__inner_Stanford_2: +0.340883 pp, outer_MATR__inner_Tongji: -0.497528 pp。
Seed gains: seed 42: -0.056189 pp, seed 2024: -0.197996 pp, seed 3407: +0.075154 pp。

## Decision

**STOP_DOMAIN_UNIFORM_NO_STABLE_UNSEEN_GAIN**。该采样策略在 N14 的 source-internal unseen-domain 屏幕上没有达到预注册 gate（均值增益 ≥0.03 pp、≥9/12 pair、≥3/4 task、≥3/3 seed）。因此不把 domain-uniform sampling 作为最终架构或继续扩展为新模块。

## Audit

独立 artifact audit: `PASS`（实际状态见 ARTIFACT_AUDIT.json）。检查了 12 个候选 manifest、12 个复用 H0 对照、初始核心哈希、参数量、outer-target 禁止访问、inner holdout 禁止训练/选 epoch、sampling history、无 checkpoint 和无持久 smoke 输出。

## Interpretation

N8.1R 的单种子 seen-source validation 结果也是负向（R1 1.842588% vs R0 1.827311%），并不构成 unseen-domain 测试；N26 的 matched 屏幕反而显示 domain-uniform sampling 会损害当前 H0 的 source-internal transfer，尤其是 outer MATR / inner Tongji（均值 -0.497528 pp）。outer RWTH / inner Stanford_2 有局部改善（+0.340883 pp），但不足以抵消其他任务。任务名表示外层排除域与 source-internal 未见域，不能读作单源迁移。当前结论仅针对当前 domain-uniform sampler 和 H0 协议。
