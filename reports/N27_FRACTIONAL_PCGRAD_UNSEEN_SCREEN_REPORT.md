# N27 Fractional PCGrad Unseen-Domain Screen

## Protocol

N27 retains H0 exactly. For each mixed batch it computes the sample-ERM gradient and an ordered source-domain PCGrad estimate. Only position/cycle encoder/history blocks use `g=(1-alpha)g_erm+alpha*g_pc`; the direct decoder remains sample-ERM. α was locked to 0.25 and 0.50. Four N14 source-internal unseen-domain tasks and three seeds were used; outer targets were forbidden.

## Matched results

| Cell | α | Mean inner gain (pp) | Positive pairs | Positive tasks | Positive seeds |
|---|---:|---:|---:|---:|---:|
| I1_ALPHA_025 | 0.25 | +0.002818 | 5/12 | 2/4 | 1/3 |
| I2_ALPHA_050 | 0.50 | -0.008555 | 4/12 | 2/4 | 1/3 |

## Decision

**STOP_FRACTIONAL_PCGRAD_NO_STABLE_UNSEEN_GAIN**。两个 α 都未达到预注册 gate（均值增益 ≥0.03 pp、≥9/12 pair、≥3/4 task、≥3/3 seed），因此不把 PCGrad 或 fractional PCGrad 纳入最终网络。

## Audit

独立 artifact audit: **PASS**。检查了 24 个候选 fit、12 个复用 H0 对照、唯一行、初始核心哈希、参数量、数据边界、有限数值、无 checkpoint/dense arrays 和无持久 smoke 输出。decoder 诊断记录 projection pair count 为零且 raw/projected norm 相同，runner 直接赋值 batch-ERM gradient；这是代码与日志证据，不是独立重算全部训练梯度。

## Interpretation

N8.0 的固定 checkpoint 诊断显示跨域梯度冲突；N9A 在 seen-source validation 上的小幅收益未形成稳定机制证据。N26 均匀采样和 N27 保守 PCGrad 插值在 source-internal unseen domains 上均未通过锁定 gate。结论仅针对当前采样和 PCGrad 分支，不能外推为所有优化方法失败。
