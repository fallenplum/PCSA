# B1-RDE Experiment Prompt
## Relative Degradation Dynamics Encoder on frozen Moirai + SOH anchor

You are working in the `fallenplum/PCSA` repository on the branch that already contains the completed formal `Minimal-REL-TRUE` No-LoRA outer evaluation.

The goal is to test one specific architectural hypothesis:

> Across heterogeneous battery datasets, prefix-normalized relative latent degradation dynamics may transfer better than absolute latent states.

The locked B0 reference is the completed **Minimal-REL-TRUE / original frozen Moirai / No Battery-adapter / No LoRA** model under:

```text
results/pcsa_minimal_rel_true_no_lora_formal/
```

Current B0 formal outer-test reference under its existing aggregation is approximately:

```text
K=100 MAPE = 3.9872377%
```

Do not overwrite or tune against this outer-test result.

---

# 1. Core research question

B0:

```text
Frozen original Moirai features
-> LayerNorm + Linear(1152 -> 128) + GELU
-> ordinary 2-layer Transformer
-> masked mean
-> anchor MLP
-> SOH_K + residual trajectory
```

B1 changes only the representation encoder between frozen Moirai features and the existing temporal Transformer.

The decoder remains:

\[
\hat{SOH}_{K+\tau}=SOH_K+\Delta\hat{SOH}_{\tau}.
\]

The SOH anchor is inherited from B0 and is not the B1 novelty.

---

# 2. Hard protocol locks

Use the exact Li-ion 10-dataset LODO folds:

```text
CALCE
HUST
ISU_ILCC
MATR
MICH
RWTH
SNL
Stanford_2
Tongji
UL_PUR
```

Primary context:

```text
K = 100
```

Primary target:

```text
future SOH trajectory from physical cycle 101 onward to EOL
```

Do not pool K=1..100 as the primary endpoint.

Use only the exact original frozen Moirai No-LoRA caches already used by:

```text
results/pcsa_minimal_rel_true_no_lora_formal/PROTOCOL.json
```

Feature root:

```text
artifacts/no_lora/seed42/<FOLD>/features/moirai_features.npz
```

Backbone must remain:

```text
Salesforce/moirai-moe-1.0-R-small
Battery-adapter OFF
LoRA OFF
backbone frozen
```

Do not retrain Moirai.

Downstream seeds:

```text
42, 2024, 3407
```

These affect only downstream initialization, shuffle, dropout and optimization. The feature cache remains fixed.

Reuse the strict deterministic mode already validated in the repository:

```text
CUBLAS_WORKSPACE_CONFIG=:4096:8
torch.use_deterministic_algorithms(True)
cudnn.deterministic = True
cudnn.benchmark = False
TF32 off
float32 masked-loss reductions
```

Checkpoint selection must use only:

```text
validation context_100_mape_percent
```

Outer test stays sealed until B1 is architecture-locked.

---

# 3. B0 reference

Reference implementation:

```text
src/models/pcsa_minimality_r4/model.py
scripts/run_pcsa_minimal_model_r4.py
```

For the development screen, rerun B0 on the exact same No-LoRA feature caches as B1. Do not reuse an older development number if the feature provenance differs.

---

# 4. B1 architecture: Relative Degradation Dynamics Encoder (RDE)

Create a new clean implementation, for example:

```text
src/models/rde_b1/model.py
```

Suggested class:

```text
RDEAnchoredTrajectoryModel
```

B1 inputs are only:

```text
frozen_moirai_cycle_features
visible_cycle_mask
current_visible_soh anchor
```

Forbidden in B1:

```text
physical descriptors
CE/EE handcrafted descriptors
old ODS/state vector
Pattern summary
StagePyramid
old PCSA latent-delta module
population prior
DualCoordinate gate
domain ID
chemistry ID
protocol ID
manufacturer metadata
target-domain metadata
MMD
DANN/GRL
expert bank
router
memory/prototype
pseudo-unseen meta-training
new auxiliary loss
Battery-LoRA
```

---

# 5. B1 encoder definition

Let frozen Moirai cycle features be:

\[
z_t\in\mathbb{R}^{1152}.
\]

## 5.1 Same token projection as B0

\[
h_t=
\operatorname{GELU}
\left(
W_p\operatorname{LN}(z_t)+b_p
\right),
\qquad h_t\in\mathbb{R}^{128}.
\]

Lock:

```text
hidden_dim = 128
```

Do not add positional embeddings before the relative-dynamics computation.

## 5.2 Prefix-wise masked normalization

For each sample and hidden dimension, use only the currently visible prefix:

\[
\mu=
\frac{\sum_t m_t h_t}{\sum_t m_t},
\]

\[
\sigma=
\sqrt{
\frac{\sum_t m_t(h_t-\mu)^2}{\sum_t m_t}
+\epsilon
},
\]

\[
\tilde h_t=
\frac{h_t-\mu}{\sigma}.
\]

Use:

```text
eps = 1e-5
```

Requirements:

- per battery / per prefix;
- visible positions only;
- no future positions;
- no train/val/test population statistics;
- masked padded positions remain inert;
- float32 reduction.

## 5.3 Multi-scale latent relative dynamics

Use exactly:

```text
S = {1, 5, 20}
```

Do not tune these scales in B1.

\[
d_t^{(s)}
=
\frac{
\tilde h_t-\tilde h_{t-s}
}{s}.
\]

A scale is valid only if `t-s >= 0` and both positions are visible.

Do not clamp lags, duplicate the earliest token, or fabricate missing deltas.

Invalid scales must be excluded from the scale softmax.

If no scale is valid, fused dynamics must be zero.

## 5.4 Adaptive scale fusion

Use:

```text
scale_attention_dim = 32
```

\[
q_t=W_q\tilde h_t,
\]

\[
k_t^{(s)}=W_k^{(s)}d_t^{(s)},
\qquad
v_t^{(s)}=W_v^{(s)}d_t^{(s)},
\]

\[
e_t^{(s)}
=
\frac{
q_t^\top k_t^{(s)}
}{
\sqrt{32}
},
\]

\[
\alpha_t^{(s)}
=
\operatorname{softmax}_s(e_t^{(s)})
\]

over valid scales only, and

\[
d_t=
\sum_s
\alpha_t^{(s)}v_t^{(s)}.
\]

Export diagnostics:

```text
mean_alpha_s1
mean_alpha_s5
mean_alpha_s20
```

globally and per fold.

## 5.5 Gated state-dynamics fusion

\[
g_t=
\sigma(
W_g[\tilde h_t;d_t]+b_g
),
\]

\[
u_t=
\tilde h_t+
g_t\odot d_t.
\]

Export:

```text
mean_gate
gate_std
state_norm
dynamics_norm
dynamics_to_state_norm_ratio
```

## 5.6 Temporal encoder

After RDE fusion, add the same B0 learnable cycle-position embedding.

Then use the same ordinary Transformer as B0:

```text
2 layers
4 heads
pre-LN
FFN dim = 256
GELU
dropout = 0.2
```

Do not add custom relative-position attention in B1-v1. The point of B1 is to isolate the effect of normalized relative latent dynamics.

## 5.7 Pooling and decoder

Keep B0 unchanged:

```text
masked mean pooling
anchor_count = 128
same anchor MLP
same deterministic interpolation
```

Final output:

\[
\hat{\mathbf y}
=
SOH_K+\Delta\hat{\mathbf y}.
\]

No absolute branch and no dual branch.

---

# 6. Parameter budget

B0 downstream trainable parameters are approximately:

```text
493,824
```

B1 must remain compact:

```text
B1 trainable params <= 0.75M
```

If B1 exceeds 0.75M, simplify the RDE projections before training.

Do not increase hidden size, Transformer depth, heads or decoder size.

---

# 7. Phase P0: structural audit

Before training, verify:

1. B1 accepts only frozen Moirai tokens, visible mask and current-SOH anchor.
2. No old PCSA state/pattern/stage/prior modules are imported.
3. Prefix normalization uses only visible positions.
4. Changing hidden future tokens outside the prefix does not change output.
5. Delta scale `s` uses exactly `t-s`.
6. Invalid scales are masked out of the softmax.
7. Context=1 gives zero dynamics without NaN.
8. Masked tokens are inert.
9. Output shape is `[batch, 5000]`.
10. Anchor equals the last visible observed SOH.
11. Trainable params <= 0.75M.
12. Strict deterministic repeat is bitwise/fingerprint identical.
13. AMP masked-loss denominator is accumulated in float32.
14. Test split is not evaluated in development mode.

Write:

```text
audit/RDE_B1_PRECHECK.md
audit/RDE_B1_STRUCTURAL_AUDIT.json
```

Stop if any check fails.

---

# 8. Phase P1: matched development screening

Do not open outer test.

Use four folds:

```text
HUST
ISU_ILCC
RWTH
MATR
```

Use:

```text
seed = 2024
```

Run:

```text
B0 = Minimal-REL-TRUE No-LoRA
B1 = RDE-REL-TRUE No-LoRA
```

on the exact same frozen Moirai cache.

Total:

```text
4 folds × 2 models × 1 seed = 8 fits
```

Use identical training settings:

```text
batch_size = 512
learning_rate = 5e-4
AdamW
weight_decay = 0.01
epochs = 40
patience = 15
hidden_dim = 128
temporal_layers = 2
heads = 4
dropout = 0.2
anchor_count = 128
AMP = on
strict deterministic = true
selection metric = val context_100_mape_percent
```

No hyperparameter sweep.

For each fold:

\[
\Delta_d
=
MAPE_{B0,d}^{val,K100}
-
MAPE_{B1,d}^{val,K100}.
\]

Positive means B1 is better.

Compute:

```text
macro_delta_4fold
positive_folds
hard_delta = mean(HUST, ISU_ILCC)
easy_delta = mean(RWTH, MATR)
```

Pass only if:

```text
macro_delta_4fold >= +0.10 pp
positive_folds >= 3/4
hard_delta >= +0.10 pp
neither RWTH nor MATR regresses by > 0.20 pp
```

If fail:

- stop;
- do not open outer test;
- label B1 `UNSUPPORTED`;
- do not tune the scales;
- do not add modules.

If pass:

- freeze source/config hashes;
- write the architecture lock;
- continue to formal outer evaluation.

Write:

```text
results/rde_b1_dev/
report/RDE_B1_DEV_REPORT.md
configs/RDE_B1_ARCHITECTURE_LOCK.json
```

---

# 9. Optional attribution after P1 passes

Development-only, same four folds and seed2024:

```text
A0 = B0
A1 = B0 + prefix normalization only
A2 = prefix normalization + single-scale s=1 dynamics + gate
A3 = prefix normalization + {1,5,20} dynamics with uniform valid-scale mean
A4 = full B1 adaptive scale fusion
```

Do not open test for A1-A3.

This must answer:

```text
Does normalization help?
Do relative dynamics help?
Does multi-scale help?
Does adaptive fusion help?
```

Do not redesign A4 after formal test starts.

---

# 10. Phase P2: formal 10-fold × 3-seed outer evaluation

Run only after the B1 architecture lock is written.

Run B1:

```text
10 folds × seeds {42, 2024, 3407}
= 30 fits
```

Use the existing locked B0 formal result as reference:

```text
results/pcsa_minimal_rel_true_no_lora_formal/
```

For every B1 cell:

1. train on train split;
2. select checkpoint only from validation K=100;
3. write `VALIDATION_LOCK.json`;
4. only then evaluate outer test once;
5. save feature and checkpoint hashes;
6. never use outer results to rerun or select another checkpoint.

---

# 11. Formal comparison against the current ~4% B0

First compute exactly the same aggregation used in the existing B0 formal report:

```text
point-weighted K=100 MAPE per fold×seed cell
then equal-weight mean over the 30 cells
```

Take B0 from the locked report:

```text
B0 ≈ 3.9872376957%
```

and report:

```text
B1 formal K=100 MAPE
absolute delta = B0 - B1
relative reduction = (B0 - B1) / B0
```

This is the direct answer to:

> How much does B1 improve over the current ~4% Minimal-REL-TRUE result?

---

# 12. Also compute a publication-oriented paper metric

For each battery and seed:

\[
MAPE_{b,s}
=
\operatorname{mean}_{t>100}
\left|
\frac{\hat y_{b,s,t}-y_{b,t}}{y_{b,t}}
\right|\times100.
\]

Then:

1. average seeds within each battery;
2. average batteries within each held-out dataset;
3. equal-weight the ten datasets.

Report:

```text
B0 paper-style macro
B1 paper-style macro
paired delta
```

For B0, recompute offline only from existing locked checkpoints/predictions if artifacts are available. Do not retrain or reselect B0.

If per-battery B0 artifacts are unavailable, state that limitation explicitly.

---

# 13. Required formal analysis

Report for all ten folds:

```text
B0 3-seed fold mean
B1 3-seed fold mean
B0-B1 delta
B1 seed std
```

Also report:

```text
folds improved
worst-fold MAPE
hard-4 mean = mean(HUST, ISU_ILCC, SNL, Stanford_2)
cross-fold std
```

If paired battery-level outputs exist for both models, run a 10,000-repeat hierarchical paired bootstrap preserving dataset hierarchy.

Do not treat the three seeds as independent batteries.

---

# 14. Interpretation bands

Let:

\[
\Delta = MAPE_{B0}-MAPE_{B1}.
\]

Use these descriptive bands:

```text
STRONG:
    Δ >= +0.20 pp
    and B1 improves on >= 7/10 fold means

PROMISING:
    +0.10 pp <= Δ < +0.20 pp
    and B1 improves on >= 6/10 fold means

WEAK / INCONCLUSIVE:
    0 < Δ < +0.10 pp
    or gain is concentrated in only 1-2 folds

UNSUPPORTED:
    Δ <= 0
```

Also state whether gains are concentrated on hard-transfer folds.

---

# 15. Runtime accounting

Because Moirai is frozen and cached, measure actual downstream runtime:

```text
seconds per epoch
minutes per fit
P1 total wall time
P2 total wall time
peak VRAM
```

Do not estimate only from parameter count.

---

# 16. Output layout

Suggested:

```text
src/models/rde_b1/
    __init__.py
    model.py

scripts/
    run_rde_b1.py
    evaluate_rde_b1_outer.py
    finalize_rde_b1.py

tests/
    test_rde_b1.py

audit/
    RDE_B1_PRECHECK.md
    RDE_B1_STRUCTURAL_AUDIT.json

configs/
    RDE_B1_ARCHITECTURE_LOCK.json

results/
    rde_b1_dev/
    rde_b1_formal/

report/
    RDE_B1_DEV_REPORT.md
    RDE_B1_ATTRIBUTION_REPORT.md
    RDE_B1_FORMAL_REPORT.md
```

---

# 17. Final report must answer

1. Does B1 beat matched B0 on development data before opening test?
2. What is B1 formal K=100 outer MAPE under the same aggregation as the current ~3.987% B0?
3. What is `3.9872377 - B1_MAE` in absolute MAPE points and relative percentage?  
   Note: label this correctly as MAPE, not MAE.
4. On how many held-out datasets does B1 improve?
5. Does B1 reduce HUST / ISU_ILCC / SNL / Stanford_2?
6. Does it preserve RWTH / MATR?
7. Which B1 subcomponent contributes the gain?
8. Does scale routing collapse?
9. How many trainable parameters does B1 add?
10. Is B1 worth keeping as the first encoder component of the new architecture?

Use one final status:

```text
STRONG
PROMISING
INCONCLUSIVE
UNSUPPORTED
```

---

# 18. Forbidden behavior

Do not:

- tune on outer test;
- repeatedly open outer test after B1 changes;
- add pseudo-unseen training;
- add DANN/MMD;
- add experts/routers;
- add old PCSA modules;
- add Battery-LoRA;
- increase model width/depth to chase accuracy;
- change K=100;
- change the LODO split;
- compare a validation number with a test number;
- silently change metric definitions;
- call the SOH anchor the B1 encoder novelty.

---

# 19. Research principle

B1 succeeds only if one clean representation hypothesis improves the already strong:

\[
\boxed{
\text{Frozen Moirai}
+
\text{simple SOH anchor}
}
\]

baseline.

The hypothesis under test is:

\[
\boxed{
\text{prefix-normalized relative latent degradation dynamics}
}
\]

If B1 fails, stop this mechanism and report it clearly.

If B1 succeeds, preserve it unchanged as the first validated encoder component before moving to B2 pseudo-unseen-domain training.
