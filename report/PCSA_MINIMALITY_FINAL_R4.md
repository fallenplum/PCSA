# PCSA Minimality Attribution R4 Final Report

## Protocol boundary

- M1/M2: 2 folds (CALCE, MICH) x 3 downstream seeds x 6 variants = 36 fits.
- M3: 2 folds x 3 seeds x 2 minimal variants = 12 fits.
- M4: 10 Li LODO development folds x seed 2024, 5 trained variants plus a validation-only persistence control = 60 cells.
- All phases are validation/development only; the outer test remains **sealed**.
- The AMP mask-reduction overflow found in the first invalid run was fixed by performing masked loss reductions in float32. The invalid run is archived separately and is not used below.
- Persistence uses the corrected future-only target slice `target[context:eol]` for one-based visible `context`; the observed `SOH_K` anchor is excluded from the persistence error.

## Results

| Phase / gate | Evidence | Decision |
|---|---:|---|
| M1/M2 Gate A, simple current-SOH anchor | mean +0.178009 pp; 6/6 positive; CALCE +0.236770, MICH +0.119248 | **PASS** |
| M1/M2 Gate B, true-vs-mean anchor | simple decoder +0.089848 pp, 4/6; dual decoder +0.208816 pp, 6/6 | **PASS via dual family** |
| M1/M2 Gate C, learned residual beyond persistence | +5.196007 pp mean; 6/6 positive | **PASS** |
| M3 minimal anchor effect | MINIMAL-ABS -> MINIMAL-REL-TRUE: +0.438851 pp mean; 6/6 positive | **SUPPORTED** |
| M4 anchor-main | +0.215610 pp macro; 10/10 folds positive | **PASS** |
| M4 residual package | +0.010309 pp macro; 6/10 folds positive | **FAIL** |

In M3, the minimal model uses frozen cycle features, an ordinary two-layer pre-norm Transformer, masked mean pooling and an anchor MLP. It excludes physical descriptors, state summaries, pattern features, stage pyramids, latent deltas, population priors and dual-coordinate gates. Its parameter count is 493,824 for both variants. The minimal relative model is competitive with the matched FM-REL-TRUE development cells (mean gap -0.180040 pp; negative means lower MAPE for the minimal model).

In M4, the simple current-SOH anchor is positive on all ten Li folds. The additional NoExplicitODS/package residual is not a stable macro effect: only six of ten folds are positive and the macro effect is +0.010309 pp, below the +0.10 pp gate.

The M4 minimal model was also compared offline on all ten folds. `MINIMAL-REL-TRUE` has 493,824 total/trainable parameters and a macro K=100 MAPE of 1.853580 pp. Its gain, defined as reference MAPE minus minimal MAPE, is +0.186272 pp versus FM-REL-TRUE (8/10 wins), +0.072234 pp versus FM-DUAL-TRUE (8/10 wins), and +0.061924 pp versus NoExplicitODS-DUAL-TRUE (8/10 wins). The corresponding reference parameter counts are 1,226,785/1,225,097, 1,326,241/1,324,553, and 1,411,015/1,274,115.

## Final interpretation

1. The current visible SOH anchor is a reproducible explanation for a substantial part of the PCSA-vs-A0-FM development gain under this protocol.
2. A learned residual trajectory still improves over persistence, but this does not identify a unique PCSA internal mechanism.
3. The M3 minimal model shows that the anchor effect does not require the old physical/state/pattern/stage/delta/prior/dual-gate inputs.
4. Across ten development folds, the minimal anchored model is competitive with and has lower macro K=100 MAPE than each of the three requested full references, despite having fewer parameters. This is a descriptive comparison, not a matched causal claim.
5. The M4 residual-package gate fails. Therefore the present evidence does not support continuing a search for additional old PCSA package internals or claiming a unique causal mechanism for them.
6. M5 3-seed confirmation and M6 cross-backbone attribution are **NOT_EXECUTED in this R4 package** because the M4 residual-package extension gate failed; no synthetic downstream results are created. Any follow-up confirmation should be treated as a separately authorized protocol.

## Claims boundary

- **SUPPORTED BUT NOT FINAL:** current-SOH anchored residual coordinates explain a substantial and cross-fold portion of the development gain.
- **UNSUPPORTED:** a unique encoder-side, population-prior, pattern, stage, or dual-coordinate mechanism is established by R4.
- **SEALED:** no outer-test result is reported or used for selection.
