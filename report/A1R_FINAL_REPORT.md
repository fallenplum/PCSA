# A1R P1R primary report

- status: **A1R_MECHANISM_UNSUPPORTED**
- primary macro gain M2 vs M0: **-0.071700 pp**
- positive folds: **1/4**
- D1 q-rate Spearman macro: **0.183723**
- D2 normalized q-rate RMSE reduction macro: **4.415247%**
- M1 to M2 macro gain: **-0.034934 pp**
- M2 qhat_K absolute error: **0.015551**
- M2 chihat_K absolute error: **0.044815**
- M2 first-future MAPE: **0.067754%**
- M2 horizon MAPE tau50/tau100/tau200: **{'tau50': 0.9313375092075866, 'tau100': 1.3046488230539053, 'tau200': 2.353080041849637}**
- observed prefix positive d q frequency: **0.235803**
- predicted prefix fraction(r greater than d): **0.426918**
- outer test: **sealed / not evaluated**

Old A1 remains a valid negative result for its legacy implementation. A1R is the pre-specified structural repair after the forensic audit. P2R/P3R are skipped unless both P1R gates pass.

## Required answers

1. Legacy A1 has the audited K-cycle future-axis mismatch: **yes**.
2. Corrected physical-cycle synthetic audit: **PASS** (maximum error below 1e-5).
3. Static z context removes the RK4 latent-z drift by keeping z_b outside the RK4 state: **yes by construction**.
4. M1 exceeds matched M0: **no** (macro M1 minus M0 = -0.036766 pp).
5. Observed-state assimilation contribution M1 to M2: **-0.034934 pp**.
6. M2 exceeds direct M0: **no** (macro gain = -0.071700 pp).
7. q vector-field mechanism: **not supported** (D1=0.183723; D2=4.415247%).
8. Recovery branch: **not globally collapsed**, but one fold has zero predicted r greater than d.
9. chi attribution: **not tested** because P2R was not authorized.
10. EE attribution: **not tested** because P2R was not authorized.
11. Six development configurations: **not tested** because P3R was not authorized.
12. A2 authorization: **NO**.

Final labels: **A1R_MECHANISM_UNSUPPORTED**, **A2_ALLOWED = NO**.
