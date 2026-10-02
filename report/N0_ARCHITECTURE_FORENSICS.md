# N0 Architecture Forensics

The matrix is a local code/protocol audit. Literature names are used as structural context; no literature claim is treated as evidence for this repository's implementation.

| Model | Input | Tokenization | History encoder | Latent/readout | Decoder | Hard anchor | Core gap |
|---|---|---|---|---|---|---|---|
| CPMLP | SOH history | cycle scalar tokens | MLP | implicit | direct trajectory | False | weak raw curve use |
| CPTransformer | raw voltage/current/capacity + masks | per-cycle curve tokens | Transformer | implicit | direct trajectory | False | global-vector long horizon |
| iTransformer | raw cycle curves + masks | channel/temporal projection | Transformer | implicit | direct trajectory | False | generic long horizon |
| PatchTST | raw cycle curves + masks | patch tokens | Transformer | implicit | direct trajectory | False | generic patch representation |
| BatteryMFormer | raw curves + legal SOH/CE/EE history | intra-cycle + SOC-informed cycle tokens | cross-attention + memory | memory/query embedding | trajectory extrapolation | False | training auxiliary uses future trajectory embedding; no query ablation |
| PBT/CyclePatch/BatteryMoE | varies by implementation | cycle patches | specialized experts | learned | trajectory head | unknown | not a locked local formal implementation |
| A1R M0 direct | prefix physical features | cycle/state features | direct head | rich/unspecified | direct trajectory | False | historical negative line; no ODE repair |
| A1R M1/M2 | low-dimensional state | state vector | autonomous dynamics | [q,chi,z] bottleneck | ODE/RK4 rollout | risk | identifiability/autonomous rollout failure |
| N1-C0_DIRECT | raw early cycles + legal SOH/CE/EE history | cycle encoder | matched compact Transformer fallback | rich history | direct trajectory head | False | control for query/semantic additions |
| N1-C1_FQD | same as C0 | same cycle encoder | same history encoder | rich H_hist | future-cycle query cross-attention | False | candidate; query gain must be tested |
| N1-C2_DSFQD | same as C1 | same cycle encoder | same history encoder | rich H_hist + q/chi/dq readouts | C1 decoder | False | interpretability may not improve forecasting |
| N1-C3_MOE_DSFQD | same as C2 | same cycle encoder | sparse top-2 MoE history blocks | rich H_hist + readouts | C1 decoder | False | router collapse / unstable gain |

N1 tests the incremental ladder C0→C1→C2→C3. C0 is the matched direct-history control; C1 adds future-cycle queries; C2 adds q/chi/dq readouts and auxiliary supervision; C3 adds top-2 sparse experts with router diagnostics.

A1R remains a negative line for low-dimensional autonomous dynamics. It is not repaired or promoted by this audit.
