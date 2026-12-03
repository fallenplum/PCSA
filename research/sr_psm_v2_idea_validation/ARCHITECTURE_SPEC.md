# SR-PSM V2 Architecture Specification

- Spec Version: `sr_psm_v2_idea_validation_v1`
- Branch: `codex/sr-psm-v2-idea-validation`
- Candidate Name: **Mamba-inspired Physics-Structured Selective State Space Model with Autonomous Degradation Dynamics (SR-PSM V2)**

> **Implementation Naming Disclosure**: Module 2 is implemented in PyTorch as an input-conditioned block-structured affine state-space recurrence with exact sequential reference and Hillis-Steele parallel associative prefix scan (`(A2, b2) o (A1, b1) = (A2 @ A1, A2 @ b1 + b2)`), rather than wrapping standard Mamba CUDA fused kernels. Accordingly, this architecture is referred to accurately as a *Mamba-inspired physics-structured selective SSM*.

---

## 1. Experimental Arms & Strict Single-Mechanism Contrast

| Arm | Description | Total Params | Active Trainable Params | Disconnected Params |
|---|---|---:|---:|---:|
| `V2-C0` | Historical sealed EO-DDSSM `Route-10` (reused verbatim from P1-B1) | 101,459 | 101,459 | 0 |
| `V2-C1` | Self-ref 1st-order polarization observer + partitioned selective SSM (`m=16`) + autonomous dynamics with `a = 0` | 74,256 | 73,021 | 1,235 |
| `V2-C2` | Identical to `V2-C1` in architecture, initialization, Anchor head, loss, and ODE integrator; enables bounded damage feedback `a >= 0` | 74,256 | 74,256 | 0 |

### Parameter Breakdown (`V2-C1` / `V2-C2`)
- `module1_observer`: `3,430`
- `module1_point_mlp`: `1,600`
- `module1_record_proj`: `35,584`
- `module2_ssm`: `11,076`
- `anchor_head` (`state_to_anchor` + `anchor_mlp`): `10,753`
- `module3_dynamics`: `11,813` (in `V2-C1`, the 19 output rows `[a, D_c, w, beta_0..15]` of `dynamics.param_mlp.2` totaling `19 * 65 = 1,235` scalars are structurally disconnected and receive exact zero gradients)

> **Bundled vs Single-Mechanism Distinction**: Comparing `V2-C1` vs `V2-C0` simultaneously changes the intra-record observer (5D Fick spectrum to 1st-order lumped polarization), cross-record SSM state structure, and future trajectory readout (query MLP to autonomous ODE), so `C1 vs C0` evaluates the bundled V2 architectural redesign. Comparing `V2-C2` vs `V2-C1` isolates the single mechanism of bounded accumulated-damage rate feedback (`a >= 0` vs `a = 0`) under identical initial weights and optimization.

---

## 2. Module 1: Self-Referenced 1st-Order Lumped Polarization Observer (`scripts/sr_psm_v2/observer.py`)

### 2.1 Self-Reference Construction & Causal Boundary Disclosure
- Inherits the validated V1 first-20-cycle per-cell individual reference mechanism on charge (`phase 0`) and discharge (`phase 1`):
  - `Q_ref`: per-cell median legal discharge span across records `0..19` (with source-train median fallback if unavailable). Note: because `U_ref` and `Q_ref` use records `0..min(20, K)-1`, they constitute early-prefix individual reference statistics rather than online step-by-step causal references within the first 20 cycles; for auxiliary cutoffs `K in {40, 60, 80}`, records `>= K` are strictly excluded.
  - `U_ref(q)`, `u_ref(q)`: supported medians across up to 5 reference curves on common 64-knot normalized capacity grids.
- Normalized current unit: `u = I / Q_ref` (in `h^-1`), normalized capacity coordinate `q` relative to record start.

### 2.2 Verified Current Sign Convention & Response Residual
Verified directly on `ISU_ILCC` and `MATR` R1 static caches:
- Phase 0 (charge): `u > 0` (`100%` positive on valid points).
- Phase 1 (discharge): `u < 0` (`100%` negative on valid points).
- Matching `scripts/eo_ddssm_v1/observer_r2.py` (`V_prior = U_lookup + R * u + sum C_k z_k`, `e_V = V - V_prior`), the self-referenced polarization recurrence and residual are:
  - `delta_V = V_visible - U_ref(q)` (on `feedback_mask`)
  - `delta_u = u - u_ref(q)` (on `iq_valid & lookup_mask`)
  - `a_j = exp(-dt_j / tau_p)`, `p_j = a_j * p_{j-1} + (1 - a_j) * R_p * delta_u_bar_j` (`0` at invalid points or `segment_start`; no cross-phase or cross-gap integration)
  - `e_V = delta_V - R_ohm * delta_u - p_j` (on `feedback_mask`).
- Per-cell phase parameters `(tau_p[b, 2], R_p[b, 2], R_ohm[b, 2])` are mapped from the static 100-dim first-20 summary within frozen source-train calibration bounds (`tau_p in [tau_min, tau_max]`, `R_p, R_ohm in [0, R_max]`). Because `u` is normalized by `Q_ref`, `R_p` and `R_ohm` are effective voltage-to-`(I/Q_ref)` gains (`V*h`), not physical resistance in Ohms.
- Preserves legal absolute VIQ cues (`v_abs_norm = (V_visible - calib_V_mean) / calib_V_std`, `u`, `q`, `log1p(dt_h)`) alongside self-referenced signals `(p/sV, e_V/sV, delta_V/sV, R_ohm*delta_u/sV, delta_u)` and phase/validity masks inside the 16-dim point encoder -> ordered pooling `[B, K, 458]` + shared record stats `[B, K, 20]` + observer residual/polarization summary `[B, K, 12]` -> `tokens [B, K, 64]`.
- Auxiliary voltage loss strictly remains disabled: `lambda_V = 0.0`.

---

## 3. Module 2: Physics-Neural Partitioned Selective SSM (`scripts/sr_psm_v2/ssm.py`)

### 3.1 Partitioned State & Prefix Observations
- Cross-record state: `h_k = [d_k, r_k, z_k]` in `R^{18}` (`d_k`: apparent macroscopic relative capacity loss, `r_k`: apparent degradation rate per 1000 cycles, `z_k`: `m = 16` neural memory; `d_k, r_k` unconstrained in sign during early cycles to allow capacity activation).
- Direct relative capacity observation on discharge (`phase 1`):
  - Discharge voltage-window comparability checks: `>= 16` visible voltage points, `S_dis_valid`, `0.05 < S_dis <= 2.0`, `integrated_dq_dis >= 0.80 * S_dis`, voltage span within `[0.85, 1.15]` of cell's early-20 reference span, and `|v_min - v_min_ref|`, `|v_max - v_max_ref| <= 0.15 * ref_span`.
  - Valid comparable mask `m_Q,k`; safe cleaned log-ratio `l_k = -log(S_dis)` when `m_Q,k = 1`, else `0.0`.
  - Independent voltage quality `m_V,k = feedback_points / iq_valid_points` in `[0, 1]`.

### 3.2 Structured Selective Transition & Innovation Update
With slow time step `delta_k = 1 / 1000` (thousand cycles):
- Prior transition matrix `Abar_k`:
  - `d_k^- = d_{k-1} + delta_k * r_{k-1}`
  - `r_k^- = exp(-gamma_k * delta_k) * r_{k-1} + w_k^T z_{k-1} + b_{r,k}`
  - `z_k^- = diag(exp(-lambda_{z,k} * delta_k)) * z_{k-1} + b_{z,k}`
  - Selective parameters `(gamma_k, lambda_{z,k}, w_k, b_{r,k}, b_{z,k})` depend strictly on current/prefix observables `[tokens_k, c_V,k]` (never reading `h_{k-1}` or future records `> k`).
- Observation operator `C_Q = [1, 0, ..., 0]` and selective gain `K_Q,k = [K_d,k, K_r,k, K_z,k]`:
  - `K_d,k = m_Q,k * sigmoid(...)` in `[0, 1]`
  - `K_r,k = m_Q,k * 50.0 * sigmoid(...)` in `[0, 50]`
  - `K_z,k = m_Q,k * 5.0 * tanh(...)` in `[-5, 5]`
  - Strictly zero when `m_Q,k = 0`.
- Unified affine recurrence `h_k = Atilde_k h_{k-1} + btilde_k`, with `Atilde_k = (I - K_Q,k C_Q) Abar_k`, `btilde_k = (I - K_Q,k C_Q) b_{prior,k} + K_Q,k l_k`, and `(Atilde_k = I, btilde_k = 0)` when `~record_valid_k`. Computed via parallel Hillis-Steele associative scan and verified against the explicit sequential loop.

---

## 4. Direct K100 Anchor Head (`scripts/sr_psm_v2/model.py`)
- Uses `summary_tokens = [mean_valid(tokens), last_valid(tokens)]` (`128` dims) plus lightweight state bridge `Linear(18, 128)(h_K)` passed through `anchor_mlp: 128 -> 64 -> 1 (SiLU)`.
- Identical across `V2-C1` and `V2-C2`, trained with the same encoded K100 + K40/60/80 anchor MSE loss, with no `SOH <= 1` hard clamp.

---

## 5. Module 3: Autonomous Degradation Dynamics (`scripts/sr_psm_v2/dynamics.py`)

### 5.1 Coordinate, Initial Condition, and Fixed-Per-Cell ODE Parameters
- Prediction coordinate: `s = (cycle - K) / 1000` (`K = 100` at inference/main loss; `K in {40, 60, 80}` for auxiliary prefix training so aux tasks never read `K100`).
- Initial state at `s = 0`: `D(0) = 0`, `r(0) = R0_MAX * tanh(softplus(r_K, beta=20) / R0_MAX)` (bounded non-negative explicit map from Module 2 macroscopic rate `r_K`), `z(0) = z_K`.
- Fixed-per-cell parameter generator `Linear(146 -> 64 -> 37)` maps `[h_K, summary_tokens]` once per trajectory to `(r_b, a, D_c, w, gamma, Lambda, beta)` within source-train-justified locked bounds (`r_b in [0, 0.8]`, `a = 0` in C1 and `a in [0, 1.2]` in C2, `D_c in [0.02, 0.45]`, `w in [0.02, 0.25]`, `gamma in [0.2, 8.0]`, `Lambda in [0.1, 5.0]^16`, `beta in [-2, 2]^16`).

### 5.2 Equations, Numerical Integration, and Known Limitation
- Continuous system:
  - `dD/ds = r`
  - `dr/ds = gamma * [R(D, z) - r]`, `R(D, z) = r_b + a * sigmoid((D - D_c)/w + beta^T tanh(z))`
  - `dz/ds = -Lambda * z`
- Readout: `SOH_hat(s) = Anchor_hat_native * exp(-D(s))`, satisfying `SOH_hat(0) == Anchor_hat_native` strictly.
- Numerical integrator: step-wise frozen-`R` semi-analytic recurrence using `-expm1(-gamma * ds) / gamma` on a query-aligned mesh with locked `max_substep_cycles = 10` (`z(s)` and exponential factors vectorized on GPU; scalar `(D, r)` recurrence and exact discrete reverse-mode adjoint executed in TorchScript on CPU to avoid WDDM kernel-launch latency while preserving exact FP32 math).
- **Explicit Structural Limitation (No Reversible Recovery Branch)**: Because `r >= 0` implies `D(s)` is monotonically non-decreasing (`dD/ds >= 0`), `SOH_hat(s)` cannot rise above `Anchor_hat` during future capacity recovery / reactivation events. This error component is measured explicitly in `ANCHOR_CHANGE_DECOMPOSITION.csv`.
