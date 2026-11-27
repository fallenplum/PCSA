"""Independent R2 rev3 verification and unit test suite for EO-DDSSM V1."""
from __future__ import annotations

import ast
import copy
import math
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha
from scripts.eo_ddssm_v1 import geometry as geo_mod
from scripts.eo_ddssm_v1 import observer_r2 as obs_mod
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod

EXPECTED_R1_COMMIT = "b64690b4f06121dd66861060cddd336db4287341"


def _scalar_median_float64(vals: List[float]) -> float:
    sv = sorted(vals)
    n = len(sv)
    if n % 2 == 1:
        return sv[n // 2]
    return 0.5 * (sv[n // 2 - 1] + sv[n // 2])


def independent_observer_cpu(
    batch_inputs: Mapping[str, torch.Tensor],
    params: Mapping[str, torch.Tensor],
    *,
    fick_r: Sequence[float] | np.ndarray,
    sV: Sequence[float] | np.ndarray,
    verify_matrix_form: bool = False,
) -> Dict[str, np.ndarray]:
    """Independent scalar/5-vector CPU reference implementation in float64.

    Shares zero code with ``observer_r2.py``. Optionally cross-checks the
    closed-loop step against explicit 5x5 matrix ``F = (I - L C) diag(D)``.
    """
    q_np = batch_inputs["q"].detach().cpu().numpy().astype(np.float64)
    u_np = batch_inputs["u"].detach().cpu().numpy().astype(np.float64)
    ubar_np = batch_inputs["u_bar"].detach().cpu().numpy().astype(np.float64)
    dq_np = batch_inputs["dq"].detach().cpu().numpy().astype(np.float64)
    dt_np = batch_inputs["dt_h"].detach().cpu().numpy().astype(np.float64)
    ev_np = batch_inputs["edge_valid"].detach().cpu().numpy().astype(bool)
    seg_np = batch_inputs["segment_start"].detach().cpu().numpy().astype(bool)
    iq_np = batch_inputs["iq_valid"].detach().cpu().numpy().astype(bool)
    lm_np = batch_inputs["lookup_mask"].detach().cpu().numpy().astype(bool)
    fb_np = batch_inputs["feedback_mask"].detach().cpu().numpy().astype(bool)
    vvis_np = batch_inputs["V_visible"].detach().cpu().numpy().astype(np.float64)
    lidx_np = batch_inputs["lookup_idx"].detach().cpu().numpy()
    lw_np = batch_inputs["lookup_weight"].detach().cpu().numpy().astype(np.float64)

    r_idx_np = batch_inputs["ref_record_idx"].detach().cpu().numpy()
    r_val_np = batch_inputs["ref_record_valid"].detach().cpu().numpy().astype(bool)
    i_idx_np = batch_inputs["ref_interp_idx"].detach().cpu().numpy()
    i_w_np = batch_inputs["ref_interp_weight"].detach().cpu().numpy().astype(np.float64)
    rc_v_np = batch_inputs["ref_curve_V"].detach().cpu().numpy().astype(np.float64)
    rc_u_np = batch_inputs["ref_curve_u"].detach().cpu().numpy().astype(np.float64)
    rc_m_np = batch_inputs["ref_curve_mask"].detach().cpu().numpy().astype(bool)

    tau_np = params["tau"].detach().cpu().numpy().astype(np.float64)
    R_np = params["R"].detach().cpu().numpy().astype(np.float64)
    C_np = params["C"].detach().cpu().numpy().astype(np.float64)
    L_np = params["L"].detach().cpu().numpy().astype(np.float64)
    r_spec = np.asarray(fick_r, dtype=np.float64)
    sV_np = np.asarray(sV, dtype=np.float64)

    b, k, phases, pts = q_np.shape
    z_open = np.zeros((b, k, phases, pts, 5), dtype=np.float64)
    z_ref_interp = np.zeros((b, phases, 5, 64, 5), dtype=np.float64)
    U_ref = np.zeros((b, phases, 64), dtype=np.float64)
    U_ref_support = np.zeros((b, phases, 64), dtype=bool)
    U_lookup = np.zeros((b, k, phases, pts), dtype=np.float64)
    z_prior = np.zeros((b, k, phases, pts, 5), dtype=np.float64)
    z_closed = np.zeros((b, k, phases, pts, 5), dtype=np.float64)
    delta_z = np.zeros((b, k, phases, pts, 5), dtype=np.float64)
    V_prior = np.zeros((b, k, phases, pts), dtype=np.float64)
    innovation = np.zeros((b, k, phases, pts), dtype=np.float64)
    innovation_norm = np.zeros((b, k, phases, pts), dtype=np.float64)
    init_fb = np.zeros((b, k, phases, pts), dtype=bool)
    dyn_fb = np.zeros((b, k, phases, pts), dtype=bool)
    inn_dyn = np.zeros((b, k, phases, pts), dtype=np.float64)
    exposure_edge = np.zeros((b, k, phases, pts), dtype=bool)
    E_total = np.zeros((b, k, phases, 5), dtype=np.float64)
    E_valid = np.zeros((b, k, phases), dtype=bool)
    matrix_max_err = 0.0

    # 1. Open-loop rollout.
    for bi in range(b):
        for ki in range(k):
            for s in range(phases):
                state = np.zeros(5, dtype=np.float64)
                for j in range(pts):
                    if ev_np[bi, ki, s, j]:
                        arg = -dt_np[bi, ki, s, j] * r_spec / tau_np[bi]
                        d_vec = np.exp(arg)
                        b_vec = -np.expm1(arg) * ubar_np[bi, ki, s, j]
                        state = d_vec * state + b_vec
                    else:
                        state = np.zeros(5, dtype=np.float64)
                    z_open[bi, ki, s, j] = state

    # 2. Dynamic U_ref & lookup.
    for bi in range(b):
        for s in range(phases):
            corrected = np.zeros((5, 64), dtype=np.float64)
            for a in range(5):
                if not r_val_np[bi, s, a]:
                    continue
                rk = int(r_idx_np[bi, s, a])
                for g in range(64):
                    if not rc_m_np[bi, s, a, g]:
                        continue
                    jl = int(i_idx_np[bi, s, a, g, 0])
                    jr = int(i_idx_np[bi, s, a, g, 1])
                    wl = float(i_w_np[bi, s, a, g, 0])
                    wr = float(i_w_np[bi, s, a, g, 1])
                    z_g = wl * z_open[bi, rk, s, jl] + wr * z_open[bi, rk, s, jr]
                    z_ref_interp[bi, s, a, g] = z_g
                    corrected[a, g] = (
                        rc_v_np[bi, s, a, g]
                        - R_np[bi, s] * rc_u_np[bi, s, a, g]
                        - float(np.dot(C_np[bi, s], z_g))
                    )
            for g in range(64):
                vals = [float(corrected[a, g]) for a in range(5) if rc_m_np[bi, s, a, g]]
                if len(vals) >= 3:
                    U_ref[bi, s, g] = _scalar_median_float64(vals)
                    U_ref_support[bi, s, g] = True

            for ki in range(k):
                for j in range(pts):
                    if lm_np[bi, ki, s, j]:
                        g0 = int(lidx_np[bi, ki, s, j, 0])
                        g1 = int(lidx_np[bi, ki, s, j, 1])
                        w0 = float(lw_np[bi, ki, s, j, 0])
                        w1 = float(lw_np[bi, ki, s, j, 1])
                        U_lookup[bi, ki, s, j] = w0 * U_ref[bi, s, g0] + w1 * U_ref[bi, s, g1]

    # 3. Closed-loop rollout + feedback classification + rev3 exposure.
    eye5 = np.eye(5, dtype=np.float64)
    for bi in range(b):
        for ki in range(k):
            for s in range(phases):
                state_closed = np.zeros(5, dtype=np.float64)
                state_mat = np.zeros(5, dtype=np.float64)
                c_vec = C_np[bi, s]
                l_vec = L_np[bi, s]
                for j in range(pts):
                    if ev_np[bi, ki, s, j]:
                        arg = -dt_np[bi, ki, s, j] * r_spec / tau_np[bi]
                        d_vec = np.exp(arg)
                        b_vec = -np.expm1(arg) * ubar_np[bi, ki, s, j]
                        zp = d_vec * state_closed + b_vec
                    else:
                        d_vec = np.zeros(5, dtype=np.float64)
                        b_vec = np.zeros(5, dtype=np.float64)
                        zp = np.zeros(5, dtype=np.float64)

                    z_prior[bi, ki, s, j] = zp
                    if lm_np[bi, ki, s, j]:
                        vp = U_lookup[bi, ki, s, j] + R_np[bi, s] * u_np[bi, ki, s, j] + float(np.dot(c_vec, zp))
                    else:
                        vp = 0.0
                    V_prior[bi, ki, s, j] = vp

                    if fb_np[bi, ki, s, j]:
                        e_val = vvis_np[bi, ki, s, j] - vp
                    else:
                        e_val = 0.0
                    innovation[bi, ki, s, j] = e_val
                    innovation_norm[bi, ki, s, j] = e_val / sV_np[s]

                    if iq_np[bi, ki, s, j]:
                        zc = zp + l_vec * e_val
                    else:
                        zc = np.zeros(5, dtype=np.float64)
                    z_closed[bi, ki, s, j] = zc
                    delta_z[bi, ki, s, j] = zc - z_open[bi, ki, s, j]
                    state_closed = zc

                    if verify_matrix_form:
                        if iq_np[bi, ki, s, j]:
                            m_mat = eye5 - np.outer(l_vec, c_vec) if fb_np[bi, ki, s, j] else eye5
                            f_mat = m_mat @ np.diag(d_vec) if ev_np[bi, ki, s, j] else np.zeros((5, 5), dtype=np.float64)
                            g_vec = (m_mat @ b_vec) if ev_np[bi, ki, s, j] else np.zeros(5, dtype=np.float64)
                            if fb_np[bi, ki, s, j]:
                                g_vec = g_vec + l_vec * (vvis_np[bi, ki, s, j] - (U_lookup[bi, ki, s, j] + R_np[bi, s] * u_np[bi, ki, s, j]))
                            state_mat = f_mat @ state_mat + g_vec
                        else:
                            state_mat = np.zeros(5, dtype=np.float64)
                        matrix_max_err = max(matrix_max_err, float(np.max(np.abs(state_mat - zc))))

                    init_fb[bi, ki, s, j] = fb_np[bi, ki, s, j] and seg_np[bi, ki, s, j]
                    dyn_fb[bi, ki, s, j] = fb_np[bi, ki, s, j] and ev_np[bi, ki, s, j]
                    inn_dyn[bi, ki, s, j] = e_val if dyn_fb[bi, ki, s, j] else 0.0

                    if j >= 1 and ev_np[bi, ki, s, j] and ev_np[bi, ki, s, j - 1]:
                        exposure_edge[bi, ki, s, j] = True
                        E_total[bi, ki, s] += 0.5 * (
                            np.square(delta_z[bi, ki, s, j]) + np.square(delta_z[bi, ki, s, j - 1])
                        ) * dq_np[bi, ki, s, j]
                E_valid[bi, ki, s] = bool(exposure_edge[bi, ki, s].any())

    return {
        "z_open": z_open,
        "z_ref_interp": z_ref_interp,
        "U_ref": U_ref,
        "U_ref_support": U_ref_support,
        "U_lookup": U_lookup,
        "z_prior": z_prior,
        "z_closed": z_closed,
        "delta_z": delta_z,
        "V_prior": V_prior,
        "innovation": innovation,
        "innovation_norm": innovation_norm,
        "init_feedback_mask": init_fb,
        "dynamic_feedback_mask": dyn_fb,
        "innovation_dynamic": inn_dyn,
        "exposure_edge": exposure_edge,
        "E_total": E_total,
        "E_valid": E_valid,
        "matrix_max_err": np.asarray(matrix_max_err, dtype=np.float64),
    }


def independent_sequential_fp64_loss_and_grads(
    obs_model: obs_mod.ElectrochemicalObserver,
    batch_inputs: Mapping[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Completely independent differentiable FP64 point-by-point reference."""
    model_copy = copy.deepcopy(obs_model).double().cpu()
    model_copy.zero_grad(set_to_none=True)

    bi = {k: (v.detach().cpu().double() if v.is_floating_point() else v.detach().cpu()) for k, v in batch_inputs.items()}
    b, k, _, pts = bi["q"].shape
    r_spec = model_copy.fick_r

    # Parameter generator
    gen_parts = []
    for s in range(2):
        cm = bi["calib_mask"][:, s]
        cv = torch.where(cm, bi["calib_V_norm"][:, s], torch.zeros_like(bi["calib_V_norm"][:, s]))
        cu = torch.where(cm, bi["calib_u"][:, s], torch.zeros_like(bi["calib_u"][:, s]))
        gen_parts.append(torch.cat((
            cv, cu, cm.double(),
            bi["ref_common_mask"][:, s].double().mean(-1, keepdim=True),
            bi["ref_available"][:, s].double().unsqueeze(-1),
        ), dim=-1))
    gen_in = torch.cat(gen_parts, dim=-1)
    raw = model_copy.param_fc2(torch.nn.functional.silu(model_copy.param_fc1(gen_in)))
    tau = torch.exp(torch.log(model_copy.tau_min) + torch.sigmoid(raw[:, 0]) * (torch.log(model_copy.tau_max) - torch.log(model_copy.tau_min)))
    R = model_copy.R_max.unsqueeze(0) * torch.sigmoid(raw[:, 1:3])
    G = model_copy.G_max.unsqueeze(0) * torch.sigmoid(raw[:, 3:5])
    C = G.unsqueeze(-1) * torch.softmax(model_copy.mode_logits, dim=-1).unsqueeze(0)
    gamma = torch.sigmoid(model_copy.gamma_logit)
    L = gamma.view(1, 2, 1) * C / (C.square().sum(dim=-1, keepdim=True) + model_copy.eps.view(1, 2, 1))

    # Sequential open loop
    z_open_list: List[List[List[List[torch.Tensor]]]] = []
    for b_i in range(b):
        rec_l = []
        for k_i in range(k):
            ph_l = []
            for s in range(2):
                st = torch.zeros(5, dtype=torch.float64)
                pt_l = []
                for j in range(pts):
                    if bi["edge_valid"][b_i, k_i, s, j]:
                        arg = -bi["dt_h"][b_i, k_i, s, j] * r_spec / tau[b_i]
                        st = torch.exp(arg) * st + (-torch.expm1(arg)) * bi["u_bar"][b_i, k_i, s, j]
                    else:
                        st = torch.zeros(5, dtype=torch.float64)
                    pt_l.append(st)
                ph_l.append(torch.stack(pt_l, dim=0))
            rec_l.append(torch.stack(ph_l, dim=0))
        z_open_list.append(torch.stack(rec_l, dim=0))
    z_open = torch.stack(z_open_list, dim=0)

    # Dynamic U_ref with explicit differentiable median
    u_ref_rows = []
    for b_i in range(b):
        ph_u = []
        for s in range(2):
            knot_u = []
            for g in range(64):
                vals = []
                for a in range(5):
                    if bi["ref_record_valid"][b_i, s, a] and bi["ref_curve_mask"][b_i, s, a, g]:
                        rk = int(bi["ref_record_idx"][b_i, s, a].item())
                        jl = int(bi["ref_interp_idx"][b_i, s, a, g, 0].item())
                        jr = int(bi["ref_interp_idx"][b_i, s, a, g, 1].item())
                        wl = bi["ref_interp_weight"][b_i, s, a, g, 0]
                        wr = bi["ref_interp_weight"][b_i, s, a, g, 1]
                        z_g = wl * z_open[b_i, rk, s, jl] + wr * z_open[b_i, rk, s, jr]
                        cor = bi["ref_curve_V"][b_i, s, a, g] - R[b_i, s] * bi["ref_curve_u"][b_i, s, a, g] - (C[b_i, s] * z_g).sum()
                        vals.append(cor)
                if len(vals) >= 3:
                    st_vals, _ = torch.sort(torch.stack(vals))
                    n_v = len(vals)
                    if n_v % 2 == 1:
                        knot_u.append(st_vals[n_v // 2])
                    else:
                        knot_u.append(0.5 * (st_vals[n_v // 2 - 1] + st_vals[n_v // 2]))
                else:
                    knot_u.append(torch.zeros((), dtype=torch.float64))
            ph_u.append(torch.stack(knot_u))
        u_ref_rows.append(torch.stack(ph_u))
    u_ref = torch.stack(u_ref_rows)

    # Closed loop + rev3 exposure
    v_prior_list = []
    e_total_sum = torch.zeros((), dtype=torch.float64)
    dz_sq_sum = torch.zeros((), dtype=torch.float64)
    for b_i in range(b):
        for k_i in range(k):
            for s in range(2):
                st_c = torch.zeros(5, dtype=torch.float64)
                prev_dz = torch.zeros(5, dtype=torch.float64)
                for j in range(pts):
                    if bi["edge_valid"][b_i, k_i, s, j]:
                        arg = -bi["dt_h"][b_i, k_i, s, j] * r_spec / tau[b_i]
                        zp = torch.exp(arg) * st_c + (-torch.expm1(arg)) * bi["u_bar"][b_i, k_i, s, j]
                    else:
                        zp = torch.zeros(5, dtype=torch.float64)
                    if bi["lookup_mask"][b_i, k_i, s, j]:
                        g0 = int(bi["lookup_idx"][b_i, k_i, s, j, 0].item())
                        g1 = int(bi["lookup_idx"][b_i, k_i, s, j, 1].item())
                        ul = bi["lookup_weight"][b_i, k_i, s, j, 0] * u_ref[b_i, s, g0] + bi["lookup_weight"][b_i, k_i, s, j, 1] * u_ref[b_i, s, g1]
                        vp = ul + R[b_i, s] * bi["u"][b_i, k_i, s, j] + (C[b_i, s] * zp).sum()
                    else:
                        vp = torch.zeros((), dtype=torch.float64)
                    v_prior_list.append(vp)
                    e_j = (bi["V_visible"][b_i, k_i, s, j] - vp) if bi["feedback_mask"][b_i, k_i, s, j] else torch.zeros((), dtype=torch.float64)
                    zc = (zp + L[b_i, s] * e_j) if bi["iq_valid"][b_i, k_i, s, j] else torch.zeros(5, dtype=torch.float64)
                    dz = zc - z_open[b_i, k_i, s, j]
                    dz_sq_sum = dz_sq_sum + dz.square().sum()
                    if j >= 1 and bi["edge_valid"][b_i, k_i, s, j] and bi["edge_valid"][b_i, k_i, s, j - 1]:
                        e_total_sum = e_total_sum + (0.5 * (dz.square() + prev_dz.square()) * bi["dq"][b_i, k_i, s, j]).sum()
                    st_c = zc
                    prev_dz = dz

    loss = torch.stack(v_prior_list).square().mean() + e_total_sum / (b * k * 2 * 5) + dz_sq_sum / (b * k * 2 * pts * 5)
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model_copy.named_parameters()}
    return loss.detach(), grads


def make_synthetic_r2_viq(
    b: int = 2,
    *,
    seed: int = 20261127,
    q_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    viq = np.zeros((b, 100, 2, 150, 3), dtype=np.float32)
    mask = np.ones((b, 100, 2, 150), dtype=bool)
    q_grid = np.linspace(0.0, 1.8 * q_scale, 150, dtype=np.float32)
    for bi in range(b):
        for k in range(100):
            drift = 0.002 * k + 0.01 * bi
            # Phase 0: charge
            viq[bi, k, 0, :, 2] = q_grid + np.float32(0.05 * q_scale * (bi + 1))
            viq[bi, k, 0, :, 1] = np.float32(1.4 * q_scale * (1.0 + 0.06 * rng.normal(size=150)))
            viq[bi, k, 0, :, 1] = np.clip(viq[bi, k, 0, :, 1], 0.25 * q_scale, 3.5 * q_scale)
            viq[bi, k, 0, :, 0] = np.float32(3.25 - drift + 0.42 * (q_grid / q_scale) + 0.02 * np.sin(3.0 * q_grid / q_scale))
            # Phase 1: discharge
            viq[bi, k, 1, :, 2] = q_grid
            viq[bi, k, 1, :, 1] = np.float32(-1.6 * q_scale * (1.0 + 0.05 * rng.normal(size=150)))
            viq[bi, k, 1, :, 1] = np.clip(viq[bi, k, 1, :, 1], -3.8 * q_scale, -0.25 * q_scale)
            viq[bi, k, 1, :, 0] = np.float32(4.12 - drift - 0.48 * (q_grid / q_scale) + 0.015 * np.cos(2.5 * q_grid / q_scale))
    return viq, mask


def make_synthetic_r2_cache(
    viq: np.ndarray,
    mask: np.ndarray,
    *,
    view_mode: str = "masked",
    held_voltage_mask: np.ndarray | None = None,
    cutoff: int = 100,
    cal: Mapping[str, Any] | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    fb = geo_mod.fit_source_train_qref_fallback(viq, mask)
    qres = geo_mod.compute_qref_first20(viq, mask, fallback_qref=fb, cutoff=cutoff)
    cache, _ = geo_mod.build_static_cache_batch(
        viq,
        mask,
        qres["Qref"],
        qres["Qref_fallback"],
        role="train",
        view_mode=view_mode,
        cutoff=cutoff,
        held_voltage_mask=held_voltage_mask,
    )
    if cal is None:
        clean_cache = cache if view_mode == "clean" else geo_mod.build_static_cache_batch(
            viq, mask, qres["Qref"], qres["Qref_fallback"], role="train", view_mode="clean", cutoff=cutoff
        )[0]
        cal = geo_mod.calibrate_source_train(clean_cache)
    geo_mod.apply_calib_v_norm(cache, cal)
    return cache, cal


class TestEODDSSMR2(unittest.TestCase):
    """Comprehensive R2 rev3 verification tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cal_isu = obs_mod.load_fold_calibration("ISU_ILCC")
        cls.cal_matr = obs_mod.load_fold_calibration("MATR")

    def test_01_r1_identity_gate_and_allowlist(self) -> None:
        # Git ancestry check
        rc_r1 = subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", EXPECTED_R1_COMMIT, "HEAD"],
            check=False,
        ).returncode
        self.assertEqual(rc_r1, 0, "R1 commit is not ancestor of current HEAD")

        r1_acc = read(ROOT / "research/eo_ddssm_v1_repair/R1_ACCEPTANCE.json")
        r1_man = read(ROOT / "research/eo_ddssm_v1_repair/R1_CACHE_MANIFEST.json")
        self.assertEqual(r1_acc["status"], "PASS")
        self.assertEqual(r1_acc["target_reads"], 0)
        self.assertEqual(r1_acc["training_updates"], 0)
        self.assertEqual(len(r1_man["caches"]), 8)
        for rel, digest in r1_acc["code_sha256"].items():
            self.assertEqual(sha(ROOT / rel), digest, f"R1 code changed: {rel}")
        for name, digest in r1_acc["artifact_sha256"].items():
            self.assertEqual(sha(ROOT / "research/eo_ddssm_v1_repair" / name), digest, f"R1 receipt changed: {name}")
        for key, entry in r1_man["caches"].items():
            self.assertEqual(sha(ROOT / entry["relative_cache_path"]), entry["cache_sha256"], f"R1 cache hash mismatch: {key}")

        # Legacy run.py remains blocked
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.eo_ddssm_v1.run", "source"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("BLOCKED", proc.stderr + proc.stdout)

        # Allowlist must reject forbidden supervision/identity fields
        cache = r1_mod.load_cache(ROOT / r1_man["caches"]["ISU_ILCC__val__masked"]["relative_cache_path"])
        fwd_in = obs_mod.extract_forward_inputs(cache, slice(0, 2), cutoff=100)
        self.assertEqual(set(fwd_in.keys()), set(obs_mod.FORWARD_ALLOWLIST))
        model = obs_mod.ElectrochemicalObserver(self.cal_isu, init_seed=2024)
        for bad_key in ("V_target", "voltage_loss_mask", "orig_v_valid", "Qref", "target_encoded", "score_mask"):
            bad = dict(fwd_in)
            bad[bad_key] = torch.zeros((2, 100), dtype=torch.float32)
            with self.assertRaises(ValueError):
                model(bad)

    def test_02_math_unit_and_rev3_exposure_fp64(self) -> None:
        viq, mask = make_synthetic_r2_viq(b=2, seed=42)
        # Inject mid-curve broken edge on cell 0, rec 1, ph 0 at j=10 (hole at j=9 -> j=10 is segment_start!)
        mask[0, 1, 0, 9] = False
        # Two consecutive occluded V points at j=20,21 and cross-occlusion legal edge j=22
        held = np.zeros_like(mask)
        held[0, 1, 0, 20:22] = True
        held[0, 0, 0, 25:35] = True  # Also hold V in a ref curve to ensure visible-only ref
        # Cell 1: phase 0 has only 2 valid curves (<3 -> no reference)
        mask[1, 2:20, 0, :] = False

        cache, cal = make_synthetic_r2_cache(viq, mask, view_mode="masked", held_voltage_mask=held)
        model = obs_mod.ElectrochemicalObserver(cal, init_seed=2024).double()
        with torch.no_grad():
            # Non-equal R0/R1 and G0/G1 and non-uniform mode_logits
            model.param_fc2.bias.copy_(torch.tensor([0.2, -0.5, 0.4, -0.3, 0.7], dtype=torch.float64))
            model.mode_logits.copy_(torch.tensor([[0.1, -0.2, 0.3, -0.1, 0.0], [-0.2, 0.4, -0.1, 0.2, -0.3]], dtype=torch.float64))
            model.gamma_logit.copy_(torch.tensor([-0.8, -0.4], dtype=torch.float64))

        fwd_in = obs_mod.extract_forward_inputs(cache, cutoff=40, dtype=torch.float64)
        out = model(fwd_in)
        cpu = independent_observer_cpu(
            fwd_in,
            out,
            fick_r=model.fick_r.detach().cpu().numpy(),
            sV=model.sV.detach().cpu().numpy(),
            verify_matrix_form=True,
        )
        self.assertLessEqual(float(cpu["matrix_max_err"]), 1e-12)

        for key in (
            "z_open", "z_ref_interp", "U_ref", "U_lookup",
            "z_prior", "z_closed", "delta_z", "V_prior",
            "innovation", "innovation_norm", "innovation_dynamic", "E_total",
        ):
            actual = out[key].detach().cpu().numpy()
            np.testing.assert_allclose(actual, cpu[key], atol=1e-8, rtol=1e-6, err_msg=f"FP64 mismatch in {key}")
        for bkey in ("U_ref_support", "init_feedback_mask", "dynamic_feedback_mask", "exposure_edge", "E_valid"):
            self.assertTrue(np.array_equal(out[bkey].detach().cpu().numpy(), cpu[bkey]), f"Bool mismatch in {bkey}")

        # Verify distinct R/G across phases
        self.assertNotAlmostEqual(float(out["R"][0, 0]), float(out["R"][0, 1]), places=4)
        self.assertNotAlmostEqual(float(out["G"][0, 0]), float(out["G"][0, 1]), places=4)

        # Verify broken edge at (0, 1, 0, j=10) after hole at j=9
        self.assertEqual(float(out["z_open"][0, 1, 0, 10].abs().max()), 0.0)
        self.assertEqual(float(out["z_prior"][0, 1, 0, 10].abs().max()), 0.0)
        self.assertGreater(float(out["z_closed"][0, 1, 0, 10].abs().max()), 0.0)  # nonzero L * e start correction
        self.assertTrue(bool(out["init_feedback_mask"][0, 1, 0, 10]))
        self.assertFalse(bool(out["dynamic_feedback_mask"][0, 1, 0, 10]))
        self.assertEqual(float(out["innovation_dynamic"][0, 1, 0, 10]), 0.0)
        # j=0, j=1 excluded; j=10 (segment_start) and j=11 (first legal edge after break) excluded; j=12 included
        self.assertFalse(bool(out["exposure_edge"][0, 1, 0, 0]))
        self.assertFalse(bool(out["exposure_edge"][0, 1, 0, 1]))
        self.assertTrue(bool(out["exposure_edge"][0, 1, 0, 2]))
        self.assertFalse(bool(out["exposure_edge"][0, 1, 0, 9]))
        self.assertFalse(bool(out["exposure_edge"][0, 1, 0, 10]))
        self.assertFalse(bool(out["exposure_edge"][0, 1, 0, 11]))
        self.assertTrue(bool(out["exposure_edge"][0, 1, 0, 12]))

        # Two consecutive occluded V points j=20,21 + cross-occlusion edge j=22 MUST NOT break propagation or exposure!
        self.assertFalse(bool(fwd_in["feedback_mask"][0, 1, 0, 20]))
        self.assertFalse(bool(fwd_in["feedback_mask"][0, 1, 0, 21]))
        self.assertTrue(bool(out["exposure_edge"][0, 1, 0, 20]))
        self.assertTrue(bool(out["exposure_edge"][0, 1, 0, 21]))
        self.assertTrue(bool(out["exposure_edge"][0, 1, 0, 22]))
        self.assertGreater(float(out["delta_z"][0, 1, 0, 20].abs().max()), 0.0)
        self.assertGreater(float(out["delta_z"][0, 1, 0, 21].abs().max()), 0.0)

        # Mutual exclusivity & union == feedback_mask
        self.assertFalse(bool((out["init_feedback_mask"] & out["dynamic_feedback_mask"]).any()))
        self.assertTrue(torch.equal(out["init_feedback_mask"] | out["dynamic_feedback_mask"], out["feedback_mask"]))

        # Cell 1 phase 0 has no reference -> U_ref=0, innovation=0, yet E_valid=True and E_total==0 (within FP64 tolerance)!
        self.assertFalse(bool(fwd_in["ref_available"][1, 0]))
        self.assertEqual(float(out["U_ref"][1, 0].abs().max()), 0.0)
        self.assertEqual(float(out["innovation"][1, :, 0].abs().max()), 0.0)
        self.assertTrue(bool(out["E_valid"][1, 0, 0]))
        self.assertLessEqual(float(out["delta_z"][1, :, 0].abs().max()), 1e-12)
        self.assertLessEqual(float(out["E_total"][1, :, 0].abs().max()), 1e-12)

        # gamma = 0 -> closed == open, delta_z == 0, E_total == 0, E_valid unchanged
        model_g0 = copy.deepcopy(model)
        with torch.no_grad():
            model_g0.gamma_logit.fill_(-1e4)
        out_g0 = model_g0(fwd_in)
        self.assertLessEqual(float((out_g0["z_closed"] - out_g0["z_open"]).abs().max()), 1e-12)
        self.assertLessEqual(float(out_g0["E_total"].abs().max()), 1e-12)
        self.assertTrue(torch.equal(out_g0["E_valid"], out["E_valid"]))

        # Zero legal exposure edges -> E_total == 0 and E_valid == False
        no_edge_in = dict(fwd_in)
        no_edge_in["edge_valid"] = torch.zeros_like(fwd_in["edge_valid"])
        out_ne = model(no_edge_in)
        self.assertFalse(bool(out_ne["E_valid"].any()))
        self.assertEqual(float(out_ne["E_total"].abs().max()), 0.0)

        # Fixed-trajectory mask invariance & hand-computed integral + no cross-record/phase bleed
        dz_fix = torch.randn((2, 4, 2, 150, 5), dtype=torch.float64, requires_grad=True)
        dq_fix = (torch.rand((2, 4, 2, 150), dtype=torch.float64) * 0.05 + 1e-3).requires_grad_(True)
        ev_fix = torch.ones((2, 4, 2, 150), dtype=torch.bool)
        ev_fix[:, :, :, 0] = False  # standard j=0 false
        # Put an interior False at j=5 -> excludes j=5 and j=6; verify record boundary at j=0 stays excluded
        ev_fix[:, :, :, 5] = False
        e_ref, ev_ref, exp_edge_ref = obs_mod.compute_exposure_rev3(dz_fix, dq_fix, ev_fix)
        self.assertFalse(bool(exp_edge_ref[:, :, :, 0].any()))
        self.assertFalse(bool(exp_edge_ref[:, :, :, 1].any()))
        self.assertFalse(bool(exp_edge_ref[:, :, :, 5].any()))
        self.assertFalse(bool(exp_edge_ref[:, :, :, 6].any()))
        self.assertTrue(bool(exp_edge_ref[:, :, :, 2].all()))
        self.assertTrue(bool(exp_edge_ref[:, :, :, 7].all()))
        # Hand-compute trapezoidal integral for (0,0,0)
        hand = torch.zeros(5, dtype=torch.float64)
        for j in range(150):
            if j >= 1 and ev_fix[0, 0, 0, j] and ev_fix[0, 0, 0, j - 1]:
                hand = hand + 0.5 * (dz_fix[0, 0, 0, j].square() + dz_fix[0, 0, 0, j - 1].square()) * dq_fix[0, 0, 0, j]
        np.testing.assert_allclose(e_ref[0, 0, 0].detach().numpy(), hand.detach().numpy(), atol=1e-12, rtol=1e-12)

        # Verify excluded direct dq positions have zero gradient in compute_exposure_rev3
        e_ref.sum().backward()
        self.assertEqual(float(dq_fix.grad[~exp_edge_ref].abs().max()), 0.0)
        # Note: j=0 is never an endpoint of any valid exposure_edge (since j=1 is also excluded when j=0 is False),
        # and at j=5 (~edge_valid), j=5 is excluded AND j=6 is excluded, so dz_fix[5] is NOT touched by any active term!
        self.assertEqual(float(dz_fix.grad[:, :, :, 0].abs().max()), 0.0)
        self.assertEqual(float(dz_fix.grad[:, :, :, 5].abs().max()), 0.0)

        # Independent FP64 sequential autograd gradient comparison!
        model.zero_grad(set_to_none=True)
        out_g = model(fwd_in)
        loss_vec = (
            out_g["V_prior"].square().mean()
            + out_g["E_total"].sum() / (2 * 40 * 2 * 5)
            + out_g["delta_z"].square().sum() / (2 * 40 * 2 * 150 * 5)
        )
        loss_vec.backward()
        ref_loss, ref_grads = independent_sequential_fp64_loss_and_grads(model, fwd_in)
        self.assertLessEqual(abs(float(loss_vec.detach()) - float(ref_loss)), 1e-8)
        for pname, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {pname}")
            np.testing.assert_allclose(
                p.grad.detach().cpu().numpy(),
                ref_grads[pname].numpy(),
                atol=1e-8,
                rtol=1e-6,
                err_msg=f"FP64 parameter gradient mismatch for {pname}",
            )

    def test_03_real_dynamic_replay_and_real_batch_gradients(self) -> None:
        r1_man = read(ROOT / "research/eo_ddssm_v1_repair/R1_CACHE_MANIFEST.json")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        for fold, cal in (("ISU_ILCC", self.cal_isu), ("MATR", self.cal_matr)):
            model = obs_mod.ElectrochemicalObserver(cal, init_seed=2024).to(device)
            for role in ("train", "val"):
                for view_mode in ("clean", "masked"):
                    key = f"{fold}__{role}__{view_mode}"
                    cache = r1_mod.load_cache(ROOT / r1_man["caches"][key]["relative_cache_path"])
                    fwd_in = obs_mod.extract_forward_inputs(cache, slice(0, 8), cutoff=100, device=device)
                    with torch.no_grad():
                        out = model(fwd_in)
                    cpu = independent_observer_cpu(
                        fwd_in,
                        out,
                        fick_r=model.fick_r.detach().cpu().numpy(),
                        sV=model.sV.detach().cpu().numpy(),
                    )
                    for fkey in (
                        "z_open", "z_ref_interp", "U_ref", "U_lookup",
                        "z_prior", "z_closed", "delta_z", "V_prior",
                        "innovation", "innovation_norm", "innovation_dynamic", "E_total",
                    ):
                        np.testing.assert_allclose(
                            out[fkey].detach().cpu().numpy(),
                            cpu[fkey],
                            atol=1e-5,
                            rtol=1e-4,
                            err_msg=f"Real replay mismatch in {key}/{fkey}",
                        )
                    for bkey in ("U_ref_support", "init_feedback_mask", "dynamic_feedback_mask", "exposure_edge", "E_valid"):
                        self.assertTrue(
                            np.array_equal(out[bkey].detach().cpu().numpy(), cpu[bkey]),
                            f"Real bool mismatch in {key}/{bkey}",
                        )

            # Real masked train batch backward: V_prior masked loss (0.2V scale) + state/exposure scalar
            mkey = f"{fold}__train__masked"
            mcache = r1_mod.load_cache(ROOT / r1_man["caches"][mkey]["relative_cache_path"])
            fwd_m = obs_mod.extract_forward_inputs(mcache, slice(0, 8), cutoff=100, device=device)
            v_target = torch.from_numpy(np.ascontiguousarray(mcache["V_target"][:8])).to(device=device, dtype=torch.float32)
            v_loss_mask = torch.from_numpy(np.ascontiguousarray(mcache["voltage_loss_mask"][:8])).to(device=device)
            self.assertGreater(int(v_loss_mask.sum()), 0)

            model.zero_grad(set_to_none=True)
            out_m = model(fwd_m)
            # Dynamic U_ref parameter dependence check
            model_pert = copy.deepcopy(model)
            with torch.no_grad():
                model_pert.param_fc2.bias.add_(0.25)
                u_ref_pert = model_pert(fwd_m)["U_ref"]
            self.assertGreater(float((u_ref_pert - out_m["U_ref"]).abs().max()), 1e-6)

            v_loss = ((out_m["V_prior"][v_loss_mask] - v_target[v_loss_mask]) / 0.2).square().mean()
            st_loss = out_m["delta_z"].square().mean() + out_m["E_total"].mean()
            total_loss = v_loss + st_loss
            total_loss.backward()
            for pname, p in model.named_parameters():
                self.assertIsNotNone(p.grad, f"{fold}: missing grad for {pname}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"{fold}: nonfinite grad for {pname}")
                self.assertGreater(float(p.grad.norm()), 0.0, f"{fold}: zero grad for {pname}")

        # Fail-closed nonfinite input rejection
        bad_in = dict(fwd_m)
        bad_q = bad_in["q"].clone()
        bad_q[0, 0, 0, 0] = float("nan")
        bad_in["q"] = bad_q
        with self.assertRaises(ValueError):
            model(bad_in)

        # Empty slot / invalid knot zero gradient check on z_ref_interp
        rc_v = fwd_m["ref_curve_V"].clone().requires_grad_(True)
        test_in = dict(fwd_m)
        test_in["ref_curve_V"] = rc_v
        out_slot = model(test_in)
        out_slot["U_ref"].sum().backward()
        self.assertEqual(float(rc_v.grad[~fwd_m["ref_curve_mask"]].abs().max()), 0.0)

    def test_04_isolation_prefix_slice_and_clean_masked_invariance(self) -> None:
        viq, mask = make_synthetic_r2_viq(b=2, seed=101)
        cache_masked, cal = make_synthetic_r2_cache(viq, mask, view_mode="masked")
        held = cache_masked["held_v_mask"]

        # 1. Hidden-V NaN / Inf / extreme perturbation -> R1 rebuild -> zero diff on all R2 outputs
        viq_pert = viq.copy()
        hv_idx = np.argwhere(held)
        for i, (bi, k, s, j) in enumerate(hv_idx):
            viq_pert[bi, k, s, j, 0] = np.float32(
                float("nan") if i % 4 == 0 else float("inf") if i % 4 == 1 else 1e9 if i % 4 == 2 else -1e9
            )
        cache_pert, _ = make_synthetic_r2_cache(viq_pert, mask, view_mode="masked", held_voltage_mask=held, cal=cal)
        model = obs_mod.ElectrochemicalObserver(cal, init_seed=2024)
        with torch.no_grad():
            out_base = model(obs_mod.extract_forward_inputs(cache_masked, cutoff=100))
            out_pert = model(obs_mod.extract_forward_inputs(cache_pert, cutoff=100))
        for k in out_base:
            self.assertTrue(torch.equal(out_base[k], out_pert[k]), f"Hidden V leaked into {k}")

        # 2. Record >= 20 perturbation: 100-dim input, 5 params, C, L, U_ref unchanged
        viq_late = viq.copy()
        viq_late[:, 20:, :, :, 0] += np.float32(0.15)
        viq_late[:, 20:, :, :, 1] *= np.float32(1.2)
        cache_late, _ = make_synthetic_r2_cache(viq_late, mask, view_mode="masked", held_voltage_mask=held, cal=cal)
        with torch.no_grad():
            out_late = model(obs_mod.extract_forward_inputs(cache_late, cutoff=100))
        for k in ("param_gen_input", "tau", "R", "G", "C", "L", "U_ref"):
            self.assertTrue(torch.equal(out_base[k], out_late[k]), f"Late record >=20 leaked into {k}")
        self.assertGreater(float((out_base["z_open"][:, 20:] - out_late["z_open"][:, 20:]).abs().max()), 1e-4)

        # 3. Prefix-slice equivalence on both clean and masked views (K=40, 60, 80 vs K=100[:K])
        cache_clean, _ = make_synthetic_r2_cache(viq, mask, view_mode="clean", cal=cal)
        for view_name, c_obj in (("clean", cache_clean), ("masked", cache_masked)):
            in100 = obs_mod.extract_forward_inputs(c_obj, cutoff=100)
            out100 = model(in100)
            for k_cut in (40, 60, 80):
                ink = obs_mod.extract_forward_inputs(c_obj, cutoff=k_cut)
                outk = model(ink)
                for pkey in ("param_gen_input", "tau", "R", "G", "C", "L", "U_ref"):
                    self.assertTrue(torch.allclose(outk[pkey], out100[pkey], atol=1e-6, rtol=1e-5), f"{view_name} K={k_cut} {pkey} mismatch")
                for tkey in ("z_open", "z_prior", "z_closed", "delta_z", "V_prior", "innovation", "innovation_dynamic", "E_total"):
                    self.assertTrue(torch.allclose(outk[tkey], out100[tkey][:, :k_cut], atol=1e-5, rtol=1e-4), f"{view_name} K={k_cut} {tkey} mismatch")
                for mkey in ("init_feedback_mask", "dynamic_feedback_mask", "exposure_edge", "E_valid"):
                    self.assertTrue(torch.equal(outk[mkey], out100[mkey][:, :k_cut]), f"{view_name} K={k_cut} {mkey} mismatch")

        # 4. Joint K100 + 0.25*K60 gradient equivalence: slice reuse vs two Module1 forwards
        m_reuse = copy.deepcopy(model)
        m_sep = copy.deepcopy(model)
        m_reuse.zero_grad(set_to_none=True)
        out_r = m_reuse(obs_mod.extract_forward_inputs(cache_masked, cutoff=100))
        loss_r = out_r["V_prior"].square().mean() + 0.25 * out_r["V_prior"][:, :60].square().mean() + out_r["E_total"][:, :60].mean()
        loss_r.backward()

        m_sep.zero_grad(set_to_none=True)
        out_s100 = m_sep(obs_mod.extract_forward_inputs(cache_masked, cutoff=100))
        out_s60 = m_sep(obs_mod.extract_forward_inputs(cache_masked, cutoff=60))
        loss_s = out_s100["V_prior"].square().mean() + 0.25 * out_s60["V_prior"].square().mean() + out_s60["E_total"].mean()
        loss_s.backward()
        for pname, p in m_reuse.named_parameters():
            np.testing.assert_allclose(
                p.grad.detach().numpy(),
                dict(m_sep.named_parameters())[pname].grad.detach().numpy(),
                atol=1e-6,
                rtol=1e-5,
                err_msg=f"Joint slice-reuse gradient mismatch for {pname}",
            )

        # 5. Paired real clean vs masked rev3 exposure support & dq invariance across all 4 source roles
        r1_man = read(ROOT / "research/eo_ddssm_v1_repair/R1_CACHE_MANIFEST.json")
        for fold, cal_f in (("ISU_ILCC", self.cal_isu), ("MATR", self.cal_matr)):
            mod_f = obs_mod.ElectrochemicalObserver(cal_f, init_seed=2024)
            for role in ("train", "val"):
                cc = r1_mod.load_cache(ROOT / r1_man["caches"][f"{fold}__{role}__clean"]["relative_cache_path"])
                cm = r1_mod.load_cache(ROOT / r1_man["caches"][f"{fold}__{role}__masked"]["relative_cache_path"])
                ic = obs_mod.extract_forward_inputs(cc, slice(0, 8), cutoff=100)
                im = obs_mod.extract_forward_inputs(cm, slice(0, 8), cutoff=100)
                with torch.no_grad():
                    oc = mod_f(ic)
                    om = mod_f(im)
                self.assertTrue(torch.equal(ic["edge_valid"], im["edge_valid"]))
                self.assertTrue(torch.equal(oc["exposure_edge"], om["exposure_edge"]))
                self.assertTrue(torch.equal(oc["E_valid"], om["E_valid"]))
                self.assertEqual(float((oc["exposure_dq"] - om["exposure_dq"]).abs().max()), 0.0)

    def test_05_ast_structure_and_gpu_cpu_execution(self) -> None:
        src = (ROOT / "scripts/eo_ddssm_v1/observer_r2.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        # Verify no torch.eye / 5x5 matrix construction in observer_r2.py
        self.assertNotIn("torch.eye", src)
        self.assertNotIn("matmul", src)
        # Verify forward() has no nested loops (no B*K*2 loop) and at most 2 flat loops (j in POINTS + finite check)
        fwd_fn = next(
            node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "forward"
        )
        fwd_fors = [node for node in ast.walk(fwd_fn) if isinstance(node, ast.For)]
        self.assertLessEqual(len(fwd_fors), 2)
        for loop_node in fwd_fors:
            nested = [n for n in ast.walk(loop_node) if isinstance(n, ast.For) and n is not loop_node]
            self.assertEqual(len(nested), 0, "Nested loop found in forward()")

        if torch.cuda.is_available():
            r1_man = read(ROOT / "research/eo_ddssm_v1_repair/R1_CACHE_MANIFEST.json")
            cache = r1_mod.load_cache(ROOT / r1_man["caches"]["ISU_ILCC__train__masked"]["relative_cache_path"])
            device = torch.device("cuda")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            model = obs_mod.ElectrochemicalObserver(self.cal_isu, init_seed=2024).to(device)
            for bs in (1, 8):
                fwd = obs_mod.extract_forward_inputs(cache, slice(0, bs), cutoff=100, device=device)
                model.zero_grad(set_to_none=True)
                out = model(fwd)
                loss = out["V_prior"].square().mean() + out["E_total"].mean()
                loss.backward()
                torch.cuda.synchronize()
                self.assertTrue(torch.isfinite(loss).item())

    def test_06_r2_acceptance_receipts_complete(self) -> None:
        for fname in ("R2_MODEL_SPEC.json", "R2_ACCEPTANCE.json", "R2_REFERENCE_REPLAY.json", "R2_RUNTIME_PROFILE.json"):
            fpath = ROOT / "research/eo_ddssm_v1_repair" / fname
            self.assertTrue(fpath.is_file(), f"Missing R2 receipt {fname}")
        acc = read(ROOT / "research/eo_ddssm_v1_repair/R2_ACCEPTANCE.json")
        self.assertEqual(acc["status"], "PASS")
        self.assertEqual(acc["training_updates"], 0)
        self.assertEqual(acc["optimizer_updates"], 0)
        self.assertEqual(acc["target_reads"], 0)
        self.assertEqual(acc["target_scoring"], 0)
        self.assertFalse(acc["source_selection_sealed"])


if __name__ == "__main__":
    unittest.main()
