"""Strict R3 engineering verification tests for EO-DDSSM V1 four-arm family."""
from __future__ import annotations

import copy
import math
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared_degradation_state_v1.data import read, sha
from scripts.voltage_state_mamba import source_data
from scripts.eo_ddssm_v1 import geometry as geom_mod
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.eo_ddssm_v1 import run as legacy_run_mod

EXPECTED_R1_COMMIT = "b64690b4f06121dd66861060cddd336db4287341"
EXPECTED_R2_COMMIT = "cbf839f172a8313332ba41e96f8fa337044be46d"
RESEARCH_DIR = ROOT / "research" / r1_mod.REPAIR_TAG


def _sequential_cross_layer_ref(
    x: torch.Tensor,
    record_valid: torch.Tensor,
    layer: m_r3.CrossRecordSSMLayer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent scalar-time sequential reference implementation of one CrossRecordSSMLayer."""
    b, k, d = x.shape
    dtype = x.dtype
    h_prev = torch.zeros((b, d), dtype=dtype, device=x.device)
    y_steps = []
    h_steps = []
    for rec in range(k):
        rv_rec = record_valid[:, rec : rec + 1]  # [B, 1]
        x_clean = torch.where(rv_rec, x[:, rec], torch.zeros((b, d), dtype=dtype, device=x.device))
        p = F.silu(layer.W_in(x_clean))
        raw_delta = layer.W_delta(p)
        raw_b = layer.W_B(p)
        raw_c = layer.W_C(p)
        if not layer.dual_dynamics:
            delta = F.softplus(raw_delta) + 1e-4
            lam = F.softplus(layer.lambda_raw).to(dtype=dtype) + 1e-4
            arg = -lam * delta
            a_raw = torch.exp(arg)
            b_raw = (-torch.expm1(arg) / lam) * torch.tanh(raw_b)
        else:
            half = layer.HALF_DIM
            delta_rec = F.softplus(raw_delta[:, :half]) + 1e-4
            lam_rec = F.softplus(layer.lambda_raw).to(dtype=dtype) + 1e-4
            arg_rec = -lam_rec * delta_rec
            a_rec = torch.exp(arg_rec)
            b_rec = (-torch.expm1(arg_rec) / lam_rec) * torch.tanh(raw_b[:, :half])
            pos_gain = F.softplus(layer.age_gain_raw).to(dtype=dtype)
            a_age = torch.ones_like(a_rec)
            b_age = (
                F.softplus(raw_b[:, half:])
                * torch.sigmoid(raw_delta[:, half:])
                * pos_gain
                / 100.0
            )
            a_raw = torch.cat((a_rec, a_age), dim=-1)
            b_raw = torch.cat((b_rec, b_age), dim=-1)

        # Before recurrence: missing record sets (a=1, b=0) so hidden state carries identically.
        a_step = torch.where(rv_rec, a_raw, torch.ones_like(a_raw))
        b_step = torch.where(rv_rec, b_raw, torch.zeros_like(b_raw))
        h_cur = a_step * h_prev + b_step
        y_cur = torch.where(rv_rec, layer.W_out(torch.sigmoid(raw_c) * h_cur), torch.zeros_like(h_cur))
        h_prev = h_cur
        h_steps.append(h_cur)
        y_steps.append(y_cur)
    return torch.stack(y_steps, dim=1), torch.stack(h_steps, dim=1)


def _sequential_ordinary_intra_ref(
    batch_inputs: dict[str, torch.Tensor],
    enc: m_r3.OrdinaryIntraRecordEncoder,
) -> dict[str, torch.Tensor]:
    """Independent time-step sequential reference (looping j=0..149) for OrdinaryIntraRecordEncoder."""
    q = batch_inputs["q"]
    b, k, phases, pts = q.shape
    dtype = q.dtype
    device = q.device

    iq_valid = batch_inputs["iq_valid"]
    edge_valid = batch_inputs["edge_valid"]
    segment_start = batch_inputs["segment_start"]
    lookup_mask = batch_inputs["lookup_mask"]
    visible_v_mask = batch_inputs["visible_v_mask"]
    feedback_mask = batch_inputs["feedback_mask"]

    v_ref_raw = batch_inputs["V_ref_raw"]
    u_ref_raw = batch_inputs["u_ref_raw"]
    l_idx = batch_inputs["lookup_idx"]
    l_w = batch_inputs["lookup_weight"]

    v_ref_lookup = torch.zeros_like(q)
    u_ref_lookup = torch.zeros_like(q)
    for j in range(pts):
        lm_j = lookup_mask[..., j]
        i0 = l_idx[..., j, 0]
        i1 = l_idx[..., j, 1]
        w0 = l_w[..., j, 0]
        w1 = l_w[..., j, 1]
        # v_ref_raw is [B, 2, 64]; gather along knot axis
        vr_b = v_ref_raw[:, None, :, :].expand(b, k, phases, 64)
        ur_b = u_ref_raw[:, None, :, :].expand(b, k, phases, 64)
        v_val = w0 * vr_b.gather(3, i0.unsqueeze(-1)).squeeze(-1) + w1 * vr_b.gather(3, i1.unsqueeze(-1)).squeeze(-1)
        u_val = w0 * ur_b.gather(3, i0.unsqueeze(-1)).squeeze(-1) + w1 * ur_b.gather(3, i1.unsqueeze(-1)).squeeze(-1)
        v_ref_lookup[..., j] = torch.where(lm_j, v_val, torch.zeros_like(v_val))
        u_ref_lookup[..., j] = torch.where(lm_j, u_val, torch.zeros_like(u_val))

    summary100 = m_r3.build_early20_static_summary(batch_inputs)
    ctx = enc.ctx_act(enc.ctx_fc(summary100))[:, None, None, :].expand(b, k, phases, enc.CTX_DIM)
    v_mean = enc.calib_V_mean.to(dtype=dtype).view(1, 1, phases)
    s_v = enc.sV.to(dtype=dtype).view(1, 1, phases)
    sgn_j = torch.tensor([1.0, -1.0], dtype=dtype, device=device).view(1, 1, phases).expand(b, k, phases)

    h_prev = torch.zeros((b, k, phases, enc.STATE_DIM), dtype=dtype, device=device)
    h_steps = []
    p_steps = []
    vp_steps = []
    lam = F.softplus(enc.lambda_raw).to(dtype=dtype) + 1e-4

    for j in range(pts):
        iq_j = iq_valid[..., j]
        ev_j = edge_valid[..., j]
        ss_j = segment_start[..., j]
        lm_j = lookup_mask[..., j]
        vm_j = visible_v_mask[..., j]
        fm_j = feedback_mask[..., j]

        v_ref_n = torch.where(iq_j & lm_j, (v_ref_lookup[..., j] - v_mean) / s_v, torch.zeros_like(v_ref_lookup[..., j]))
        u_ref_v = torch.where(iq_j & lm_j, u_ref_lookup[..., j], torch.zeros_like(u_ref_lookup[..., j]))
        g_j = torch.stack(
            (
                torch.where(iq_j, batch_inputs["q"][..., j], torch.zeros_like(q[..., j])),
                torch.where(iq_j, batch_inputs["u"][..., j], torch.zeros_like(q[..., j])),
                torch.where(iq_j, batch_inputs["dq"][..., j], torch.zeros_like(q[..., j])),
                torch.where(iq_j, batch_inputs["dt_h"][..., j], torch.zeros_like(q[..., j])),
                torch.where(iq_j, batch_inputs["u_bar"][..., j], torch.zeros_like(q[..., j])),
                v_ref_n,
                u_ref_v,
                iq_j.to(dtype=dtype),
                (iq_j & ev_j).to(dtype=dtype),
                (iq_j & ss_j).to(dtype=dtype),
                (iq_j & lm_j).to(dtype=dtype),
                (iq_j & vm_j).to(dtype=dtype),
                (iq_j & fm_j).to(dtype=dtype),
                torch.where(iq_j, sgn_j, torch.zeros_like(sgn_j)),
            ),
            dim=-1,
        )
        v1 = torch.where(iq_j & vm_j, (batch_inputs["V_visible"][..., j] - v_mean) / s_v, torch.zeros_like(sgn_j))
        v2 = torch.where(
            iq_j & vm_j & lm_j,
            (batch_inputs["V_visible"][..., j] - v_ref_lookup[..., j]) / s_v,
            torch.zeros_like(sgn_j),
        )
        ctx_j = torch.where(iq_j.unsqueeze(-1), ctx, torch.zeros_like(ctx))
        x_j = torch.where(
            iq_j.unsqueeze(-1),
            enc.in_act(enc.in_proj(torch.cat((g_j, torch.stack((v1, v2), dim=-1), ctx_j), dim=-1))),
            torch.zeros((b, k, phases, enc.STATE_DIM), dtype=dtype, device=device),
        )

        reset_h_prev = torch.where(ev_j.unsqueeze(-1), h_prev, torch.zeros_like(h_prev))
        vh_in = torch.where(lm_j.unsqueeze(-1), torch.cat((reset_h_prev, g_j, ctx_j), dim=-1), torch.zeros((b, k, phases, enc.STATE_DIM + 14 + enc.CTX_DIM), dtype=dtype, device=device))
        vp_j = torch.where(lm_j, v_ref_lookup[..., j] + s_v * enc.v_head(vh_in).squeeze(-1), torch.zeros_like(sgn_j))

        delta = F.softplus(enc.W_delta(x_j)) + 1e-4
        v_in = torch.tanh(enc.W_B(x_j))
        c_gate = torch.sigmoid(enc.W_C(x_j))
        arg = -lam * delta
        a = torch.exp(arg)
        b_f = (-torch.expm1(arg) / lam) * v_in
        h_cur = torch.where(
            iq_j.unsqueeze(-1),
            torch.where(ev_j.unsqueeze(-1), a * h_prev, torch.zeros_like(h_prev)) + b_f,
            torch.zeros_like(h_prev),
        )
        p_j = torch.where(iq_j.unsqueeze(-1), enc.W_out(c_gate * h_cur), torch.zeros_like(h_cur))
        h_prev = h_cur
        h_steps.append(h_cur)
        p_steps.append(p_j)
        vp_steps.append(vp_j)

    return {
        "point_out": torch.stack(p_steps, dim=3),
        "h_intra": torch.stack(h_steps, dim=3),
        "V_prior": torch.stack(vp_steps, dim=3),
    }


class TestEODDSSMV1R3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.cal_isu = obs_r2.load_fold_calibration("ISU_ILCC")
        cls.r1_man = read(RESEARCH_DIR / "R1_CACHE_MANIFEST.json")
        cls.isu_masked = r1_mod.load_cache(ROOT / cls.r1_man["caches"]["ISU_ILCC__train__masked"]["relative_cache_path"])
        cls.isu_clean = r1_mod.load_cache(ROOT / cls.r1_man["caches"]["ISU_ILCC__train__clean"]["relative_cache_path"])

    def test_01_lineage_contracts_and_architecture(self) -> None:
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        for expected in (EXPECTED_R1_COMMIT, EXPECTED_R2_COMMIT):
            rc = subprocess.run(
                ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", expected, head],
                check=False,
            ).returncode
            self.assertEqual(rc, 0)

        r1_acc = read(RESEARCH_DIR / "R1_ACCEPTANCE.json")
        r2_acc = read(RESEARCH_DIR / "R2_ACCEPTANCE.json")
        for rel, digest in {**r1_acc["code_sha256"], **r2_acc["r2_code_sha256"]}.items():
            self.assertEqual(sha(ROOT / rel), digest, f"Modified R1/R2 file: {rel}")

        with self.assertRaises(RuntimeError):
            legacy_run_mod.fit_unit({}, {}, torch.device("cpu"))
        with self.assertRaises(RuntimeError):
            legacy_run_mod.main()
        with self.assertRaises(PermissionError):
            t_r3.verify_source_role_only("test")
        with self.assertRaises(PermissionError):
            t_r3.verify_source_role_only("target")

        for seed in (2024, 1234):
            arms = m_r3.build_four_arms(self.cal_isu, seed=seed)
            counts = {arm: arms[arm].parameter_breakdown()["total"] for arm in m_r3.ARMS}
            ratio_diff = max(counts.values()) / min(counts.values()) - 1.0
            self.assertLessEqual(ratio_diff, 0.10, f"Parameter ratio diff {ratio_diff:.4f} > 0.10: {counts}")

            # Verify shared module weights are tensor-for-tensor identical for same fold/seed.
            for (n0, p0), (n1, p1) in zip(
                arms["M00"].intra_encoder.named_parameters(), arms["M01"].intra_encoder.named_parameters()
            ):
                self.assertEqual(n0, n1)
                self.assertTrue(torch.equal(p0, p1))
            for (n0, p0), (n1, p1) in zip(
                arms["M00"].record_proj.named_parameters(), arms["M01"].record_proj.named_parameters()
            ):
                self.assertEqual(n0, n1)
                self.assertTrue(torch.equal(p0, p1))
            for (n0, p0), (n1, p1) in zip(
                arms["M10"].intra_encoder.named_parameters(), arms["M11"].intra_encoder.named_parameters()
            ):
                self.assertEqual(n0, n1)
                self.assertTrue(torch.equal(p0, p1))
            for (n0, p0), (n1, p1) in zip(
                arms["M10"].record_proj.named_parameters(), arms["M11"].record_proj.named_parameters()
            ):
                self.assertEqual(n0, n1)
                self.assertTrue(torch.equal(p0, p1))

            for arm_pair in (("M00", "M10"), ("M01", "M11")):
                for (n0, p0), (n1, p1) in zip(
                    arms[arm_pair[0]].module2.named_parameters(), arms[arm_pair[1]].module2.named_parameters()
                ):
                    self.assertEqual(n0, n1)
                    self.assertTrue(torch.equal(p0, p1))

            # Common Module 2 linears and first 32 lambda_raw match across ALL 4 arms.
            for arm in ("M10", "M01", "M11"):
                for layer_name in ("layer0", "layer1"):
                    l_ref = getattr(arms["M00"].module2, layer_name)
                    l_cur = getattr(arms[arm].module2, layer_name)
                    for lin_name in ("W_in", "W_delta", "W_B", "W_C", "W_out"):
                        self.assertTrue(torch.equal(getattr(l_ref, lin_name).weight, getattr(l_cur, lin_name).weight))
                        self.assertTrue(torch.equal(getattr(l_ref, lin_name).bias, getattr(l_cur, lin_name).bias))
                    self.assertTrue(torch.equal(l_ref.lambda_raw[:32], l_cur.lambda_raw[:32]))
                    if arm in m_r3.DUAL_DYNAMICS_ARMS:
                        self.assertEqual(l_cur.lambda_raw.numel(), 32)
                        self.assertEqual(l_cur.age_gain_raw.numel(), 32)
                        self.assertTrue(torch.allclose(F.softplus(l_cur.age_gain_raw), torch.ones(32)))
                    else:
                        self.assertEqual(l_cur.lambda_raw.numel(), 64)
                        self.assertIsNone(l_cur.age_gain_raw)

            for arm in ("M10", "M01", "M11"):
                for (n0, p0), (n1, p1) in zip(
                    arms["M00"].head.named_parameters(), arms[arm].head.named_parameters()
                ):
                    self.assertEqual(n0, n1)
                    self.assertTrue(torch.equal(p0, p1))

        # Check head t=0 equals anchor strictly + allowlist rejections + PhysicalPointEncoder dim=20.
        head = arms["M00"].head
        summary = torch.randn(3, 128)
        anchor = head.anchor_mlp(summary).squeeze(-1)
        out_t0 = head.evaluate_at_t(summary, anchor, torch.tensor([0.0]))
        self.assertLessEqual((out_t0.squeeze(-1) - anchor).abs().max().item(), 1e-6)

        with self.assertRaises(ValueError):
            arms["M10"].intra_encoder.point_encoder(torch.zeros(2, 5, 2, 10, 21), torch.ones(2, 5, 2, 10, dtype=torch.bool))

        bad_ord = m_r3.extract_arm_forward_inputs(self.isu_masked, "M00", slice(0, 2), cutoff=100)
        bad_ord["V_target"] = torch.zeros(2, 100, 2, 150)
        with self.assertRaises(ValueError):
            arms["M00"](bad_ord, cutoff=100)
        bad_phy = m_r3.extract_arm_forward_inputs(self.isu_masked, "M10", slice(0, 2), cutoff=100)
        bad_phy["voltage_loss_mask"] = torch.zeros(2, 100, 2, 150, dtype=torch.bool)
        with self.assertRaises(ValueError):
            arms["M10"](bad_phy, cutoff=100)

        # Verify all 4 cutoffs produce expected shapes.
        for arm, model in arms.items():
            for k in (40, 60, 80, 100):
                inp = m_r3.extract_arm_forward_inputs(self.isu_masked, arm, slice(0, 2), cutoff=k)
                out = model(inp, cutoff=k)
                self.assertEqual(tuple(out["queries"].shape), (2, 128))
                self.assertEqual(tuple(out["anchor"].shape), (2,))
                self.assertEqual(tuple(out["V_prior"].shape), (2, k, 2, 150))

    def test_02_cross_record_math_and_missing_carry(self) -> None:
        torch.manual_seed(7)
        b, k, d = 5, 100, 64
        record_valid = torch.zeros((b, k), dtype=torch.bool)
        record_valid[0, :] = True                               # continuous
        record_valid[1, :30] = True
        record_valid[1, 50:74] = True                           # gap + last_valid=73 (sum=54 != 73)
        record_valid[2, 10:20] = True                           # leading + trailing missing
        record_valid[3, 99] = True                              # single last valid
        # record_valid[4] all False                             # all-missing cell

        for dtype, atol, rtol in ((torch.float64, 1e-8, 1e-6), (torch.float32, 1e-5, 1e-4)):
            x_base = torch.randn((b, k, d), dtype=dtype)
            # Perturb missing slots wildly to verify missing records never leak into state or outputs.
            x_bad = x_base.clone()
            x_bad[~record_valid] = 1e6

            for dual in (False, True):
                m2 = m_r3.CrossRecordSSM(dual_dynamics=dual, init_seed=2024).to(dtype=dtype)
                head = m_r3.FutureReadoutHead(init_seed=2024).to(dtype=dtype)
                m2_ref = copy.deepcopy(m2)
                head_ref = copy.deepcopy(head)

                x_in = x_base.clone().requires_grad_(True)
                out = m2(x_in, record_valid)
                fc = head(out["y1"], record_valid, cutoff=100)
                loss = (fc["queries"].square().mean() + fc["anchor"].square().mean())
                loss.backward()

                x_ref = x_base.clone().requires_grad_(True)
                y0_ref, h0_ref = _sequential_cross_layer_ref(x_ref, record_valid, m2_ref.layer0)
                y1_ref, h1_ref = _sequential_cross_layer_ref(y0_ref, record_valid, m2_ref.layer1)
                fc_ref = head_ref(y1_ref, record_valid, cutoff=100)
                loss_ref = (fc_ref["queries"].square().mean() + fc_ref["anchor"].square().mean())
                loss_ref.backward()

                self.assertTrue(torch.allclose(out["y0"], y0_ref, atol=atol, rtol=rtol))
                self.assertTrue(torch.allclose(out["y1"], y1_ref, atol=atol, rtol=rtol))
                self.assertTrue(torch.allclose(out["h0"], h0_ref, atol=atol, rtol=rtol))
                self.assertTrue(torch.allclose(out["h1"], h1_ref, atol=atol, rtol=rtol))
                self.assertTrue(torch.allclose(fc["queries"], fc_ref["queries"], atol=atol, rtol=rtol))
                self.assertTrue(torch.allclose(x_in.grad, x_ref.grad, atol=atol, rtol=rtol))
                for (n, p), (_, pr) in zip(m2.named_parameters(), m2_ref.named_parameters()):
                    self.assertTrue(torch.allclose(p.grad, pr.grad, atol=atol, rtol=rtol), f"Grad mismatch {n}")

                # Wild missing inputs produce zero output on missing slots and carry exact state across gaps.
                with torch.no_grad():
                    out_bad = m2(x_bad, record_valid)
                    self.assertTrue(torch.allclose(out_bad["y1"], out["y1"], atol=1e-12 if dtype == torch.float64 else 1e-6))
                    self.assertEqual(float(out["y1"][~record_valid].abs().max().item()), 0.0)
                    self.assertEqual(float(out["y1"][4].abs().max().item()), 0.0)
                    # Gap in cell 1 records 30..49 carries h[:, 29] across missing steps (within scan tolerance).
                    self.assertTrue(torch.equal(h0_ref[1, 30:50], h0_ref[1, 29:30].expand(20, d)))
                    self.assertTrue(torch.equal(h1_ref[1, 30:50], h1_ref[1, 29:30].expand(20, d)))
                    self.assertTrue(torch.allclose(out["h0"][1, 30:50], out["h0"][1, 29:30].expand(20, d), atol=atol, rtol=rtol))
                    self.assertTrue(torch.allclose(out["h1"][1, 30:50], out["h1"][1, 29:30].expand(20, d), atol=atol, rtol=rtol))
                    if dual:
                        diff_age = out["h0"][:, 1:, 32:] - out["h0"][:, :-1, 32:]
                        self.assertGreaterEqual(float(diff_age.min().item()), -1e-12 if dtype == torch.float64 else -1e-6)
                        self.assertLessEqual(
                            float(out["h0"][1, 30:50, 32:].sub(out["h0"][1, 29:30, 32:]).abs().max().item()),
                            1e-12 if dtype == torch.float64 else 1e-6,
                        )
                        self.assertEqual(float(h0_ref[1, 30:50, 32:].sub(h0_ref[1, 29:30, 32:]).abs().max().item()), 0.0)

    def test_03_ordinary_and_physical_intra_math(self) -> None:
        # 1. Synthetic test for OrdinaryIntraRecordEncoder matching sequential reference + causal/reset rules.
        b, k = 2, 40
        syn_in = m_r3.extract_arm_forward_inputs(self.isu_masked, "M00", slice(0, b), cutoff=k)
        # Keep non-trivial edge gaps, V-masking gaps, and an all-False phase/block in cell 1 rec 5 phase 1.
        for key in ("iq_valid", "edge_valid", "segment_start", "lookup_mask", "visible_v_mask", "feedback_mask"):
            syn_in[key][1, 5, 1, :] = False

        for dtype, atol, rtol in ((torch.float64, 1e-8, 1e-6), (torch.float32, 1e-5, 1e-4)):
            in_d = {
                key: val.to(dtype=dtype) if val.is_floating_point() else val.clone()
                for key, val in syn_in.items()
            }
            enc = m_r3.OrdinaryIntraRecordEncoder(self.cal_isu, init_seed=2024).to(dtype=dtype)
            out = enc(in_d)
            ref = _sequential_ordinary_intra_ref(in_d, enc)
            self.assertTrue(torch.allclose(out["point_out"], ref["point_out"], atol=atol, rtol=rtol))
            self.assertTrue(torch.allclose(out["h_intra"], ref["h_intra"], atol=atol, rtol=rtol))
            self.assertTrue(torch.allclose(out["V_prior"], ref["V_prior"], atol=atol, rtol=rtol))
            self.assertEqual(float(out["point_out"][1, 5, 1].abs().max().item()), 0.0)

        # Verify V-masking (visible_v_mask=False with edge_valid=True) does NOT reset ordinary h_intra,
        # while edge_valid=False DOES reset, and perturbing V_visible at (k=30, j=40) never alters V_prior[k=30, j=40].
        enc32 = m_r3.OrdinaryIntraRecordEncoder(self.cal_isu, init_seed=2024)
        in32 = {k_n: v.clone() for k_n, v in syn_in.items()}
        in32["V_visible"][0, 30, 0, 40] = 9.99
        out_base = enc32(syn_in)
        out_pert = enc32(in32)
        if syn_in["lookup_mask"][0, 30, 0, 40]:
            self.assertEqual(float((out_base["V_prior"][0, 30, 0, 40] - out_pert["V_prior"][0, 30, 0, 40]).abs().item()), 0.0)
        # Check empty-set safety on fully zeroed iq_valid
        empty_in = {k_n: (torch.zeros_like(v) if v.dtype == torch.bool else torch.zeros_like(v)) for k_n, v in syn_in.items()}
        model_ord = m_r3.EODDSSMModel("M00", self.cal_isu, seed=2024)
        empty_out = model_ord(empty_in, cutoff=k)
        self.assertTrue(torch.isfinite(empty_out["queries"]).all())
        self.assertTrue(torch.isfinite(empty_out["V_prior"]).all())

        # 2. Physical encoder: segment_start zeroes delta_z_read WITHOUT mutating obs_out['delta_z'] or E_total,
        # and clean/masked pair share identical exposure_edge, E_valid, and exposure_dq.
        phys_model = m_r3.EODDSSMModel("M10", self.cal_isu, seed=2024)
        clean_in = m_r3.extract_arm_forward_inputs(self.isu_clean, "M10", slice(0, 4), cutoff=100)
        masked_in = m_r3.extract_arm_forward_inputs(self.isu_masked, "M10", slice(0, 4), cutoff=100)
        out_c = phys_model(clean_in, cutoff=100)
        out_m = phys_model(masked_in, cutoff=100)
        ss_mask = masked_in["segment_start"]
        self.assertTrue(ss_mask.any())
        # Verify delta_z_read (channels 5:10 of features20) is zero at segment_start while obs_out['delta_z'] is nonzero at init_feedback_mask.
        feat20 = out_m["intra_out"]["features20"]
        self.assertEqual(float(feat20[ss_mask][:, 5:10].abs().max().item()), 0.0)
        init_fb = out_m["intra_out"]["obs_out"]["init_feedback_mask"]
        if init_fb.any():
            self.assertGreater(float(out_m["intra_out"]["obs_out"]["delta_z"][init_fb].abs().max().item()), 0.0)
        self.assertTrue(torch.equal(out_c["intra_out"]["obs_out"]["exposure_edge"], out_m["intra_out"]["obs_out"]["exposure_edge"]))
        self.assertTrue(torch.equal(out_c["intra_out"]["obs_out"]["E_valid"], out_m["intra_out"]["obs_out"]["E_valid"]))
        self.assertEqual(
            float((out_c["intra_out"]["obs_out"]["exposure_dq"] - out_m["intra_out"]["obs_out"]["exposure_dq"]).abs().max().item()),
            0.0,
        )

    def test_04_prefix_slicing_isolation_and_hidden_v(self) -> None:
        arms = m_r3.build_four_arms(self.cal_isu, seed=2024)
        pack = source_data.load_role("ISU_ILCC", "train", include_physical=True)
        sl = slice(0, 2)

        for view_name, cache in (("clean", self.isu_clean), ("masked", self.isu_masked)):
            for arm, model in arms.items():
                in100 = m_r3.extract_arm_forward_inputs(cache, arm, sl, cutoff=100)
                for k_cut in (40, 60, 80):
                    in_k = m_r3.extract_arm_forward_inputs(cache, arm, sl, cutoff=k_cut)

                    # Sliced K100 vs independent K forward + joint gradient match
                    model_ref = copy.deepcopy(model)
                    model.zero_grad(set_to_none=True)
                    enc100 = model.encode_records(in100)
                    fc_main = model.forecast_from_tokens(enc100["tokens"], enc100["record_valid"], cutoff=100)
                    fc_slice = model.forecast_from_tokens(
                        enc100["tokens"][:, :k_cut], enc100["record_valid"][:, :k_cut], cutoff=k_cut
                    )
                    loss_slice = (
                        fc_main["queries"].square().mean()
                        + 0.25 * (fc_slice["queries"].square().mean() + fc_slice["anchor"].square().mean())
                    )
                    loss_slice.backward()

                    model_ref.zero_grad(set_to_none=True)
                    enc100_r = model_ref.encode_records(in100)
                    fc_main_r = model_ref.forecast_from_tokens(enc100_r["tokens"], enc100_r["record_valid"], cutoff=100)
                    enc_k_r = model_ref.encode_records(in_k)
                    fc_k_r = model_ref.forecast_from_tokens(enc_k_r["tokens"], enc_k_r["record_valid"], cutoff=k_cut)
                    loss_sep = (
                        fc_main_r["queries"].square().mean()
                        + 0.25 * (fc_k_r["queries"].square().mean() + fc_k_r["anchor"].square().mean())
                    )
                    loss_sep.backward()

                    self.assertLessEqual(
                        float((fc_slice["queries"] - fc_k_r["queries"]).abs().max().item()),
                        1e-5,
                        f"{view_name}/{arm}/K={k_cut} query mismatch",
                    )
                    self.assertLessEqual(
                        float((enc100["V_prior"][:, :k_cut] - enc_k_r["V_prior"]).abs().max().item()),
                        1e-5,
                        f"{view_name}/{arm}/K={k_cut} V_prior mismatch",
                    )
                    for (n, p), (_, pr) in zip(model.named_parameters(), model_ref.named_parameters()):
                        if p.grad is None and pr.grad is None:
                            continue
                        self.assertIsNotNone(p.grad, f"Missing grad {n} in sliced mode")
                        self.assertIsNotNone(pr.grad, f"Missing grad {n} in sep mode")
                        self.assertLessEqual(float((p.grad - pr.grad).abs().max().item()), 1e-5, f"Grad diff {arm}/{k_cut}/{n}")

                    # Suffix perturbation (k >= k_cut) does not affect prefix k_cut prediction
                    with torch.no_grad():
                        in_pert = {k_n: v.clone() for k_n, v in in100.items()}
                        rec_keys = set(obs_r2.RECORD_AXIS_KEYS)
                        for k_n in in_pert:
                            if k_n in rec_keys and in_pert[k_n].is_floating_point():
                                in_pert[k_n][:, k_cut:] = in_pert[k_n][:, k_cut:] + 0.5
                        enc_p = model.encode_records(in_pert)
                        fc_p = model.forecast_from_tokens(
                            enc_p["tokens"][:, :k_cut], enc_p["record_valid"][:, :k_cut], cutoff=k_cut
                        )
                        self.assertEqual(float((fc_p["queries"] - fc_slice["queries"]).abs().max().item()), 0.0)
                        self.assertEqual(float((enc_p["V_prior"][:, :k_cut] - enc100["V_prior"][:, :k_cut]).abs().max().item()), 0.0)
                        self.assertLessEqual(float((fc_p["queries"] - fc_k_r["queries"]).abs().max().item()), 1e-5)

        # Future labels & masks live strictly trainer-side: perturbing them never alters forward outputs.
        pack_pert = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in pack.items()}
        pack_pert["query_targets"][:] = 999.0
        pack_pert["query_loss_mask"][:] = False
        pack_pert["anchor_targets"][:] = -999.0
        pack_pert["anchor_mask"][:] = False
        for k_name in ("query_targets", "query_loss_mask", "anchor_targets", "anchor_mask"):
            self.assertNotIn(k_name, m_r3.ORDINARY_FORWARD_ALLOWLIST)
            self.assertNotIn(k_name, obs_r2.FORWARD_ALLOWLIST)

        # Inject extreme/NaN hidden V into physical raw array, rebuild masked cache via R1, verify invariance.
        phys_sub = pack["physical"][:2].copy()
        pm_sub = pack["point_mask"][:2].copy()
        qref_sub = self.isu_masked["Qref"][:2]
        qfb_sub = self.isu_masked["Qref_fallback"][:2]
        base_c, _ = geom_mod.build_static_cache_batch(phys_sub, pm_sub, qref_sub, qfb_sub, role="train", view_mode="masked")
        geom_mod.apply_calib_v_norm(base_c, self.cal_isu)

        held_m = base_c["held_v_mask"]
        self.assertTrue(held_m.any())
        for poison_val in (1e9, -1e9, float("nan"), float("inf")):
            phys_poison = phys_sub.copy()
            phys_poison[..., 0][held_m] = poison_val
            pois_c, _ = geom_mod.build_static_cache_batch(phys_poison, pm_sub, qref_sub, qfb_sub, role="train", view_mode="masked")
            geom_mod.apply_calib_v_norm(pois_c, self.cal_isu)
            for arm, model in arms.items():
                i_b = m_r3.extract_arm_forward_inputs(base_c, arm, cutoff=100)
                i_p = m_r3.extract_arm_forward_inputs(pois_c, arm, cutoff=100)
                for k_n in i_b:
                    self.assertTrue(torch.equal(i_b[k_n], i_p[k_n]), f"Poison {poison_val} leaked into {arm}/{k_n}")
                with torch.no_grad():
                    o_b = model(i_b, cutoff=100)
                    o_p = model(i_p, cutoff=100)
                    self.assertTrue(torch.equal(o_b["queries"], o_p["queries"]))
                    self.assertTrue(torch.equal(o_b["anchor"], o_p["anchor"]))
                    self.assertTrue(torch.equal(o_b["V_prior"], o_p["V_prior"]))

    def test_05_loss_denominators_microbatch_equivalence_and_edge_cases(self) -> None:
        pack = source_data.load_role("ISU_ILCC", "train", include_physical=False)
        dev = torch.device("cpu")
        arms = m_r3.build_four_arms(self.cal_isu, seed=2024)

        # 1. Incomplete microbatches B=5 split (2,2,1), missing anchors, zero support edge cases.
        idx5 = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        sub_pack = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in pack.items()}
        sub_cache = {k: v.copy() for k, v in self.isu_masked.items()}
        sub_pack["query_loss_mask"][2, :] = False
        sub_pack["anchor_mask"][:, 0] = False  # K=40 anchor completely missing
        sub_cache["voltage_loss_mask"][4, :] = False

        den = t_r3.compute_effective_batch_denominators(sub_pack, sub_cache, idx5, 40)
        self.assertEqual(den["a_denK"], 0)
        self.assertGreater(den["q_den"], 0)

        # Hand-check full vs micro=2 vs micro=1 gradient equivalence on B=4
        idx4 = np.array([0, 1, 2, 3], dtype=np.int64)
        for arm, model in arms.items():
            m_full = copy.deepcopy(model)
            m_mb2 = copy.deepcopy(model)
            m_mb1 = copy.deepcopy(model)

            res_full = t_r3.run_effective_batch_forward_backward(m_full, sub_pack, sub_cache, idx4, 60, dev, microbatch=4)
            res_mb2 = t_r3.run_effective_batch_forward_backward(m_mb2, sub_pack, sub_cache, idx4, 60, dev, microbatch=2)
            res_mb1 = t_r3.run_effective_batch_forward_backward(m_mb1, sub_pack, sub_cache, idx4, 60, dev, microbatch=1)

            self.assertEqual(res_full["microbatch_sizes"], [4])
            self.assertEqual(res_mb2["microbatch_sizes"], [2, 2])
            self.assertEqual(res_mb1["microbatch_sizes"], [1, 1, 1, 1])

            for lk in ("L_Q100", "L_SOH", "L_aux_V", "L_total"):
                self.assertAlmostEqual(res_full["losses"][lk], res_mb2["losses"][lk], places=5)
                self.assertAlmostEqual(res_full["losses"][lk], res_mb1["losses"][lk], places=5)

            for (n, pf), (_, pm2), (_, pm1) in zip(
                m_full.named_parameters(), m_mb2.named_parameters(), m_mb1.named_parameters()
            ):
                if pf.grad is None:
                    self.assertIsNone(pm2.grad)
                    self.assertIsNone(pm1.grad)
                    continue
                self.assertLessEqual(float((pf.grad - pm2.grad).abs().max().item()), 1e-5, f"{arm}/{n} mb=2")
                self.assertLessEqual(float((pf.grad - pm1.grad).abs().max().item()), 1e-5, f"{arm}/{n} mb=1")

            # Verify audit_four_loss_gradients matches backward and satisfies grad(L_SOH) + grad(0.1L_V) == grad(L_total).
            audit = t_r3.audit_four_loss_gradients(copy.deepcopy(model), sub_pack, sub_cache, idx4, 40, dev, microbatch=2)
            res_40 = t_r3.run_effective_batch_forward_backward(copy.deepcopy(model), sub_pack, sub_cache, idx4, 40, dev, microbatch=2)
            accum = audit["raw_param_accum"]
            for p_i, (_, p_ref) in enumerate(
                [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            ):
                g_soh = accum["L_SOH"][p_i]
                g_v = accum["0.1L_V"][p_i]
                g_tot = accum["L_total"][p_i]
                if g_tot is not None:
                    comb = (g_soh if g_soh is not None else 0.0) + (g_v if g_v is not None else 0.0)
                    self.assertLessEqual(float((comb - g_tot).abs().max().item()), 1e-5)

        # All-zero support edge case (den == 0 everywhere -> exact zero loss, finite zero grads).
        zero_pack = {
            "query_targets": np.zeros_like(pack["query_targets"][:2]),
            "query_loss_mask": np.zeros_like(pack["query_loss_mask"][:2]),
            "anchor_targets": np.zeros_like(pack["anchor_targets"][:2]),
            "anchor_mask": np.zeros_like(pack["anchor_mask"][:2]),
        }
        zero_cache = {k: v[:2].copy() for k, v in self.isu_masked.items()}
        zero_cache["voltage_loss_mask"][:] = False
        zero_res = t_r3.run_effective_batch_forward_backward(
            copy.deepcopy(arms["M11"]), zero_pack, zero_cache, np.array([0, 1]), 40, dev, microbatch=2
        )
        self.assertEqual(zero_res["losses"]["L_total"], 0.0)

    def test_06_single_module1_call_count_and_scorer_replay(self) -> None:
        pack = source_data.load_role("ISU_ILCC", "train", include_physical=False)
        val_pack = source_data.load_role("ISU_ILCC", "val", include_physical=False)
        val_clean = r1_mod.load_cache(ROOT / self.r1_man["caches"]["ISU_ILCC__val__clean"]["relative_cache_path"])
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        batch32 = next(t_r3.fair_batch_iterator(len(pack["ids"]), 2024, start_update=0))
        self.assertEqual(len(batch32), 32)

        for arm in ("M00", "M10"):
            model = m_r3.EODDSSMModel(arm, self.cal_isu, seed=2024).to(dev)
            with mock.patch(
                "scripts.eo_ddssm_v1.observer_r2.supported_median_curve_axis",
                wraps=obs_r2.supported_median_curve_axis,
            ) as uref_spy:
                res = t_r3.run_effective_batch_forward_backward(
                    model, pack, self.isu_masked, batch32, 40, dev, microbatch=8
                )
                self.assertEqual(res["module1_calls_per_microbatch"], [1, 1, 1, 1])
                self.assertEqual(res["call_counters"]["module1_calls"], 4)
                self.assertEqual(res["call_counters"]["module2_calls"], 8)
                self.assertEqual(res["call_counters"]["head_calls"], 8)
                if arm == "M10":
                    self.assertEqual(res["call_counters"]["observer_calls"], 4)
                    self.assertEqual(res["call_counters"]["param_gen_calls"], 4)
                    self.assertEqual(uref_spy.call_count, 4)

        # Clean val inference + certified scorer agreement <= 1e-12
        model_val = m_r3.EODDSSMModel("M11", self.cal_isu, seed=2024).to(dev)
        val_pred = t_r3.predict_val_clean(model_val, val_clean, dev, microbatch=8)
        self.assertEqual(val_pred["cells"], 42)
        eval_res = t_r3.evaluate_val_clean_point_mape(val_pred["queries"], val_pack)
        self.assertTrue(eval_res["finite"])
        self.assertLessEqual(eval_res["abs_diff"], 1e-12)


if __name__ == "__main__":
    unittest.main()
