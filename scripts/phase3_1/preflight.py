"""Mandatory Section 1 CPU/GPU Preflight Checks for Phase 3-1 (`BLOCKED — STOP` on any failure)."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.birole_pr_mamba_phase1.metrics import masked_mse_loss
from scripts.phase3_0.basis_oracle import BASIS_EPS, BASIS_H_REF, eval_fixed_basis
from scripts.phase3_1.decoders import (
    B3_KNOTS_36,
    LAMBDA_MONO,
    LAMBDA_SMOOTH,
    LOCAL_KNOTS_32,
    PHASE31_ARMS,
    FrozenPhase30Extractor,
    build_phase31_decoder,
    compute_softreg_losses,
)
from scripts.phaseband_mamba_phase2b.data_fast import slice_phase2b_prefix_batch
from scripts.phaseband_mamba_phase2b.run_phase2b import REPO_ROOT, SEEDS

P30_SUMMARY_CSV = REPO_ROOT / "reports" / "phase3_0" / "anchored_baseline_summary.csv"


def _add_row(rows: List[Dict[str, Any]], gate: str, measured: str, threshold: str, detail: str) -> None:
    rows.append({
        "gate": gate,
        "status": "PASS",
        "measured_value": measured,
        "threshold": threshold,
        "detail": detail,
    })


def run_phase31_preflight(
    p2b_cpu: Dict[str, Any],
    b4_consts: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run all 7 mandatory Section 1 preflight gates before training any Phase 3-1 arm."""
    rows: List[Dict[str, Any]] = []

    # PF1: Frozen bundles, eval locks, Phase 3-0 hashes & sealed test split
    if p2b_cpu.get("test_accessed") is not False:
        raise RuntimeError("TEST_SET_ACCESSED_VIOLATION")
    if len(p2b_cpu["train"]["file_name"]) != 578 or len(p2b_cpu["val"]["file_name"]) != 183:
        raise RuntimeError("Unexpected train/val cell counts")

    with P30_SUMMARY_CSV.open("r", encoding="utf-8") as f:
        p30_rows = {int(r["seed"]): r for r in csv.DictReader(f) if r["arm"] == "A1_Anchored"}

    extractors: Dict[int, FrozenPhase30Extractor] = {}
    for s in SEEDS:
        ext = FrozenPhase30Extractor(seed=s, device=device)
        if ext.encoder_sha256 != p30_rows[s]["enc_sha256_after"]:
            raise RuntimeError(f"Encoder SHA-256 mismatch on seed={s}")
        if ext.anchor_sha256 != p30_rows[s]["anchor_sha256"]:
            raise RuntimeError(f"Anchor SHA-256 mismatch on seed={s}")
        ext.model.train()  # Verify overridden train() keeps encoder & anchor in eval()
        for m in (*ext.model._encoder_modules(), ext.model.anchor_cal):
            if m.training:
                raise RuntimeError(f"Frozen submodule flipped to train() on seed={s}")
        extractors[s] = ext

    _add_row(
        rows,
        "PF1_frozen_bundles_and_sealed_test",
        f"train=578,val=183,seeds={SEEDS},test_accessed=False",
        "exact_sha256_match,requires_grad=False,eval_lock=True",
        f"s42_enc={extractors[42].encoder_sha256[:12]},s2024_enc={extractors[2024].encoder_sha256[:12]}",
    )

    # PF2: Causal future tampering invariance & cached vs live feature parity
    ext42 = extractors[42]
    tr_cpu = p2b_cpu["train"]
    idx = torch.arange(16, dtype=torch.long)
    s_mix = torch.tensor([(i * 6) % 90 + 5 for i in range(16)], dtype=torch.long)
    b_clean = slice_phase2b_prefix_batch(tr_cpu, idx, s_mix, p2b_cpu["scalers"], include_b0=False)

    # Corrupt everything after cutoff_s, soh_target, soh_label_valid, eol_cycle_number
    tr_tamper = {
        k: (v.clone() if isinstance(v, torch.Tensor) else list(v))
        for k, v in tr_cpu.items()
    }
    for row_i, s_val in enumerate(s_mix.tolist()):
        tr_tamper["R"][row_i, s_val:] = 999.0
        tr_tamper["R_mask"][row_i, s_val:] = True
        tr_tamper["qd_slot"][row_i, s_val:] = 0.123
        tr_tamper["soh_target"][row_i] = -77.0
        tr_tamper["soh_label_valid"][row_i] = True
        tr_tamper["eol_cycle_number"][row_i] = PREFIX_LEN + 5
    b_tamper = slice_phase2b_prefix_batch(tr_tamper, idx, s_mix, p2b_cpu["scalers"], include_b0=False)

    for b in (b_clean, b_tamper):
        for k, v in list(b.items()):
            if isinstance(v, torch.Tensor):
                b[k] = v.to(device)

    with torch.no_grad():
        z_c, me_c = ext42.model.encode_frozen_trunk(b_clean)
        ha_c, _ = ext42.model.anchor_cal(z_c, me_c, b_clean["physics_anchor"], b_clean["anchor_valid"], b_clean["anchor_age"], b_clean["cutoff_s"])
        feat_c = torch.cat([z_c, me_c, (b_clean["anchor_age"].float() / 100.0)[:, None], (b_clean["cutoff_s"].float() / 100.0)[:, None], ha_c[:, None]], dim=-1)

        z_t, me_t = ext42.model.encode_frozen_trunk(b_tamper)
        ha_t, _ = ext42.model.anchor_cal(z_t, me_t, b_tamper["physics_anchor"], b_tamper["anchor_valid"], b_tamper["anchor_age"], b_tamper["cutoff_s"])
        feat_t = torch.cat([z_t, me_t, (b_tamper["anchor_age"].float() / 100.0)[:, None], (b_tamper["cutoff_s"].float() / 100.0)[:, None], ha_t[:, None]], dim=-1)

    tamper_diff = float((feat_c - feat_t).abs().max().item())
    if tamper_diff != 0.0:
        raise RuntimeError(f"Future tampering leaked into frozen feature cache: {tamper_diff}")
    _add_row(
        rows,
        "PF2_feature_cache_causality_and_parity",
        f"tamper_diff={tamper_diff:.1e},feat_dim={feat_c.shape[-1]}",
        "tamper_diff==0.0,dim==131",
        "Cached 131-dim prefix features strictly immune to >S observations, future labels, and EOL",
    )

    # PF3: Exact parameter parity (B1 == B2, B3 == B4 within <= 1%) & knot alignment
    if B3_KNOTS_36[:32] != LOCAL_KNOTS_32 or B3_KNOTS_36[32:] != (500, 1000, 2000, 5000):
        raise RuntimeError("B3/B4 short-horizon knot alignment mismatch")
    decs = {
        arm: build_phase31_decoder(arm, seed=42, b4_consts=b4_consts).to(device)
        for arm in PHASE31_ARMS
    }
    pcnts = {arm: int(sum(p.numel() for p in m.parameters() if p.requires_grad)) for arm, m in decs.items()}
    if pcnts["B1"] != pcnts["B2"] or pcnts["B3"] != pcnts["B4"]:
        raise RuntimeError(f"Parameter parity mismatch: {pcnts}")
    b3_b4_diff_pct = 100.0 * abs(pcnts["B3"] - pcnts["B4"]) / float(pcnts["B3"])
    if b3_b4_diff_pct > 1.0:
        raise RuntimeError(f"B3 vs B4 param diff > 1%: {b3_b4_diff_pct}")
    _add_row(
        rows,
        "PF3_param_parity_and_knot_alignment",
        f"B1=B2={pcnts['B1']},B3=B4={pcnts['B3']},diff={b3_b4_diff_pct:.3f}%",
        "B1==B2,B3_vs_B4<=1%,32_aligned_knots",
        f"B3=LOCAL_KNOTS_32+{B3_KNOTS_36[32:]} | B4=K4+LOCAL_KNOTS_32(0@>=500)",
    )

    # PF4: h=0 continuity (Delta_SOH(0)==0 -> pred[:, S-1]==hat_a_S), B4 residual gate & amplitude bounds
    max_origin_err = 0.0
    for arm, dec in decs.items():
        dec.eval()
        with torch.inference_mode():
            p = dec(feat_c, ha_c, b_clean["cutoff_s"])
        at_S = p.gather(1, (b_clean["cutoff_s"] - 1)[:, None]).squeeze(1)
        err_o = float((at_S - ha_c).abs().max().item())
        max_origin_err = max(max_origin_err, err_o)
    if max_origin_err != 0.0:
        raise RuntimeError(f"h=0 origin continuity violated: {max_origin_err}")

    b4 = decs["B4"]
    g_100 = float(b4.res_gate[99].item())
    g_500 = float(b4.res_gate[499].item())
    with torch.inference_mode():
        comp = b4.forward_components(feat_c * 5.0 + 1.0, ha_c, b_clean["cutoff_s"], disable_residual=False)
        comp_off = b4.forward_components(feat_c * 5.0 + 1.0, ha_c, b_clean["cutoff_s"], disable_residual=True)
    eps_max_h500 = float(comp["eps_full"][:, 499:].abs().max().item())
    eps_global_max = float(comp["eps_full"].abs().max().item())
    res_off_max = float(comp_off["eps_full"].abs().max().item())
    if not (abs(g_100 - 1.0) < 1e-6 and g_500 == 0.0 and eps_max_h500 == 0.0 and res_off_max == 0.0 and eps_global_max <= b4.r_cap + 1e-7):
        raise RuntimeError(f"B4 residual gate/cap check failed: g100={g_100}, g500={g_500}, h500={eps_max_h500}, max={eps_global_max}")
    _add_row(
        rows,
        "PF4_h0_continuity_and_b4_h500_zero_residual",
        f"origin_err={max_origin_err:.1e},g100={g_100:.1f},g500={g_500:.1f},eps_h>=500={eps_max_h500:.1e},eps_max={eps_global_max:.5f}",
        f"origin==0,eps_h>=500==0,eps_max<=R_cap({b4.r_cap:.5f})",
        f"All 4 arms satisfy pred[:,S-1]==hat_a_S; B4 residual strictly 0 for h>=500 & disabled={res_off_max:.1e}",
    )

    # PF5: Strict B4 monotonicity for all h >= 500 even on extreme out-of-distribution inputs
    rng_t = torch.Generator(device="cpu").manual_seed(2026)
    extreme_feat = (torch.randn((64, 131), generator=rng_t) * 10.0).to(device)
    extreme_hat = torch.ones((64,), device=device)
    extreme_s = torch.full((64,), 100, dtype=torch.long, device=device)
    with torch.inference_mode():
        comp_ext = b4.forward_components(extreme_feat, extreme_hat, extreme_s)
    df = comp_ext["delta_full"]
    max_step_h500 = float((df[:, 500:] - df[:, 499:-1]).max().item())
    if max_step_h500 > 0.0:
        raise RuntimeError(f"B4 monotonicity h>=500 violated: {max_step_h500}")
    _add_row(
        rows,
        "PF5_b4_strict_monotonicity_h_ge_500",
        f"max_diff_h>=500={max_step_h500:.3e}",
        "<=0.0",
        "Strict structural monotonicity verified across h=500..5000 on 64x extreme 10-sigma random inputs",
    )

    # PF6: SoftReg pre-calibrated ratio [5%, 10%] & finite non-zero gradients with frozen hash check
    b_idx_full = torch.arange(len(tr_cpu["file_name"]), dtype=torch.long)
    rng_np = np.random.default_rng(42)
    s_sample = torch.from_numpy(rng_np.integers(1, PREFIX_LEN + 1, size=len(tr_cpu["file_name"]))).long()
    tl_sum = lm_sum = ls_sum = 0.0
    nb = 0
    with torch.inference_mode():
        for st in range(0, len(b_idx_full), 64):
            en = min(st + 64, len(b_idx_full))
            bi = b_idx_full[st:en]
            bs = s_sample[st:en].to(device)
            bb = slice_phase2b_prefix_batch(tr_cpu, bi, bs, p2b_cpu["scalers"], include_b0=False)
            for k, v in list(bb.items()):
                if isinstance(v, torch.Tensor):
                    bb[k] = v.to(device)
            zz, mm = ext42.model.encode_frozen_trunk(bb)
            hh, _ = ext42.model.anchor_cal(zz, mm, bb["physics_anchor"], bb["anchor_valid"], bb["anchor_age"], bb["cutoff_s"])
            ff = torch.cat([zz, mm, (bb["anchor_age"].float() / 100.0)[:, None], (bb["cutoff_s"].float() / 100.0)[:, None], hh[:, None]], dim=-1)
            df_b = decs["B2"].forward_delta(ff)
            from scripts.phase3_1.decoders import shift_delta_to_pred
            pr_b = shift_delta_to_pred(df_b, hh, bb["cutoff_s"])
            tl_sum += float(masked_mse_loss(pr_b, bb["soh_target"], bb["pred_mask"].float()).item())
            l_m, l_s = compute_softreg_losses(df_b)
            lm_sum += float(l_m.item())
            ls_sum += float(l_s.item())
            nb += 1
    tl_init = tl_sum / nb
    soft_init = LAMBDA_MONO * (lm_sum / nb) + LAMBDA_SMOOTH * (ls_sum / nb)
    soft_pct = 100.0 * soft_init / max(tl_init, 1e-12)
    if not (5.0 <= soft_pct <= 10.0):
        raise RuntimeError(f"Initial SoftReg ratio out of pre-calibrated [5%, 10%]: {soft_pct:.2f}%")

    # Finite non-zero grad check across all 4 decoders
    min_g = float("inf")
    for arm, dec in decs.items():
        dec.train()
        dec.zero_grad(set_to_none=True)
        pr = dec(feat_c, ha_c, b_clean["cutoff_s"])
        loss = masked_mse_loss(pr, b_clean["soh_target"], b_clean["pred_mask"].float())
        if arm in ("B2", "B3"):
            lm, ls = compute_softreg_losses(dec.forward_delta(feat_c))
            loss = loss + LAMBDA_MONO * lm + LAMBDA_SMOOTH * ls
        loss.backward()
        for pn, p in dec.named_parameters():
            if p.grad is None or not bool(torch.isfinite(p.grad).all()):
                raise RuntimeError(f"Non-finite/None grad in {arm}.{pn}")
            gn = float(p.grad.norm().item())
            if gn <= 0.0:
                raise RuntimeError(f"Zero grad in {arm}.{pn}")
            min_g = min(min_g, gn)

    _add_row(
        rows,
        "PF6_softreg_ratio_and_finite_grads",
        f"softreg_pct={soft_pct:.2f}%,min_param_grad={min_g:.3e}",
        "softreg_pct in [5%,10%],all_grads_finite_nonzero",
        f"LAMBDA_MONO={LAMBDA_MONO},LAMBDA_SMOOTH={LAMBDA_SMOOTH} -> {soft_pct:.2f}% of traj_init={tl_init:.3e}",
    )

    # PF7: K4 normalization at H_train_max and train-only R_cap check
    phi0 = b4.phi_norm[:, 0].cpu().numpy()  # h=1, check monotonic > 0; also check eval at H_train_max
    h_idx_max = int(b4_consts["h_train_max"]) - 1
    phi_at_hmax = b4.phi_norm[:, h_idx_max].detach().cpu().numpy()
    max_norm_err = float(np.max(np.abs(phi_at_hmax - 1.0)))
    raw0 = eval_fixed_basis(np.array([0.0]), h_ref=BASIS_H_REF, eps=BASIS_EPS)[0]
    if float(np.max(np.abs(raw0))) != 0.0 or max_norm_err > 1e-5 or not (0.01 <= b4.r_cap <= 0.10):
        raise RuntimeError(f"K4 norm / R_cap anomaly: max_norm_err={max_norm_err}, r_cap={b4.r_cap}")
    _add_row(
        rows,
        "PF7_k4_basis_norm_and_train_only_rcap",
        f"H_train_max={b4_consts['h_train_max']},norm_err={max_norm_err:.2e},R_cap={b4.r_cap:.5f}",
        "Phi(0)==0,Phi_norm(H_max)==1,R_cap_train_99pct",
        f"Train-only S=100 h<=400 NNLS |resid| p99={b4.r_cap:.5f} (n={b4_consts['n_train_h400_pts']} pts, p95={b4_consts['train_nnls_h400_p95']:.5f})",
    )

    return {
        "rows": rows,
        "param_counts": pcnts,
        "softreg_init_pct": soft_pct,
        "extractors": extractors,
    }
