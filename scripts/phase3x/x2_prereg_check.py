"""X2: Locked Pre-Registration Parity Audit & Static Detached Anchor Verification (Zero GPU Training)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.birole_pr_mamba_phase1.metrics import masked_mse_loss
from scripts.phase3_0.anchored_model import A1AnchoredModel, ENCODER_PREFIXES
from scripts.phase3_1.decoders import (
    B3CompactKnotDecoder,
    LAMBDA_MONO,
    LAMBDA_SMOOTH,
    P30_CKPT_DIR,
    compute_softreg_losses,
    shift_delta_to_pred,
)
from scripts.phase3_1.run_phase3_1 import ARM_LRS, BATCH_SIZE, DECODER_EPOCHS, evaluate_cached_fast_mp
from scripts.phaseband_mamba_phase2b.data_fast import slice_phase2b_prefix_batch
from scripts.phaseband_mamba_phase2b.run_phase2b import PREFIXES_PER_CELL_EPOCH

P31_CKPT_DIR = REPO_ROOT / ".cache" / "phase3_1_ckpts"
P31_SUMMARY_CSV = REPO_ROOT / "reports" / "phase3_1" / "phase3_1_val_summary.csv"
OUT_DIR = REPO_ROOT / "reports" / "phase3x"


def run_x2_prereg_parity_check(
    p2b_cpu: Dict[str, Any],
    feats_by_seed: Dict[int, Dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    """Verify B3-Frozen config parity, parameter partitioning, and static detached anchor isolation."""
    assert p2b_cpu["test_accessed"] is False

    # Read recorded Phase 3-1 B3 summary numbers
    ref_summary: Dict[int, Dict[str, float]] = {}
    with P31_SUMMARY_CSV.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["arm"] == "B3" and r["seed"] in ("42", "2024"):
                ref_summary[int(r["seed"])] = {
                    "mp_mape": float(r["val_official_mape_m_pct"]),
                    "f100_macro": float(r["val_fixed100_macro_mape_pct"]),
                    "cell_chgmse": float(r["val_cell_change_mse_mdecS"]),
                    "best_epoch": int(r["best_epoch"]),
                }

    rows: List[Dict[str, Any]] = []
    details_by_seed: Dict[int, Dict[str, Any]] = {}
    dev = torch.device("cpu")

    va_cpu_dev = {
        k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
        for k, v in p2b_cpu["val"].items()
    }

    for sd in (42, 2024):
        bundle_path = P30_CKPT_DIR / f"frozen_encoder_anchor_seed{sd}.pt"
        b3_ckpt_path = P31_CKPT_DIR / f"B3_seed{sd}.pt"
        assert bundle_path.is_file() and b3_ckpt_path.is_file()

        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        assert bundle["metadata"]["test_accessed"] is False
        ff = feats_by_seed[sd]

        # 1. Verify B3 checkpoint reproduces Phase 3-1 Official MAPE within 1e-4
        dec_b3 = B3CompactKnotDecoder(seed=sd).eval()
        dec_b3.load_state_dict(torch.load(b3_ckpt_path, map_location="cpu", weights_only=True), strict=True)
        va_cache = {"feat": ff["val_feat"], "hat_a_S": ff["val_hat_a_S"]}
        repro_mp_mape = evaluate_cached_fast_mp(dec_b3, va_cpu_dev, va_cache, dev)
        ref_mp_mape = ref_summary[sd]["mp_mape"]
        repro_diff = abs(repro_mp_mape - ref_mp_mape)

        # 2. Verify parameter partitioning on A1AnchoredModel (encoder vs anchor_cal vs decoder)
        model = A1AnchoredModel(seed=sd)
        incompat = model.load_state_dict(bundle["state_dict"], strict=False)
        assert not incompat.unexpected_keys and all(k.startswith("head.") for k in incompat.missing_keys)
        assert model.encoder_state_sha256() == bundle["encoder_sha256"] == ff["encoder_sha256"]
        assert model.anchor_state_sha256() == bundle["anchor_sha256"] == ff["anchor_sha256"]

        # Unfreeze encoder ONLY, keep anchor_cal permanently frozen & unused in Unfrozen forward
        model.freeze_encoder_and_anchor()
        enc_params = []
        anc_params = []
        for n, p in model.named_parameters():
            if n.startswith("head."):
                continue
            if n.startswith("anchor_cal."):
                anc_params.append((n, p))
                assert not p.requires_grad
            elif n.startswith(ENCODER_PREFIXES) or n == "band_embed":
                enc_params.append((n, p))
                p.requires_grad_(True)
            else:
                raise AssertionError(f"Unexpected non-head parameter: {n}")

        # Explicitly unfreeze _encoder_modules + band_embed
        for m in model._encoder_modules():
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
        model.band_embed.requires_grad_(True)

        n_enc_params = sum(p.numel() for _, p in enc_params)
        n_anc_params = sum(p.numel() for _, p in anc_params)
        n_dec_params = sum(p.numel() for p in dec_b3.parameters() if p.requires_grad)

        # 3. Verify static detached anchor isolation:
        #    (a) hat_a_S_static matches live anchor_cal on frozen trunk with max_diff == 0.0
        #    (b) Using static detached hat_a_S updates encoder + B3 decoder with finite grads while
        #        anchor_cal receives ZERO gradient and zero calls!
        b_idx = torch.arange(8, dtype=torch.long)
        b_s = torch.full((8,), PREFIX_LEN, dtype=torch.long)
        batch = slice_phase2b_prefix_batch(p2b_cpu["train"], b_idx, b_s, p2b_cpu["scalers"], include_b0=False)

        # Eval check: encoder in eval() gives exact parity with pre-cached static anchor
        model.eval()
        with torch.no_grad():
            zp_eval, me_eval = model.encode_frozen_trunk(batch)
            live_hat_eval, _ = model.anchor_cal(
                zp_eval, me_eval, batch["physics_anchor"], batch["anchor_valid"], batch["anchor_age"], batch["cutoff_s"]
            )
            cached_hat_eval = ff["train_hat_a_100"][b_idx]
            anchor_parity_diff = float((live_hat_eval - cached_hat_eval).abs().max().item())

        # Static detached tensor used directly in Unfrozen training graph
        hat_static = ff["train_hat_a_100"][b_idx].clone().detach()
        assert hat_static.requires_grad is False and hat_static.grad_fn is None

        # Forward + backward test with trainable encoder + fresh B3 decoder & static detached anchor
        fresh_dec = B3CompactKnotDecoder(seed=sd)
        for m in model._encoder_modules():
            m.train()
        # Use direct trunk path (not encode_frozen_trunk which uses _encoder_frozen flag; verify model.freeze_encoder_and_anchor wasn't blocking)
        model._encoder_frozen = False
        zp_tr, me_tr = model.encode_frozen_trunk(batch)
        feat_131 = torch.cat([
            zp_tr,
            me_tr,
            (batch["anchor_age"].float() / 100.0)[:, None],
            (batch["cutoff_s"].float() / 100.0)[:, None],
            hat_static[:, None],
        ], dim=-1)
        df = fresh_dec.forward_delta(feat_131)
        pred = shift_delta_to_pred(df, hat_static, batch["cutoff_s"])
        tl = masked_mse_loss(pred, batch["soh_target"], batch["pred_mask"].float())
        lm, ls = compute_softreg_losses(df)
        loss = tl + LAMBDA_MONO * lm + LAMBDA_SMOOTH * ls
        loss.backward()

        enc_grad_norms = [float(p.grad.norm().item()) for _, p in enc_params if p.grad is not None]
        dec_grad_norms = [float(p.grad.norm().item()) for p in fresh_dec.parameters() if p.grad is not None]
        anc_has_grad = any(p.grad is not None for _, p in anc_params)

        checks = {
            "B3_checkpoint_repro_diff_pp": repro_diff,
            "encoder_sha256_match": True,
            "anchor_sha256_match": True,
            "static_anchor_parity_diff": anchor_parity_diff,
            "static_anchor_detached": (not hat_static.requires_grad) and (hat_static.grad_fn is None),
            "anchor_cal_zero_grad": (not anc_has_grad),
            "encoder_nonzero_grad_params": len(enc_grad_norms),
            "encoder_total_params": n_enc_params,
            "anchor_cal_params": n_anc_params,
            "b3_decoder_params": n_dec_params,
            "min_enc_grad_norm": min(enc_grad_norms) if enc_grad_norms else 0.0,
            "min_dec_grad_norm": min(dec_grad_norms) if dec_grad_norms else 0.0,
        }
        details_by_seed[sd] = {**checks, "repro_mp_mape": repro_mp_mape, "ref_mp_mape": ref_mp_mape, "ref_summary": ref_summary[sd]}

        rows.append({
            "seed": sd,
            "status": "PASS" if (repro_diff < 1e-4 and anchor_parity_diff < 1e-6 and (not anc_has_grad) and n_dec_params == 21540) else "FAIL",
            "ref_b3_mp_mape_pct": round(ref_mp_mape, 5),
            "repro_b3_mp_mape_pct": round(repro_mp_mape, 5),
            "repro_diff_pp": f"{repro_diff:.2e}",
            "encoder_params": n_enc_params,
            "anchor_cal_params": n_anc_params,
            "b3_decoder_params": n_dec_params,
            "encoder_lr_locked": 1e-4,
            "decoder_lr_locked": ARM_LRS["B3"],
            "epochs_locked": DECODER_EPOCHS,
            "batch_size_locked": BATCH_SIZE,
            "prefixes_per_cell_epoch": PREFIXES_PER_CELL_EPOCH,
            "lambda_mono": LAMBDA_MONO,
            "lambda_smooth": LAMBDA_SMOOTH,
            "static_anchor_parity_diff": f"{anchor_parity_diff:.2e}",
            "static_anchor_detached": True,
            "anchor_cal_zero_grad": (not anc_has_grad),
            "encoder_grad_tensors_active": f"{len(enc_grad_norms)}/{len(enc_params)}",
            "encoder_sha256": ff["encoder_sha256"][:16],
            "anchor_sha256": ff["anchor_sha256"][:16],
        })

    dest = (out_dir or OUT_DIR) / "x2_prereg_parity.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    all_pass = all(r["status"] == "PASS" for r in rows)
    assert all_pass, f"X2 parity audit failed: {rows}"
    return {"all_pass": all_pass, "rows": rows, "details_by_seed": details_by_seed}


if __name__ == "__main__":
    from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats
    from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    feats = {sd: load_or_build_frozen_feats(sd, p2b) for sd in (42, 2024)}
    res = run_x2_prereg_parity_check(p2b, feats)
    for r in res["rows"]:
        print(r)
