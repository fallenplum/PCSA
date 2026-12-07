"""CPU unit tests & deliverable verification for Phase 3-0."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.birole_pr_mamba_phase1.metrics import masked_mse_loss
from scripts.phase3_0.anchored_model import A1AnchoredModel, ENCODER_PREFIXES
from scripts.phase3_0.basis_oracle import analyze_design_matrix, eval_fixed_basis
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data, slice_phase2b_prefix_batch
from scripts.phaseband_mamba_phase2b.models import Phase2BAnalyticResidualHead, build_phase2b_arm
from scripts.phaseband_mamba_phase2b.run_phase2b import CKPT_DIR as P2B_CKPT_DIR

OUT_DIR = REPO_ROOT / "reports" / "phase3_0"
P3_CKPT_DIR = REPO_ROOT / ".cache" / "phase3_0_ckpts"


def test_a1_anchored_zero_init_origin_and_encoder_freeze() -> None:
    """Verify Patch 1 0-init col 131, Delta(0)==0 at S, A1 equivalence, and strict encoder freeze."""
    ckpt42 = P2B_CKPT_DIR / "A1_seed42.pt"
    assert ckpt42.is_file()

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False

    ref = build_phase2b_arm("A1", seed=42)
    ref.load_state_dict(torch.load(ckpt42, map_location="cpu", weights_only=True), strict=True)
    ref.eval()

    anc = A1AnchoredModel(seed=42)
    anc.load_from_phase2b_a1(ckpt42)
    anc.freeze_encoder()
    anc.eval()

    assert anc.head.mlp[0].weight.shape == (128, 131)
    assert torch.all(anc.head.mlp[0].weight[:, 130] == 0.0)

    # Test mixed batch with exact, fallback, and missing anchors
    sp = p2b["val"]
    idx = torch.arange(24, dtype=torch.long)
    s_mix = torch.tensor([(i % 15) + 1 for i in range(24)], dtype=torch.long)
    batch = slice_phase2b_prefix_batch(sp, idx, s_mix, p2b["scalers"], include_b0=False)

    with torch.inference_mode():
        p_ref = ref(batch)
        p_anc, hat_a_S, _ = anc(batch, return_aux=True)

    # Exact Delta_SOH(0) == 0 at cutoff S for ALL samples (pred[:, S-1] == hat_a_S)
    slot_S = (batch["cutoff_s"] - 1)[:, None]
    assert float((p_anc.gather(1, slot_S).squeeze(1) - hat_a_S).abs().max().item()) == 0.0

    # Exact equivalence with Phase 2B A1 on anchor_age == 0 samples
    ex = batch["anchor_valid"] & (batch["anchor_age"] == 0)
    c_grid = torch.arange(1, MAX_TARGET_LEN + 1)[None, :]
    fut = (c_grid > batch["cutoff_s"][:, None]) & ex[:, None]
    assert float((p_anc[fut] - p_ref[fut]).abs().max().item()) < 1e-5

    # Freeze guard survives .train() and backward step leaves encoder hash identical
    sha0 = anc.encoder_state_sha256()
    anc.train()
    for mod in anc._encoder_modules():
        assert not mod.training
    true_S_y = sp["soh_target"][idx].gather(1, slot_S).squeeze(1)
    true_S_valid = sp["soh_label_valid"][idx].gather(1, slot_S).squeeze(1).float()
    p_tr, h_tr, _ = anc(batch, return_aux=True)
    loss = masked_mse_loss(p_tr, batch["soh_target"], batch["pred_mask"].float()) + masked_mse_loss(h_tr, true_S_y, true_S_valid)
    loss.backward()

    for n, p in anc.named_parameters():
        if n.startswith(ENCODER_PREFIXES):
            assert not p.requires_grad and p.grad is None
    assert float(anc.head.mlp[0].weight.grad[:, 130].norm().item()) > 0.0
    assert float(anc.anchor_cal.net[2].weight.grad.norm().item()) > 0.0
    assert anc.encoder_state_sha256() == sha0


def test_fixed_k4_basis_properties_and_conditioning() -> None:
    """Verify phi(0)==0, strict monotonicity, finite cond/eff_rank, and A3 [1,100] knot rank==2."""
    Phi0 = eval_fixed_basis(np.array([0.0]))
    assert np.max(np.abs(Phi0)) == 0.0

    h = np.arange(1, MAX_TARGET_LEN + 1, dtype=np.float64)
    Phi = eval_fixed_basis(h)
    assert Phi.shape == (MAX_TARGET_LEN, 4)
    assert np.all(np.diff(Phi, axis=0) > 0.0)
    # Convex bases have strictly increasing first differences (up to FP64 ULP at saturation)
    assert np.all(np.diff(Phi[:2000, 2], n=2) > 0.0)
    assert np.all(np.diff(Phi[:, 2], n=2) >= -1e-12)
    assert np.all(np.diff(Phi[:3500, 3], n=2) > 0.0)
    assert np.all(np.diff(Phi[:, 3], n=2) >= -1e-12)

    dm = analyze_design_matrix(Phi)
    assert math.isfinite(dm["cond_norm"]) and dm["cond_norm"] > 1.0
    assert 1.0 <= dm["eff_rank_shannon"] <= 4.0
    assert dm["matrix_rank"] == 4

    M = Phase2BAnalyticResidualHead().interp_mat.numpy()  # [64, 5000]
    sub_100 = M[:, :100].T
    active = sub_100[:, np.sum(np.abs(sub_100), axis=0) > 1e-12]
    assert active.shape[1] == 2
    assert int(np.linalg.matrix_rank(active)) == 2


def test_phase3_0_deliverables_hashes_and_sealed_test() -> None:
    """Verify EXACT 4 deliverables, sealed test set, matching encoder hashes, and oracle/cond coverage."""
    actual = sorted(p.name for p in OUT_DIR.iterdir())
    assert actual == sorted([
        "anchored_baseline_summary.csv",
        "basis_conditioning.csv",
        "basis_oracle_summary.csv",
        "phase3_0_audit.md",
    ])
    for fn in actual:
        assert (OUT_DIR / fn).stat().st_size > 100

    md_text = (OUT_DIR / "phase3_0_audit.md").read_text(encoding="utf-8")
    assert "test_accessed = False" in md_text

    with (OUT_DIR / "anchored_baseline_summary.csv").open("r", encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    anc_rows = [r for r in srows if r["arm"] == "A1_Anchored"]
    assert len(anc_rows) == 2
    for r in anc_rows:
        assert r["enc_hash_match"] == "True"
        assert r["enc_sha256_before"] == r["enc_sha256_after"] and len(r["enc_sha256_before"]) == 64

    for seed in (42, 2024):
        bp = P3_CKPT_DIR / f"frozen_encoder_anchor_seed{seed}.pt"
        assert bp.is_file()
        bundle = torch.load(bp, map_location="cpu", weights_only=True)
        assert bundle["metadata"]["test_accessed"] is False
        assert any(r["enc_sha256_after"] == bundle["encoder_sha256"] for r in anc_rows if int(r["seed"]) == seed)

    with (OUT_DIR / "basis_oracle_summary.csv").open("r", encoding="utf-8") as f:
        orows = [r for r in csv.DictReader(f) if r["section"] == "oracle_fit"]
    assert {r["group"] for r in orows if r["group_type"] == "horizon"} >= {
        "H1_short_[1,100]", "H2_medium_[101,500]", "H3_long_[501,1000]", "H4_ultralong_[1001,5000]", "ALL_[1,5000]"
    }
    assert all(float(r["k4_change_mse"]) > 0 and float(r["s3p0_change_mse"]) > 0 for r in orows)

    with (OUT_DIR / "basis_conditioning.csv").open("r", encoding="utf-8") as f:
        crows = list(csv.DictReader(f))
    groups = {(r["section"], r["split"], r["group"]) for r in crows}
    for sp in ("train", "val"):
        for g in ("obs_<=300", "obs_301_1000", "obs_>1000"):
            assert ("real_traj_stratum", sp, g) in groups
    assert ("a3_64knot_comparison", "canonical", "a3_knots_1..100") in groups
