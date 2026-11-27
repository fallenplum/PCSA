"""R4-reusable training, loss/gradient audit, and clean source validation primitives for EO-DDSSM V1."""
from __future__ import annotations

import importlib
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, sha
from . import model_r3 as m_r3

FOLDS: Tuple[str, ...] = ("ISU_ILCC", "MATR")
SEEDS: Tuple[int, ...] = (2024, 1234)
ARMS: Tuple[str, ...] = m_r3.ARMS
CUTOFFS: Tuple[int, ...] = (40, 60, 80, 100)
AUX_CUTOFFS: Tuple[int, ...] = (40, 60, 80)

EFFECTIVE_BATCH = 32
MICROBATCH = 8
AUX_WEIGHT = 0.25
VOLTAGE_WEIGHT = 0.1
VOLTAGE_SCALE = 0.2
GRAD_CLIP = 1.0
ADAMW_KWARGS: Dict[str, Any] = {
    "lr": 3e-4,
    "weight_decay": 0.01,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
}

MAX_STEPS = 4000
VALIDATE_EVERY = 100
EARLY_STOP_START = 1500
EARLY_STOP_MIN_STEP = 2500
EARLY_STOP_PATIENCE = 10
SOURCE_TIE_TOL = 1e-12
FAIR_SEED_SALT = 20261030
FORMAL_TRAINING_ALLOWED = False

EXPECTED_SCORER_SHA256 = "1b9613456328199fff0d99458b7df7a189a3e91a34ddec0320db91dfb7f1dcdc"
EXPECTED_ROLE_CELLS: Dict[Tuple[str, str], int] = {
    ("ISU_ILCC", "train"): 392,
    ("ISU_ILCC", "val"): 42,
    ("MATR", "train"): 427,
    ("MATR", "val"): 46,
}


def verify_source_role_only(role: str) -> None:
    """Enforce R3 hard prohibition against target/test reads."""
    if role not in ("train", "val"):
        raise PermissionError(f"R3 strictly forbids role {role!r}; only 'train' and 'val' are allowed.")


def scheduled_units() -> List[Dict[str, Any]]:
    """Return the fixed 16-unit R4 matrix without executing any formal training."""
    return [
        {"fold": f, "seed": s, "arm": a, "name": f"{f}__{a}__{s}"}
        for f in FOLDS
        for s in SEEDS
        for a in ARMS
    ]


def configure_fp32_precision(device: torch.device) -> None:
    """Force strict FP32 execution (TF32 disabled on CUDA)."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def load_certified_scorer():
    """Load the R1-certified historical benchmark scorer from this repository."""
    scorer_path = ROOT / "scripts/signal_only_4lodo_epo/metrics.py"
    if not scorer_path.is_file():
        raise FileNotFoundError(f"Missing certified scorer: {scorer_path}")
    actual_sha = sha(scorer_path)
    if actual_sha != EXPECTED_SCORER_SHA256:
        raise ValueError(f"Certified scorer SHA256 mismatch: {actual_sha} != {EXPECTED_SCORER_SHA256}")
    mod = importlib.import_module("scripts.signal_only_4lodo_epo.metrics")
    if Path(mod.__file__).resolve() != scorer_path.resolve():
        raise RuntimeError(f"Scorer resolved from unexpected path: {mod.__file__}")
    return mod


def fair_batch_iterator(
    n_cells: int,
    seed: int,
    start_update: int = 0,
    effective_batch: int = EFFECTIVE_BATCH,
) -> Iterator[np.ndarray]:
    """Yield source-train cell index arrays in historical FAIR order (preserving shorter tail)."""
    chunks = (n_cells + effective_batch - 1) // effective_batch
    epoch, position = divmod(int(start_update), chunks)
    while True:
        order = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(epoch), FAIR_SEED_SALT])
        ).permutation(n_cells)
        for pos in range(position, chunks):
            yield order[pos * effective_batch : (pos + 1) * effective_batch]
        epoch, position = epoch + 1, 0


def aux_cutoff_for_update(successful_update: int) -> int:
    """Return historical rotating auxiliary cutoff (40/60/80) for 1-based update index."""
    if successful_update < 1:
        raise ValueError(f"successful_update must be >= 1, got {successful_update}")
    return AUX_CUTOFFS[(successful_update - 1) % 3]


def build_optimizer(model: torch.nn.Module) -> torch.optim.AdamW:
    """Instantiate R4-locked AdamW optimizer."""
    return torch.optim.AdamW(model.parameters(), **ADAMW_KWARGS)


def compute_effective_batch_denominators(
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    batch_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
) -> Dict[str, int]:
    """Compute exact full-effective-batch denominators on CPU BEFORE the microbatch loop."""
    if aux_cutoff not in AUX_CUTOFFS:
        raise ValueError(f"aux_cutoff must be one of {AUX_CUTOFFS}, got {aux_cutoff}")
    idx = np.asarray(batch_indices, dtype=np.int64)
    aux_col = CUTOFFS.index(aux_cutoff)
    q_den = int(np.asarray(role_pack["query_loss_mask"][idx], dtype=bool).sum())
    a_den100 = int(np.asarray(role_pack["anchor_mask"][idx, 3], dtype=bool).sum())
    a_den_k = int(np.asarray(role_pack["anchor_mask"][idx, aux_col], dtype=bool).sum())
    v_den = int(np.asarray(masked_cache["voltage_loss_mask"][idx], dtype=bool).sum())
    return {
        "batch_size": int(idx.shape[0]),
        "aux_cutoff": int(aux_cutoff),
        "q_den": q_den,
        "a_den100": a_den100,
        "a_denK": a_den_k,
        "v_den": v_den,
    }


def extract_microbatch_targets(
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    mb_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Transfer trainer-side targets and supervision masks for one microbatch (never passed to model)."""
    idx = np.asarray(mb_indices, dtype=np.int64)
    aux_col = CUTOFFS.index(aux_cutoff)

    q_target = torch.from_numpy(np.ascontiguousarray(role_pack["query_targets"][idx])).to(device=device, dtype=torch.float32)
    q_mask = torch.from_numpy(np.ascontiguousarray(role_pack["query_loss_mask"][idx])).to(device=device, dtype=torch.bool)
    a100_target = torch.from_numpy(np.ascontiguousarray(role_pack["anchor_targets"][idx, 3])).to(device=device, dtype=torch.float32)
    a100_mask = torch.from_numpy(np.ascontiguousarray(role_pack["anchor_mask"][idx, 3])).to(device=device, dtype=torch.bool)
    a_k_target = torch.from_numpy(np.ascontiguousarray(role_pack["anchor_targets"][idx, aux_col])).to(device=device, dtype=torch.float32)
    a_k_mask = torch.from_numpy(np.ascontiguousarray(role_pack["anchor_mask"][idx, aux_col])).to(device=device, dtype=torch.bool)
    v_target = torch.from_numpy(np.ascontiguousarray(masked_cache["V_target"][idx])).to(device=device, dtype=torch.float32)
    v_mask = torch.from_numpy(np.ascontiguousarray(masked_cache["voltage_loss_mask"][idx])).to(device=device, dtype=torch.bool)

    return {
        "q_target": q_target,
        "q_mask": q_mask,
        "a100_target": a100_target,
        "a100_mask": a100_mask,
        "aK_target": a_k_target,
        "aK_mask": a_k_mask,
        "v_target": v_target,
        "v_mask": v_mask,
    }


def _masked_sq_sum_diff(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    den: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """Clean target and prediction by mask before subtracting; zero when den == 0."""
    pred_clean = torch.where(mask, pred, torch.zeros_like(pred))
    target_clean = torch.where(mask, target, torch.zeros_like(target))
    diff = (pred_clean - target_clean) / float(scale)
    if int(den) <= 0:
        return diff.square().sum() * 0.0
    return diff.square().sum() / float(int(den))


def compute_microbatch_loss_terms(
    main_out: Mapping[str, torch.Tensor],
    aux_out: Mapping[str, torch.Tensor],
    v_prior: torch.Tensor,
    targets_mb: Mapping[str, torch.Tensor],
    denoms: Mapping[str, int],
) -> Dict[str, torch.Tensor]:
    """Compute exact microbatch normalized loss contributions using full-effective-batch denominators."""
    l_q100 = _masked_sq_sum_diff(main_out["queries"], targets_mb["q_target"], targets_mb["q_mask"], denoms["q_den"])
    l_a100 = _masked_sq_sum_diff(main_out["anchor"], targets_mb["a100_target"], targets_mb["a100_mask"], denoms["a_den100"])
    l_qk = _masked_sq_sum_diff(aux_out["queries"], targets_mb["q_target"], targets_mb["q_mask"], denoms["q_den"])
    l_ak = _masked_sq_sum_diff(aux_out["anchor"], targets_mb["aK_target"], targets_mb["aK_mask"], denoms["a_denK"])
    l_v = _masked_sq_sum_diff(v_prior, targets_mb["v_target"], targets_mb["v_mask"], denoms["v_den"], scale=VOLTAGE_SCALE)

    l_soh = l_q100 + l_a100 + AUX_WEIGHT * (l_qk + l_ak)
    l_aux_v = VOLTAGE_WEIGHT * l_v
    l_total = l_soh + l_aux_v

    for name, val in (
        ("L_Q100", l_q100),
        ("L_A100", l_a100),
        ("L_QK", l_qk),
        ("L_AK", l_ak),
        ("L_V", l_v),
        ("L_total", l_total),
    ):
        if not torch.isfinite(val):
            raise FloatingPointError(f"Nonfinite loss term {name}: {val.item()}")

    return {
        "L_Q100": l_q100,
        "L_A100": l_a100,
        "L_QK": l_qk,
        "L_AK": l_ak,
        "L_SOH": l_soh,
        "L_V": l_v,
        "L_aux_V": l_aux_v,
        "L_total": l_total,
    }


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_effective_batch_forward_backward(
    model: m_r3.EODDSSMModel,
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    batch_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
    device: torch.device,
    *,
    microbatch: int = MICROBATCH,
    measure_timing: bool = False,
) -> Dict[str, Any]:
    """Run one complete effective batch with single K100 Masked Module 1 per microbatch (no optimizer.step)."""
    configure_fp32_precision(device)
    idx = np.asarray(batch_indices, dtype=np.int64)
    denoms = compute_effective_batch_denominators(role_pack, masked_cache, idx, aux_cutoff)

    model.train()
    model.zero_grad(set_to_none=True)
    model.reset_call_counters()

    totals = {k: 0.0 for k in ("L_Q100", "L_A100", "L_QK", "L_AK", "L_SOH", "L_V", "L_aux_V", "L_total")}
    v_abs_sum = 0.0
    v_sq_sum = 0.0
    v_pts = 0

    h2d_sec = 0.0
    compute_sec = 0.0
    m1_calls_per_mb: List[int] = []
    micro_slices = [idx[s : s + microbatch] for s in range(0, len(idx), microbatch)]

    if measure_timing:
        _sync_if_cuda(device)
    t_wall_start = time.perf_counter()

    for mb_idx in micro_slices:
        before_m1 = model.get_call_counters()["module1_calls"]
        if measure_timing:
            _sync_if_cuda(device)
        t_h0 = time.perf_counter()
        fwd_in = m_r3.extract_arm_forward_inputs(masked_cache, model.arm, mb_idx, cutoff=100, device=device)
        targets_mb = extract_microbatch_targets(role_pack, masked_cache, mb_idx, aux_cutoff, device)
        if measure_timing:
            _sync_if_cuda(device)
        t_h1 = time.perf_counter()
        h2d_sec += t_h1 - t_h0

        t_c0 = time.perf_counter()
        enc = model.encode_records(fwd_in)
        main_out = model.forecast_from_tokens(enc["tokens"], enc["record_valid"], cutoff=100)
        aux_out = model.forecast_from_tokens(
            enc["tokens"][:, :aux_cutoff],
            enc["record_valid"][:, :aux_cutoff],
            cutoff=aux_cutoff,
        )
        losses = compute_microbatch_loss_terms(main_out, aux_out, enc["V_prior"], targets_mb, denoms)
        losses["L_total"].backward()
        if measure_timing:
            _sync_if_cuda(device)
        t_c1 = time.perf_counter()
        compute_sec += t_c1 - t_c0

        after_m1 = model.get_call_counters()["module1_calls"]
        m1_calls_per_mb.append(after_m1 - before_m1)

        for k in totals:
            totals[k] += float(losses[k].detach().item())

        vm = targets_mb["v_mask"]
        n_vm = int(vm.sum().item())
        if n_vm > 0:
            err = (enc["V_prior"].detach()[vm] - targets_mb["v_target"][vm]).double()
            v_abs_sum += float(err.abs().sum().item())
            v_sq_sum += float(err.square().sum().item())
            v_pts += n_vm

    if measure_timing:
        _sync_if_cuda(device)
    total_wall_sec = time.perf_counter() - t_wall_start

    for pname, p in model.named_parameters():
        if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError(f"Nonfinite accumulated gradient on parameter {pname}")

    return {
        "denoms": denoms,
        "microbatch_count": len(micro_slices),
        "microbatch_sizes": [int(len(s)) for s in micro_slices],
        "module1_calls_per_microbatch": m1_calls_per_mb,
        "call_counters": model.get_call_counters(),
        "losses": totals,
        "v_prior_untrained_or_current": {
            "valid_points": v_pts,
            "MAE_V": v_abs_sum / v_pts if v_pts > 0 else None,
            "RMSE_V": float(np.sqrt(v_sq_sum / v_pts)) if v_pts > 0 else None,
        },
        "timing_sec": {
            "total_wall": total_wall_sec,
            "h2d": h2d_sec,
            "forward_backward": compute_sec,
        },
    }


def run_single_engineering_update(
    model: m_r3.EODDSSMModel,
    optimizer: torch.optim.AdamW,
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    batch_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
    device: torch.device,
    *,
    microbatch: int = MICROBATCH,
) -> Dict[str, Any]:
    """Execute one temporary effective-batch AdamW update with fail-closed gradient clipping."""
    configure_fp32_precision(device)
    before_params = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    fb_info = run_effective_batch_forward_backward(
        model,
        role_pack,
        masked_cache,
        batch_indices,
        aux_cutoff,
        device,
        microbatch=microbatch,
        measure_timing=True,
    )

    _sync_if_cuda(device)
    t_step0 = time.perf_counter()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
    optimizer.step()
    _sync_if_cuda(device)
    clip_step_sec = time.perf_counter() - t_step0

    param_sq_delta = 0.0
    for p_old, p_new in zip(before_params, (p for p in model.parameters() if p.requires_grad)):
        if not torch.isfinite(p_new).all():
            raise FloatingPointError("Nonfinite model parameter after optimizer.step()")
        param_sq_delta += float((p_new.detach() - p_old).double().square().sum().item())

    return {
        **fb_info,
        "grad_norm_pre_clip": float(grad_norm.item()),
        "param_delta_l2": float(np.sqrt(param_sq_delta)),
        "clip_and_step_sec": clip_step_sec,
        "total_update_sec": fb_info["timing_sec"]["total_wall"] + clip_step_sec,
    }


def _parameter_group_map(model: m_r3.EODDSSMModel) -> OrderedDict[str, List[Tuple[str, torch.nn.Parameter]]]:
    """Group trainable parameters for Section 5.4 independent gradient audits."""
    groups: OrderedDict[str, List[Tuple[str, torch.nn.Parameter]]] = OrderedDict()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if model.is_physical:
        groups["observer.param_fc1.weight"] = [(n, p) for n, p in named if n == "intra_encoder.observer.param_fc1.weight"]
        groups["observer.param_fc1.bias"] = [(n, p) for n, p in named if n == "intra_encoder.observer.param_fc1.bias"]
        groups["observer.param_fc2.weight"] = [(n, p) for n, p in named if n == "intra_encoder.observer.param_fc2.weight"]
        groups["observer.param_fc2.bias"] = [(n, p) for n, p in named if n == "intra_encoder.observer.param_fc2.bias"]
        groups["observer.mode_logits"] = [(n, p) for n, p in named if n == "intra_encoder.observer.mode_logits"]
        groups["observer.gamma_logit"] = [(n, p) for n, p in named if n == "intra_encoder.observer.gamma_logit"]
        groups["point_encoder"] = [(n, p) for n, p in named if n.startswith("intra_encoder.point_encoder.")]
    else:
        groups["intra_ctx"] = [(n, p) for n, p in named if n.startswith("intra_encoder.ctx_fc.")]
        groups["intra_ssm"] = [
            (n, p)
            for n, p in named
            if n.startswith("intra_encoder.") and not n.startswith(("intra_encoder.ctx_fc.", "intra_encoder.v_head."))
        ]
        groups["intra_v_head"] = [(n, p) for n, p in named if n.startswith("intra_encoder.v_head.")]

    groups["record_proj"] = [(n, p) for n, p in named if n.startswith("record_proj.")]
    groups["module2_layer0_all"] = [(n, p) for n, p in named if n.startswith("module2.layer0.")]
    groups["module2_layer1_all"] = [(n, p) for n, p in named if n.startswith("module2.layer1.")]
    if model.is_dual_dynamics:
        groups["module2_rec_lambda"] = [
            (n, p) for n, p in named if n.endswith(".lambda_raw") and n.startswith("module2.")
        ]
        groups["module2_age_gain"] = [
            (n, p) for n, p in named if n.endswith(".age_gain_raw") and n.startswith("module2.")
        ]
    else:
        groups["module2_rec_lambda"] = [
            (n, p) for n, p in named if n.endswith(".lambda_raw") and n.startswith("module2.")
        ]
    groups["head_anchor"] = [(n, p) for n, p in named if n.startswith("head.anchor_mlp.")]
    groups["head_query"] = [(n, p) for n, p in named if n.startswith("head.query_mlp.")]
    return groups


def audit_four_loss_gradients(
    model: m_r3.EODDSSMModel,
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    batch_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
    device: torch.device,
    *,
    microbatch: int = MICROBATCH,
) -> Dict[str, Any]:
    """Independently compute accumulated gradients for L_Q100, L_SOH, 0.1*L_V, and L_total (0 updates)."""
    configure_fp32_precision(device)
    idx = np.asarray(batch_indices, dtype=np.int64)
    denoms = compute_effective_batch_denominators(role_pack, masked_cache, idx, aux_cutoff)
    micro_slices = [idx[s : s + microbatch] for s in range(0, len(idx), microbatch)]

    model.train()
    model.zero_grad(set_to_none=True)
    model.reset_call_counters()

    params_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in params_named]
    loss_kinds = ("L_Q100", "L_SOH", "0.1L_V", "L_total")

    # CPU accumulators per parameter per loss kind (None indicates autograd returned None everywhere).
    param_accum: Dict[str, List[torch.Tensor | None]] = {
        lk: [None for _ in params] for lk in loss_kinds
    }
    gen_accum: Dict[str, Dict[str, List[torch.Tensor]]] = {
        lk: {k: [] for k in ("tau", "R", "G")} for lk in loss_kinds
    }
    loss_scalars = {k: 0.0 for k in ("L_Q100", "L_A100", "L_QK", "L_AK", "L_SOH", "L_V", "0.1L_V", "L_total")}
    v_abs_sum, v_sq_sum, v_pts = 0.0, 0.0, 0
    dyn_fb_count, init_fb_count = 0, 0

    for mb_idx in micro_slices:
        fwd_in = m_r3.extract_arm_forward_inputs(masked_cache, model.arm, mb_idx, cutoff=100, device=device)
        targets_mb = extract_microbatch_targets(role_pack, masked_cache, mb_idx, aux_cutoff, device)

        enc = model.encode_records(fwd_in)
        main_out = model.forecast_from_tokens(enc["tokens"], enc["record_valid"], cutoff=100)
        aux_out = model.forecast_from_tokens(
            enc["tokens"][:, :aux_cutoff],
            enc["record_valid"][:, :aux_cutoff],
            cutoff=aux_cutoff,
        )
        losses = compute_microbatch_loss_terms(main_out, aux_out, enc["V_prior"], targets_mb, denoms)

        loss_scalars["L_Q100"] += float(losses["L_Q100"].detach().item())
        loss_scalars["L_A100"] += float(losses["L_A100"].detach().item())
        loss_scalars["L_QK"] += float(losses["L_QK"].detach().item())
        loss_scalars["L_AK"] += float(losses["L_AK"].detach().item())
        loss_scalars["L_SOH"] += float(losses["L_SOH"].detach().item())
        loss_scalars["L_V"] += float(losses["L_V"].detach().item())
        loss_scalars["0.1L_V"] += float(losses["L_aux_V"].detach().item())
        loss_scalars["L_total"] += float(losses["L_total"].detach().item())

        vm = targets_mb["v_mask"]
        n_vm = int(vm.sum().item())
        if n_vm > 0:
            err = (enc["V_prior"].detach()[vm] - targets_mb["v_target"][vm]).double()
            v_abs_sum += float(err.abs().sum().item())
            v_sq_sum += float(err.square().sum().item())
            v_pts += n_vm

        if model.is_physical:
            obs_out = enc["intra_out"]["obs_out"]
            dyn_fb_count += int(obs_out["dynamic_feedback_count"].sum().item())
            init_fb_count += int(obs_out["init_feedback_count"].sum().item())
            extra_targets = [obs_out["tau"], obs_out["R"], obs_out["G"]]
        else:
            extra_targets = []

        all_targets = params + extra_targets
        target_losses = (
            ("L_Q100", losses["L_Q100"], True),
            ("L_SOH", losses["L_SOH"], True),
            ("0.1L_V", losses["L_aux_V"], True),
            ("L_total", losses["L_total"], False),
        )
        for lk, l_tensor, retain in target_losses:
            grads = torch.autograd.grad(l_tensor, all_targets, retain_graph=retain, allow_unused=True)
            for p_i, g in enumerate(grads[: len(params)]):
                if g is not None:
                    g_cpu = g.detach().cpu()
                    if param_accum[lk][p_i] is None:
                        param_accum[lk][p_i] = g_cpu
                    else:
                        param_accum[lk][p_i] = param_accum[lk][p_i] + g_cpu
            if model.is_physical:
                for g_name, g_val in zip(("tau", "R", "G"), grads[len(params) :]):
                    if g_val is None:
                        shape = {"tau": (len(mb_idx),), "R": (len(mb_idx), 2), "G": (len(mb_idx), 2)}[g_name]
                        gen_accum[lk][g_name].append(torch.zeros(shape, dtype=torch.float32))
                    else:
                        gen_accum[lk][g_name].append(g_val.detach().cpu())

    group_map = _parameter_group_map(model)
    name_to_idx = {n: i for i, (n, _) in enumerate(params_named)}
    group_audit: Dict[str, Dict[str, Any]] = {lk: {} for lk in loss_kinds}
    generated_audit: Dict[str, Dict[str, Any]] = {lk: {} for lk in loss_kinds}
    subgroup_audit: Dict[str, Dict[str, Any]] = {lk: {} for lk in loss_kinds}

    for lk in loss_kinds:
        for grp_name, grp_items in group_map.items():
            grp_grads = [param_accum[lk][name_to_idx[n]] for n, _ in grp_items]
            none_cnt = sum(1 for g in grp_grads if g is None)
            present = [g for g in grp_grads if g is not None]
            if not present:
                grad_norm = 0.0
                is_finite = True
            else:
                is_finite = all(bool(torch.isfinite(g).all().item()) for g in present)
                sq = sum(float(g.double().square().sum().item()) for g in present)
                grad_norm = float(np.sqrt(sq))
            group_audit[lk][grp_name] = {
                "grad_norm": grad_norm,
                "finite": is_finite,
                "all_none": none_cnt == len(grp_grads),
                "any_none": none_cnt > 0,
            }

        if model.is_physical:
            # Phase-separated subgroups for mode_logits [2, 5] and gamma_logit [2]
            ml_grad = param_accum[lk][name_to_idx["intra_encoder.observer.mode_logits"]]
            gl_grad = param_accum[lk][name_to_idx["intra_encoder.observer.gamma_logit"]]
            for ph in (0, 1):
                if ml_grad is None:
                    subgroup_audit[lk][f"mode_logits.phase{ph}"] = {"grad_norm": 0.0, "finite": True, "is_none": True}
                else:
                    sub = ml_grad[ph]
                    subgroup_audit[lk][f"mode_logits.phase{ph}"] = {
                        "grad_norm": float(sub.double().norm().item()),
                        "finite": bool(torch.isfinite(sub).all().item()),
                        "is_none": False,
                    }
                if gl_grad is None:
                    subgroup_audit[lk][f"gamma_logit.phase{ph}"] = {"grad_norm": 0.0, "finite": True, "is_none": True}
                else:
                    sub = gl_grad[ph]
                    subgroup_audit[lk][f"gamma_logit.phase{ph}"] = {
                        "grad_norm": float(sub.double().abs().item()),
                        "finite": bool(torch.isfinite(sub).all().item()),
                        "is_none": False,
                    }

            tau_cat = torch.cat(gen_accum[lk]["tau"], dim=0)
            r_cat = torch.cat(gen_accum[lk]["R"], dim=0)
            g_cat = torch.cat(gen_accum[lk]["G"], dim=0)
            for label, tensor in (
                ("tau", tau_cat),
                ("R_chg", r_cat[:, 0]),
                ("R_dis", r_cat[:, 1]),
                ("G_chg", g_cat[:, 0]),
                ("G_dis", g_cat[:, 1]),
            ):
                generated_audit[lk][label] = {
                    "grad_norm": float(tensor.double().norm().item()),
                    "finite": bool(torch.isfinite(tensor).all().item()),
                    "samples": int(tensor.shape[0]),
                }

    return {
        "denoms": denoms,
        "support_counts": {
            **denoms,
            "dynamic_feedback_points": dyn_fb_count,
            "init_feedback_points": init_fb_count,
        },
        "call_counters": model.get_call_counters(),
        "losses": loss_scalars,
        "v_prior_initial": {
            "valid_points": v_pts,
            "MAE_V": v_abs_sum / v_pts if v_pts > 0 else None,
            "RMSE_V": float(np.sqrt(v_sq_sum / v_pts)) if v_pts > 0 else None,
        },
        "parameter_groups": group_audit,
        "generated_params": generated_audit,
        "phase_subgroups": subgroup_audit,
        "raw_param_accum": param_accum,
    }


@torch.no_grad()
def predict_val_clean(
    model: m_r3.EODDSSMModel,
    val_clean_cache: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    microbatch: int = MICROBATCH,
) -> Dict[str, Any]:
    """Run batched Clean K100 validation inference (zero optimizer updates)."""
    configure_fp32_precision(device)
    model.eval()
    model.reset_call_counters()
    n_cells = int(val_clean_cache["Qref"].shape[0])
    q_parts: List[np.ndarray] = []
    a_parts: List[np.ndarray] = []

    _sync_if_cuda(device)
    t0 = time.perf_counter()
    for start in range(0, n_cells, microbatch):
        sl = slice(start, min(start + microbatch, n_cells))
        fwd_in = m_r3.extract_arm_forward_inputs(val_clean_cache, model.arm, sl, cutoff=100, device=device)
        out = model(fwd_in, cutoff=100)
        q_parts.append(out["queries"].detach().cpu().numpy())
        a_parts.append(out["anchor"].detach().cpu().numpy())
    _sync_if_cuda(device)
    wall_sec = time.perf_counter() - t0

    queries = np.concatenate(q_parts, axis=0)
    anchors = np.concatenate(a_parts, axis=0)
    if not (np.isfinite(queries).all() and np.isfinite(anchors).all()):
        raise FloatingPointError("Nonfinite predictions returned in predict_val_clean")

    return {
        "queries": queries,
        "anchor": anchors,
        "cells": n_cells,
        "wall_sec": wall_sec,
        "call_counters": model.get_call_counters(),
    }


def evaluate_val_clean_point_mape(
    pred_queries: np.ndarray,
    val_pack: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    """Compute certified full K100 native point-weighted MAPE + independent manual cross-check."""
    scorer = load_certified_scorer()
    dense = scorer.dense_from_queries(pred_queries)
    aggregates, _ = scorer.score(
        dense,
        val_pack["target_encoded"],
        val_pack["score_mask"],
        val_pack["domains"],
    )
    full = aggregates["full"]

    # Independent manual calculation matching scorer semantics (FP64 interp -> FP32 native -> FP64 error).
    y_q = np.asarray(pred_queries, dtype=np.float64)
    query_coords = np.asarray(val_pack["query_records"], dtype=np.float64)
    positions = np.arange(1, 5001, dtype=np.float64)
    dense_manual = np.stack([np.interp(positions, query_coords, row) for row in y_q], axis=0)
    native_p = (np.float32(0.8) + np.float32(0.2) * dense_manual.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * np.asarray(val_pack["target_encoded"], dtype=np.float32)).astype(np.float64)
    mask = np.asarray(val_pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)

    cell_numer = 0.0
    cell_points = 0
    for i in range(len(native_y)):
        m = mask[i]
        if not m.any():
            continue
        mape_i = float(100.0 * np.mean(np.abs(native_p[i, m] - native_y[i, m]) / native_y[i, m]))
        pts_i = int(m.sum())
        cell_numer += mape_i * pts_i
        cell_points += pts_i
    manual_point_mape = float(cell_numer / cell_points)
    certified_point_mape = float(full["point_MAPE"])
    diff = abs(certified_point_mape - manual_point_mape)

    return {
        "certified_point_MAPE": certified_point_mape,
        "manual_point_MAPE": manual_point_mape,
        "abs_diff": diff,
        "points": int(full["points"]),
        "cells": int(full["cells"]),
        "macro_domain_MAPE": float(full["MAPE"]),
        "finite": bool(np.isfinite(certified_point_mape) and np.isfinite(manual_point_mape)),
    }


def make_resume_payload(
    *,
    lock_sha256: str,
    model: m_r3.EODDSSMModel,
    optimizer: torch.optim.Optimizer,
    successful_update: int,
    samples_seen: int,
    voltage_targets_seen: int,
    best_score: float,
    best_update: int,
    no_improve_count: int,
    intervals: Sequence[Mapping[str, Any]],
    train_seconds: float,
    device: torch.device,
) -> Dict[str, Any]:
    """Assemble R4 unit-level atomic resume checkpoint schema (not persisted during R3)."""
    return {
        "schema_version": "eo_ddssm_v1_r4_resume_v1",
        "lock_sha256": str(lock_sha256),
        "arm": model.arm,
        "seed": model.seed,
        "successful_update": int(successful_update),
        "samples_seen": int(samples_seen),
        "voltage_targets_seen": int(voltage_targets_seen),
        "best_score": float(best_score),
        "best_update": int(best_update),
        "no_improve_count": int(no_improve_count),
        "intervals": list(intervals),
        "train_seconds": float(train_seconds),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "gpu_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def export_training_contract() -> Dict[str, Any]:
    """Return frozen R3_TRAINING_CONTRACT.json payload (formal training explicitly disabled)."""
    return {
        "schema_version": m_r3.R3_SPEC_VERSION,
        "stage": "R3_rev2",
        "formal_training_allowed": FORMAL_TRAINING_ALLOWED,
        "formal_training_units": 0,
        "target_reads": 0,
        "target_scoring": 0,
        "source_selection_sealed": False,
        "legacy_prototype_run_blocked": True,
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "scheduled_units": scheduled_units(),
        "optimizer": {"name": "AdamW", **ADAMW_KWARGS},
        "batching": {
            "effective_batch": EFFECTIVE_BATCH,
            "microbatch": MICROBATCH,
            "tail_batch_preserved": True,
            "fair_order": "np.random.default_rng(np.random.SeedSequence([seed, epoch, 20261030])).permutation(n)",
            "aux_cutoff_schedule": "CUTOFFS=(40, 60, 80)[(successful_update - 1) % 3]",
        },
        "precision": {"dtype": "float32", "tf32_enabled": False},
        "training_view": "Single K=100 Masked Module 1 forward per microbatch; sliced [:40]/[:60]/[:80] without detach",
        "validation_view": "Clean K=100 only",
        "loss": {
            "formula": "L_Q100 + L_A100 + 0.25*(L_QK + L_AK) + 0.1*L_V",
            "denominator_rule": "Full effective batch denominators computed on CPU before microbatch loop; each microbatch divides sum by max(den, 1) and accumulates via .backward()",
            "voltage_scale_V": VOLTAGE_SCALE,
            "voltage_weight": VOLTAGE_WEIGHT,
            "aux_weight": AUX_WEIGHT,
            "grad_clip_norm": GRAD_CLIP,
            "error_if_nonfinite": True,
        },
        "budget_and_selection": {
            "max_successful_updates": MAX_STEPS,
            "validate_every_updates": VALIDATE_EVERY,
            "early_stop_patience_start": EARLY_STOP_START,
            "early_stop_min_update": EARLY_STOP_MIN_STEP,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "selection_metric": "clean K100 full native point_MAPE (min, tie-break earlier within 1e-12; update 0 excluded)",
        },
        "resume_schema": {
            "schema_version": "eo_ddssm_v1_r4_resume_v1",
            "fields": [
                "lock_sha256",
                "arm",
                "seed",
                "successful_update",
                "samples_seen",
                "voltage_targets_seen",
                "best_score",
                "best_update",
                "no_improve_count",
                "intervals",
                "train_seconds",
                "model",
                "optimizer",
                "cpu_rng",
                "gpu_rng",
            ],
        },
    }
