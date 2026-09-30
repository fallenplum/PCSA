"""Phase P0 structural and causal-prefix audit for B1 RDE."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.rde_b1 import RDEAnchoredTrajectoryModel, trainable_parameter_count  # noqa: E402


MODEL_PATH = ROOT / "src/models/rde_b1/model.py"
RUNNER_PATH = ROOT / "scripts/run_rde_b1.py"
AUDIT_JSON = ROOT / "audit/RDE_B1_STRUCTURAL_AUDIT.json"
AUDIT_MD = ROOT / "audit/RDE_B1_PRECHECK.md"


def tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(value.tobytes()).hexdigest()


def model_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run() -> dict[str, object]:
    torch.manual_seed(2024)
    model = RDEAnchoredTrajectoryModel(1152, dropout=0.0).eval()
    model_hash_initial = model_hash(model)
    x = torch.randn(2, 100, 1152)
    mask = torch.zeros(2, 100, dtype=torch.bool)
    mask[0, :1] = True
    mask[1, :20] = True
    anchor = torch.tensor([0.91, 0.83], dtype=torch.float32)

    with torch.no_grad():
        y = model(x, mask, anchor)
        diag = model.pop_diagnostics() or {}
        x_future = x.clone()
        x_future[:, 20:] = torch.randn_like(x_future[:, 20:]) * 1000.0
        y_future = model(x_future, mask, anchor)
        _ = model.pop_diagnostics()
        x_masked = x.clone()
        x_masked[0, 1:] = 0.0
        x_masked[1, 20:] = 0.0
        y_masked = model(x_masked, mask, anchor)
        _ = model.pop_diagnostics()
        y_anchor = model(x, mask, anchor + 0.125)
        _ = model.pop_diagnostics()
        normalized = model._prefix_normalize(model.moirai_projection(x.float()).float(), mask)
        dynamics, alpha = model._relative_dynamics(normalized, mask)
        valid = model._valid_scale_mask(mask)

    signature = inspect.signature(RDEAnchoredTrajectoryModel.forward)
    parameter_names = list(signature.parameters)
    source = MODEL_PATH.read_text(encoding="utf-8")
    runner_source = RUNNER_PATH.read_text(encoding="utf-8")
    forbidden_imports = [
        "degradation_queryformer",
        "stagepyramid",
        "population_prior",
        "dann",
        "mmd",
        "expert_bank",
        "battery_lora",
    ]
    checks: dict[str, dict[str, object]] = {}

    def check(name: str, passed: bool, evidence: object) -> None:
        checks[name] = {"passed": bool(passed), "evidence": evidence}

    check(
        "inputs_only_frozen_tokens_mask_anchor",
        parameter_names == ["self", "moirai_features", "cycle_mask", "trajectory_baseline"],
        parameter_names,
    )
    check(
        "no_forbidden_model_imports",
        not any(token in source.lower() for token in forbidden_imports),
        [token for token in forbidden_imports if token in source.lower()],
    )
    check(
        "prefix_normalization_visible_only",
        "weights = cycle_mask.to(dtype=torch.float32).unsqueeze(-1)" in source
        and "(state32 * weights).sum" in source,
        "float32 masked sums over cycle_mask",
    )
    check(
        "future_tokens_do_not_change_prefix_output",
        torch.equal(y, y_future),
        {"output_hash": tensor_hash(y), "perturbed_future_hash": tensor_hash(y_future)},
    )
    check(
        "delta_scale_uses_exact_t_minus_s",
        torch.equal(valid, model._valid_scale_mask(mask))
        and bool(valid[1, 1, 0])
        and not bool(valid[1, 0, 0])
        and bool(valid[1, 5, 1])
        and not bool(valid[1, 4, 1])
        and not bool(valid[1, 20, 2]),
        {"valid_counts": [int(valid[..., i].sum()) for i in range(3)]},
    )
    check(
        "invalid_scales_excluded_from_softmax",
        bool(torch.isfinite(alpha).all())
        and bool((alpha[0, 0] == 0).all())
        and bool((alpha[1, 1:, 1:][valid[1, 1:, 1:]] >= 0).all()),
        {"context1_alpha": alpha[0, 0].tolist(), "context20_s20_alpha": alpha[1, 19, 2].item()},
    )
    check(
        "context_one_zero_dynamics_no_nan",
        bool(torch.isfinite(dynamics).all()) and bool(torch.equal(dynamics[0], torch.zeros_like(dynamics[0]))),
        {"context1_dynamics_norm": float(dynamics[0].norm())},
    )
    check(
        "masked_tokens_inert",
        torch.equal(y, y_masked),
        {"output_hash": tensor_hash(y), "masked_zero_hash": tensor_hash(y_masked)},
    )
    check("output_shape_5000", tuple(y.shape) == (2, 5000), list(y.shape))
    anchor_delta = y_anchor - y
    check(
        "anchor_is_last_visible_soh",
        bool(torch.allclose(anchor_delta, torch.full_like(anchor_delta, 0.125), atol=2e-6, rtol=0.0)),
        {"min_delta": float(anchor_delta.min()), "max_delta": float(anchor_delta.max())},
    )
    parameter_count = trainable_parameter_count(model)
    check("parameter_budget", parameter_count <= 750_000, parameter_count)

    torch.manual_seed(2024)
    repeat_model_a = RDEAnchoredTrajectoryModel(1152, dropout=0.0).eval()
    torch.manual_seed(2024)
    repeat_model_b = RDEAnchoredTrajectoryModel(1152, dropout=0.0).eval()
    with torch.no_grad():
        repeat_a = repeat_model_a(x, mask, anchor)
        repeat_b = repeat_model_b(x, mask, anchor)
    check(
        "strict_deterministic_repeat",
        model_hash(repeat_model_a) == model_hash(repeat_model_b) and torch.equal(repeat_a, repeat_b),
        {"state_hash_a": model_hash(repeat_model_a), "state_hash_b": model_hash(repeat_model_b), "output_hash": tensor_hash(repeat_a)},
    )
    check(
        "float32_amp_masked_loss_denominator",
        "mask_f32 = mask.to(dtype=torch.float32)" in runner_source
        and "mask_f32.sum().clamp_min(1.0)" in runner_source,
        "masked_mse casts mask and denominator to float32",
    )
    check(
        "development_test_split_sealed",
        '"test_status": "sealed_not_evaluated"' in runner_source
        and "if not args.skip_test:" in runner_source,
        "--skip-test controls test evaluation",
    )
    check(
        "diagnostics_export_keys",
        all(key in diag for key in ("mean_alpha_s1", "mean_alpha_s5", "mean_alpha_s20", "mean_gate", "gate_std", "state_norm", "dynamics_norm", "dynamics_to_state_norm_ratio")),
        sorted(diag),
    )
    return {
        "protocol": "B1_RDE_MOIRAI_ANCHOR_V1_P0",
        "status": "PASS" if all(item["passed"] for item in checks.values()) else "FAIL",
        "model_parameters": parameter_count,
        "model_initial_state_hash": model_hash_initial,
        "checks": checks,
    }


def write_outputs(result: dict[str, object]) -> None:
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# RDE B1 P0 structural precheck",
        "",
        f"- status: **{result['status']}**",
        f"- protocol: `{result['protocol']}`",
        f"- trainable parameters: `{result['model_parameters']}`",
        "- outer test: not evaluated by this audit or by the development runner when `--skip-test` is set",
        "",
        "## Checks",
        "",
        "| Check | Status | Evidence |",
        "|---|---|---|",
    ]
    for name, payload in result["checks"].items():
        evidence = json.dumps(payload["evidence"], ensure_ascii=False, separators=(",", ":"))
        lines.append(f"| `{name}` | {'PASS' if payload['passed'] else 'FAIL'} | `{evidence}` |")
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    result = run()
    write_outputs(result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(0 if result["status"] == "PASS" else 1)

