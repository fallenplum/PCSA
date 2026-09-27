"""Audit the R3 NoExplicitODS structural reference without training."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strict_flags() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def make_model() -> MoiraiBatteryAdapter:
    return MoiraiBatteryAdapter(
        moirai_dim=32,
        physical_dim=3,
        hidden_dim=16,
        horizon=80,
        anchor_count=8,
        pyramid_bins=(1, 2),
        temporal_layers=1,
        n_heads=4,
        dropout=0.0,
        adapter_variant="stage_conditioned_pattern",
        trajectory_decoder="dual_coordinate",
        pattern_mode="off",
        state_modulation_scope="none",
        use_state_summary=False,
        state_summary_mode="off",
        state_summary_slot=False,
        state_mode="off",
        stage_pooling="pyramid",
        latent_delta_mode="both",
    ).eval()


def main() -> int:
    strict_flags()
    torch.manual_seed(2024)
    model = make_model()
    moirai = torch.randn(2, 100, 32)
    physical = torch.randn(2, 100, 3)
    mask = torch.ones(2, 100, dtype=torch.bool)
    baseline = torch.tensor([0.90, 0.85])
    state = torch.randn(2, 100, 11, requires_grad=True)
    altered_state = state.detach() + torch.randn_like(state) * 10.0
    first = model(
        moirai,
        physical,
        mask,
        trajectory_baseline=baseline,
        state_override=state,
    )
    second = model(
        moirai,
        physical,
        mask,
        trajectory_baseline=baseline,
        state_override=altered_state,
    )
    state_invariant = bool(torch.equal(first, second))
    first.square().mean().backward()
    condition_parameters = list(model.conditioned_layers[0].condition.parameters())
    condition_frozen = all(not parameter.requires_grad for parameter in condition_parameters)
    condition_grad_free = all(parameter.grad is None for parameter in condition_parameters)
    state_grad_free = state.grad is None
    anchor_shifted = model(
        moirai,
        physical,
        mask,
        trajectory_baseline=baseline + 0.1,
        state_override=altered_state,
    )
    anchor_retained = bool(not torch.equal(first.detach(), anchor_shifted.detach()))
    checks = {
        "pattern_off": model.pattern_mode == "off" and model.last_pattern_summary is None,
        "state_modulation_scope_none": model.state_modulation_scope == "none",
        "state_mode_off": model.state_mode == "off",
        "state_summary_mode_off": model.state_summary_mode == "off",
        "summary_slot_false": model.state_summary_slot is False and model.state_summary_projection is None,
        "conditioned_blocks_retained": len(model.conditioned_layers) == 1,
        "latent_delta_mode_both": model.latent_delta_mode == "both",
        "stage_pooling_pyramid": model.stage_pooling == "pyramid",
        "dual_coordinate_head_retained": hasattr(model.head, "residual_head") and hasattr(model.head, "absolute_head"),
        "state_perturbation_no_output_effect": state_invariant,
        "state_branch_condition_frozen": condition_frozen,
        "state_branch_no_grad": condition_grad_free and state_grad_free,
        "current_soh_anchor_retained": anchor_retained,
    }
    passed = all(checks.values())
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.strip()
    payload = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R3",
        "status": "PASS" if passed else "FAIL",
        "reference": {
            "name": "NoExplicitODS-Ref",
            "pattern_mode": "off",
            "state_modulation_scope": "none",
            "state_mode": "off",
            "state_summary_mode": "off",
            "state_summary_slot": False,
            "trajectory_baseline": "last_soh",
            "trajectory_decoder": "dual_coordinate",
            "stage_pooling": "pyramid",
            "latent_delta_mode": "both",
            "selection_metric": "val_context_100_mape_percent",
            "outer_test": "sealed",
        },
        "checks": checks,
        "runtime": {
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        },
        "source_hashes": {
            "moirai_adapter_model.py": sha256(ROOT / "src/models/moirai_battery_adapter/model.py"),
            "degradation_queryformer_model.py": sha256(ROOT / "src/models/degradation_queryformer/model.py"),
            "probe.py": sha256(ROOT / "scripts/run_moirai_battery_adapter_probe.py"),
        },
        "git_commit": commit,
    }
    out = ROOT / "results/pcsa_reproducibility_r2/no_explicit_ods_reference_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report = [
        "# NoExplicitODS Structural Reference R2",
        "",
        f"状态：**{payload['status']}**（R3 reference audit）。",
        "",
        "## 固定语义",
        "",
        "NoExplicitODS 保留 backbone latent、z_t / z_t-z_1 / z_t-z_(t-1) 三段 latent 输入、conditioned temporal blocks、StagePyramid、DualCoordinate 和 current-SOH decoder anchor；只关闭显式 11D ODS modulation、summary 和 pattern path。",
        "",
        "## 单元检查",
        "",
    ]
    report.extend(f"- {name}: `{value}`" for name, value in checks.items())
    report.extend(
        [
            "",
            "state perturbation test uses the same latent/physical inputs and current-SOH baseline; only state_override is changed.",
            "Outer test remains sealed. The audit is a structural reference gate, not a mechanism gain claim.",
        ]
    )
    (ROOT / "audit/NO_EXPLICIT_ODS_REFERENCE_R2.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
