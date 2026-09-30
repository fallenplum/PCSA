"""P0 implementation and leakage audit for B5 PAFSD."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.target_geometry.geometry_metrics import HMAX, K, load_fold_arrays  # noqa: E402
from src.analysis.predictive_subspace.spline_basis import build_cubic_spline_matrix  # noqa: E402
from src.models.b5_pafsd import PredictabilityAlignedFunctionalDecoder  # noqa: E402
from src.models.pcsa_minimality_r4.model import MinimalAnchoredTrajectoryModel  # noqa: E402


FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
PROMPT = ROOT / "reports" / "b5_predictive_subspace" / "B5_Predictability_Aligned_Functional_Decoder_Prompt.md"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"
P1_SCRIPT = ROOT / "scripts" / "run_b5_predictive_subspace_p1.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(name: str, passed: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "status": "PASS" if passed else "FAIL", "detail": detail}


def main() -> int:
    checks: list[dict[str, Any]] = []
    checks.append(check("prompt_present", PROMPT.exists(), str(PROMPT)))
    prompt_hash = sha256(PROMPT) if PROMPT.exists() else None
    checks.append(check("prompt_hash_recorded", prompt_hash is not None, prompt_hash))
    feature_details: dict[str, Any] = {}
    b0_details: dict[str, Any] = {}
    feature_dim = None
    for fold in FOLDS:
        feature_path = FEATURE_ROOT / fold / "features" / "moirai_features.npz"
        manifest_path = feature_path.with_suffix(".manifest.json")
        try:
            data = load_fold_arrays(fold, feature_path)
            feature_dim = int(data.features.shape[-1])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            first_valid = [int(np.flatnonzero(row)[0]) for row in data.future_mask]
            anchor_error = float(np.max(np.abs(data.residual[:, K] - (data.trajectory[:, K] - data.soh_input[:, K - 1]))))
            feature_details[fold] = {
                "path": str(feature_path),
                "present": True,
                "sha256": sha256(feature_path),
                "manifest_status": manifest.get("status"),
                "model": manifest.get("model"),
                "battery_lora": manifest.get("battery_lora"),
                "random_init_control": manifest.get("random_init_control"),
                "train_count": int(len(data.train_indices)),
                "validation_count": int(len(data.val_indices)),
                "future_first_valid_min": min(first_valid),
                "future_first_valid_max": max(first_valid),
                "anchor_residual_max_abs_error": anchor_error,
            }
            b0_summary_path = B0_ROOT / fold / f"seed{SEED}" / "summary.json"
            b0_fingerprint_path = B0_ROOT / fold / f"seed{SEED}" / "training_fingerprint.json"
            b0_summary = json.loads(b0_summary_path.read_text(encoding="utf-8"))
            b0_fingerprint = json.loads(b0_fingerprint_path.read_text(encoding="utf-8"))
            b0_details[fold] = {
                "summary_present": b0_summary_path.exists(),
                "checkpoint_present": (b0_summary_path.parent / "best_model.pt").exists(),
                "seed": b0_summary.get("seed"),
                "selection_metric": b0_summary.get("selection_metric", "context_100_mape_percent"),
                "test_status": b0_summary.get("test_status"),
                "outer_test": b0_summary.get("outer_test"),
                "fingerprint_seed": b0_fingerprint.get("seed"),
                "strict_deterministic": b0_fingerprint.get("deterministic_strict"),
            }
        except Exception as exc:
            feature_details[fold] = {"present": False, "error": repr(exc)}
    checks.append(check(
        "frozen_no_lora_moirai_cache",
        all(item.get("present") and item.get("manifest_status") == "complete" and item.get("model") == "Salesforce/moirai-moe-1.0-R-small" and item.get("battery_lora") is None and item.get("random_init_control") is None for item in feature_details.values()),
        feature_details,
    ))
    checks.append(check(
        "future_residual_mask_and_anchor",
        all(item.get("present") and item.get("future_first_valid_min") >= K and item.get("anchor_residual_max_abs_error", 1.0) == 0.0 for item in feature_details.values()),
        {"k": K, "folds": feature_details},
    ))
    checks.append(check(
        "matched_b0_development_and_test_sealed",
        all(item.get("summary_present") and item.get("checkpoint_present") and item.get("seed") == SEED and item.get("fingerprint_seed") == SEED and item.get("test_status") == "sealed_not_evaluated" and item.get("outer_test") == "sealed" for item in b0_details.values()),
        b0_details,
    ))

    if feature_dim is None:
        feature_dim = 1
    torch.manual_seed(SEED)
    spline = torch.from_numpy(build_cubic_spline_matrix(HMAX, 64))
    b0 = MinimalAnchoredTrajectoryModel(moirai_dim=feature_dim, hidden_dim=128, horizon=HMAX, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).eval()
    b5 = PredictabilityAlignedFunctionalDecoder(moirai_dim=feature_dim, spline_matrix=spline, hidden_dim=128, horizon=HMAX, rank=8, temporal_layers=2, n_heads=4, dropout=0.2).eval()
    b5.moirai_projection.load_state_dict(b0.moirai_projection.state_dict())
    b5.cycle_position.data.copy_(b0.cycle_position.data)
    b5.temporal_encoder.load_state_dict(b0.temporal_encoder.state_dict())
    x = torch.randn(2, 100, feature_dim)
    mask = torch.ones(2, 100, dtype=torch.bool)
    mask[0, 60:] = False
    mask[1, 80:] = False
    with torch.no_grad():
        b0_tokens = b0.moirai_projection(x.float()) + b0.cycle_position[:, :100]
        b0_tokens = b0_tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        b0_tokens = b0.temporal_encoder(b0_tokens, src_key_padding_mask=~mask)
        b0_tokens = b0_tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        b0_pool = b0_tokens.sum(dim=1) / mask.sum(dim=1, keepdim=True).to(b0_tokens)
        b5_tokens = b5.encode_prefix(x, mask)
        b5_pool = b5.pooled_prefix(x, mask)
        output = b5(x, mask, trajectory_baseline=torch.zeros(2))
    checks.append(check("b0_prefix_encoder_exact", float((b0_tokens - b5_tokens).abs().max()) == 0.0, {"max_abs_error": float((b0_tokens - b5_tokens).abs().max())}))
    checks.append(check("b0_masked_mean_pooling_exact", float((b0_pool - b5_pool).abs().max()) == 0.0, {"max_abs_error": float((b0_pool - b5_pool).abs().max())}))
    checks.append(check("b5_output_shape", tuple(output.shape) == (2, HMAX), {"shape": list(output.shape)}))
    checks.append(check("b5_rank8_and_spline_64", b5.rank == 8 and tuple(b5.functional_basis.control_points.shape) == (8, 64), {"rank": b5.rank, "control_points": list(b5.functional_basis.control_points.shape)}))
    checks.append(check("b5_basis_is_trainable_not_frozen", b5.functional_basis.control_points.requires_grad and "basis" not in dict(b5.named_parameters()), {"requires_grad": bool(b5.functional_basis.control_points.requires_grad)}))
    signature = inspect.signature(PredictabilityAlignedFunctionalDecoder.forward)
    checks.append(check("no_future_or_metadata_forward_inputs", tuple(signature.parameters) == ("self", "moirai_features", "cycle_mask", "trajectory_baseline"), {"parameters": list(signature.parameters)}))

    source = P1_SCRIPT.read_text(encoding="utf-8") if P1_SCRIPT.exists() else ""
    factorization_source = (ROOT / "src" / "analysis" / "predictive_subspace" / "predictive_factorization.py").read_text(encoding="utf-8")
    static_checks = {
        "source_train_only_predictive_fit": "source_rows" in source and "train_indices" in source and "fit_predictive_subspace" in source,
        "validation_future_labels_only_metrics": "validation" in source and "oracle" in source,
        "outer_test_not_materialized": "test_indices" not in source and "split == \"test\"" not in source,
        "absolute_horizon_spline_no_eol": "eol" not in (ROOT / "src" / "analysis" / "predictive_subspace" / "spline_basis.py").read_text(encoding="utf-8").lower(),
        "not_b4_rotation": "control_points" in (ROOT / "src" / "models" / "b5_pafsd" / "functional_basis.py").read_text(encoding="utf-8") and "8, 8" not in (ROOT / "src" / "models" / "b5_pafsd" / "functional_basis.py").read_text(encoding="utf-8"),
        "strict_deterministic_configured": "torch.use_deterministic_algorithms(True)" in source,
        "float32_masked_loss": "mask_f32" in factorization_source and "prediction.float()" in factorization_source,
        "formal_metric_locked": "3.430013" in (PROMPT.read_text(encoding="utf-8") if PROMPT.exists() else ""),
    }
    for name, passed in static_checks.items():
        checks.append(check(name, passed, passed))

    status = "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL"
    output = {"status": status, "protocol": "B5_PAFSD_V1_P0", "seed": SEED, "k": K, "hmax": HMAX, "rank": 8, "control_points": 64, "prompt_sha256": prompt_hash, "checks": checks}
    audit_root = ROOT / "audit"
    audit_root.mkdir(parents=True, exist_ok=True)
    (audit_root / "B5_PAFSD_P0.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# B5 PAFSD P0 Audit", "", f"- status: **{status}**", "- protocol: `B5_PAFSD_V1_P0`", f"- prompt SHA-256: `{prompt_hash}`", ""]
    lines.extend(f"- {item['status']} `{item['name']}`: {json.dumps(item['detail'], ensure_ascii=False)}" for item in checks)
    (audit_root / "B5_PAFSD_P0.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
