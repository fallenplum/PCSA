"""P0 implementation and leakage audit for B4 target geometry/LRFD."""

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
from src.models.b4_lrfd import LowRankFunctionalDecoder  # noqa: E402
from src.models.pcsa_minimality_r4.model import MinimalAnchoredTrajectoryModel  # noqa: E402


FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
PROMPT = ROOT / "reports" / "b4_target_geometry" / "B4_Target_Geometry_LRFD_Experiment_Prompt.md"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"
P1_SCRIPT = ROOT / "scripts" / "run_b4_target_geometry_p1.py"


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
        try:
            data = load_fold_arrays(fold, feature_path)
            feature_dim = int(data.features.shape[-1])
            first_valid = [int(np.flatnonzero(row)[0]) for row in data.future_mask]
            anchor_error = float(np.max(np.abs(data.residual[:, K] - (data.trajectory[:, K] - data.soh_input[:, K - 1]))))
            feature_details[fold] = {
                "path": str(feature_path),
                "present": True,
                "sha256": sha256(feature_path),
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
                "seed": b0_summary.get("seed"),
                "selection_metric": "context_100_mape_percent",
                "test_status": b0_summary.get("test_status"),
                "outer_test": b0_summary.get("outer_test"),
                "fingerprint_seed": b0_fingerprint.get("seed"),
                "strict_deterministic": b0_fingerprint.get("deterministic_strict"),
            }
        except Exception as exc:  # fail closed
            feature_details[fold] = {"present": False, "error": repr(exc)}
    checks.append(check("future_residual_matrix_and_mask", all(item.get("present") and item.get("future_first_valid_min") >= K and item.get("anchor_residual_max_abs_error", 1.0) == 0.0 for item in feature_details.values()), feature_details))
    checks.append(check("matched_b0_development_and_test_sealed", all(item.get("summary_present") and item.get("seed") == SEED and item.get("fingerprint_seed") == SEED and item.get("test_status") == "sealed_not_evaluated" and item.get("outer_test") == "sealed" for item in b0_details.values()), b0_details))

    if feature_dim is None:
        feature_dim = 1
    torch.manual_seed(SEED)
    b0 = MinimalAnchoredTrajectoryModel(moirai_dim=feature_dim, hidden_dim=128, horizon=HMAX, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).eval()
    b4 = LowRankFunctionalDecoder(moirai_dim=feature_dim, hidden_dim=128, horizon=HMAX, rank=8, temporal_layers=2, n_heads=4, dropout=0.2).eval()
    b4.moirai_projection.load_state_dict(b0.moirai_projection.state_dict())
    b4.cycle_position.data.copy_(b0.cycle_position.data)
    b4.temporal_encoder.load_state_dict(b0.temporal_encoder.state_dict())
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
        b4_tokens = b4.encode_prefix(x, mask)
        b4_pool = b4.pooled_prefix(x, mask)
        output = b4(x, mask, trajectory_baseline=torch.zeros(2))
    encoder_error = float((b0_tokens - b4_tokens).abs().max())
    pooling_error = float((b0_pool - b4_pool).abs().max())
    checks.append(check("b4_encoder_matches_b0", encoder_error == 0.0, {"max_abs_error": encoder_error}))
    checks.append(check("b4_masked_mean_pooling_matches_b0", pooling_error == 0.0, {"max_abs_error": pooling_error}))
    checks.append(check("b4_output_shape", tuple(output.shape) == (2, HMAX), {"shape": list(output.shape)}))
    checks.append(check("basis_buffers_frozen", not b4.basis.requires_grad and not b4.mean_residual.requires_grad and "basis" not in dict(b4.named_parameters()) and "mean_residual" not in dict(b4.named_parameters()), {"basis_requires_grad": bool(b4.basis.requires_grad), "mean_requires_grad": bool(b4.mean_residual.requires_grad)}))
    checks.append(check("coefficient_head_exact_rank8", b4.coefficient_head[-1].out_features == 8, {"out_features": b4.coefficient_head[-1].out_features}))
    signature = inspect.signature(LowRankFunctionalDecoder.forward)
    checks.append(check("no_future_or_metadata_forward_inputs", tuple(signature.parameters) == ("self", "moirai_features", "cycle_mask", "trajectory_baseline"), {"parameters": list(signature.parameters)}))

    source = P1_SCRIPT.read_text(encoding="utf-8") if P1_SCRIPT.exists() else ""
    normalized_source_path = ROOT / "src" / "analysis" / "target_geometry" / "normalized_life_pca.py"
    normalized_source = normalized_source_path.read_text(encoding="utf-8") if normalized_source_path.exists() else ""
    static_checks = {
        "basis_fit_called_with_train_only": "train_residual = fold_data.residual[fold_data.train_indices]" in source and "fit_masked_basis(train_residual, train_mask" in source,
        "validation_oracle_label_scope_explicit": "ORACLE_TARGET_SPACE_ONLY_VALIDATION_FUTURE_LABELS_USED_FOR_COEFFICIENT_FIT_NOT_A_DEPLOYMENT_MODEL" in source,
        "normalized_life_true_eol_scope_explicit": "DESCRIPTIVE_ONLY_TRUE_EOL_USED" in normalized_source,
        "no_test_split_in_p1_runner": "split == \"test\"" not in source and "test_indices" not in source,
        "absolute_basis_does_not_use_eol_coordinate": "eol" not in (ROOT / "src" / "analysis" / "target_geometry" / "geometry_metrics.py").read_text(encoding="utf-8").lower(),
        "fixed_rank_set_present": "RANKS = [1,2,3,5,8,16,32]" in (PROMPT.read_text(encoding="utf-8") if PROMPT.exists() else "") and "RANKS" in source,
        "formal_metric_locked": "3.430013" in (PROMPT.read_text(encoding="utf-8") if PROMPT.exists() else ""),
    }
    for name, passed in static_checks.items():
        checks.append(check(name, passed, passed))

    status = "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL"
    output = {"status": status, "protocol": "B4_TARGET_GEOMETRY_V1_P0", "prompt_sha256": prompt_hash, "checks": checks}
    audit_root = ROOT / "audit"
    audit_root.mkdir(parents=True, exist_ok=True)
    (audit_root / "B4_TARGET_GEOMETRY_P0.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# B4 Target Geometry P0 Audit", "", f"- status: **{status}**", f"- protocol: `B4_TARGET_GEOMETRY_V1_P0`", f"- prompt SHA-256: `{prompt_hash}`", ""]
    lines.extend(f"- {item['status']} `{item['name']}`: {json.dumps(item['detail'], ensure_ascii=False)}" for item in checks)
    (audit_root / "B4_TARGET_GEOMETRY_P0.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
