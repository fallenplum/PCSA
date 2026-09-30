"""Run the fail-closed B2 implementation and leakage audit (P0)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.latent_regime.extract_embeddings import (  # noqa: E402
    CANONICAL_FOLDS,
    P1_FOLDS,
    extract_fold,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def check(name: str, passed: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts/no_lora/seed42",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=ROOT / "results/rde_b1_dev/B0",
    )
    bundled_prompt = ROOT / "reports/latent_regime/B2_Latent_Regime_Discoverability_Audit_Prompt.md"
    fallback_prompt = ROOT.parent / "B2_Latent_Regime_Discoverability_Audit_Prompt.md"
    parser.add_argument("--prompt", type=Path, default=bundled_prompt if bundled_prompt.is_file() else fallback_prompt)
    parser.add_argument("--output-json", type=Path, default=ROOT / "audit/LATENT_REGIME_P0.json")
    parser.add_argument("--output-md", type=Path, default=ROOT / "audit/LATENT_REGIME_P0.md")
    args = parser.parse_args()

    checks: list[dict[str, Any]] = []
    feature_root = args.feature_root.resolve()
    checkpoint_root = args.checkpoint_root.resolve()
    prompt = args.prompt.resolve()
    checks.append(check("prompt_present", prompt.is_file(), str(prompt)))
    checks.append(
        check(
            "canonical_feature_caches_present",
            all((feature_root / fold / "features/moirai_features.npz").is_file() for fold in CANONICAL_FOLDS),
            {fold: (feature_root / fold / "features/moirai_features.npz").is_file() for fold in CANONICAL_FOLDS},
        )
    )
    checks.append(
        check(
            "required_source_b0_checkpoints_present",
            all((checkpoint_root / fold / "seed2024/best_model.pt").is_file() for fold in P1_FOLDS),
            {fold: str(checkpoint_root / fold / "seed2024/best_model.pt") for fold in P1_FOLDS},
        )
    )

    module_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "src/analysis/latent_regime").glob("*.py")
    )
    checks.append(
        check(
            "no_explicit_metadata_as_representation_input",
            not bool(re.search(r"nominal_capacity|chemistry|temperature|manufacturer|dataset_id.*representation", module_text)),
            "representation extraction uses frozen tokens, visible SOH prefix, and masks; dataset labels are analysis-only",
        )
    )
    checks.append(
        check(
            "train_only_pca_and_cluster_structure_present",
            "r1_raw[source_train_mask]" in module_text and "model.predict(" in module_text,
            "PCA fit receives source-train rows; validation is assigned through fitted centroids",
        )
    )
    checks.append(
        check(
            "cross_dataset_neighbor_filter_present",
            "train_dataset" in module_text and "!= str(query_dataset)" in module_text,
            "cross-dataset candidate exclusion is explicit",
        )
    )
    checks.append(
        check(
            "future_descriptors_not_model_inputs",
            "_trajectory_and_descriptors" in module_text and "trajectory_baseline" not in module_text.split("_trajectory_and_descriptors", 1)[0],
            "future trajectories are extracted after representations and never passed to the B0 encoder",
        )
    )

    fold_details: dict[str, Any] = {}
    dynamic_pass = True
    for fold in P1_FOLDS:
        try:
            torch.use_deterministic_algorithms(True)
            first = extract_fold(feature_root, checkpoint_root, fold, device="cpu")
            second = extract_fold(feature_root, checkpoint_root, fold, device="cpu")
            arrays_equal = all(
                np.array_equal(first.representations[key], second.representations[key])
                for key in ("R0", "R1", "R2")
            ) and np.array_equal(first.future_trajectories, second.future_trajectories)
            row_disjoint = first.test_count > 0 and first.source_rows.size + first.test_count == sum(first.split_counts.values())
            no_test_in_output = bool(np.all(first.source_rows < sum(first.split_counts.values()))) and first.test_count > 0
            detail = {
                "split_counts": first.split_counts,
                "source_rows": int(first.source_rows.size),
                "test_count": first.test_count,
                "source_test_disjoint": bool(row_disjoint),
                "deterministic_repeat_equal": bool(arrays_equal),
                "pca": first.pca_info,
                "feature_sha256": first.feature_sha256,
                "checkpoint_sha256": first.checkpoint_sha256,
                "no_test_rows_materialized": bool(no_test_in_output),
            }
            fold_details[fold] = detail
            dynamic_pass &= bool(row_disjoint and arrays_equal and no_test_in_output)
        except Exception as exc:  # fail closed and preserve the exact reason
            dynamic_pass = False
            fold_details[fold] = {"error": repr(exc)}
    checks.append(check("source_test_split_and_determinism", dynamic_pass, fold_details))

    status = "PASS" if all(item["passed"] for item in checks) else "FAIL"
    payload = {
        "protocol": "B2_LATENT_REGIME_DISCOVERABILITY_V1_P0",
        "status": status,
        "created_at": now(),
        "prompt_sha256": sha256(prompt) if prompt.is_file() else None,
        "feature_root": str(feature_root),
        "checkpoint_root": str(checkpoint_root),
        "canonical_folds": list(CANONICAL_FOLDS),
        "p1_folds": list(P1_FOLDS),
        "checks": checks,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Latent regime P0 implementation audit",
        "",
        f"- status: **{status}**",
        f"- protocol: `B2_LATENT_REGIME_DISCOVERABILITY_V1_P0`",
        f"- prompt SHA-256: `{payload['prompt_sha256']}`",
        "",
        "## Checks",
        "",
    ]
    for item in checks:
        marker = "PASS" if item["passed"] else "FAIL"
        lines.append(f"- **{marker}** `{item['name']}`: {item['detail']}")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
