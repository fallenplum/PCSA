from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, sha256, write_json


MODELS = {
    "DLinear": ["soh_input", "trajectory_mask", "soh_trajectory"],
    "CPMLP": ["cycle_curve_data", "cycle_attn_mask", "soh_trajectory", "trajectory_mask"],
    "PatchTST": ["cycle_curve_data", "cycle_attn_mask", "soh_trajectory", "trajectory_mask"],
    "iTransformer": ["cycle_curve_data", "cycle_attn_mask", "soh_trajectory", "trajectory_mask"],
    "CPTransformer": ["cycle_curve_data", "cycle_attn_mask", "soh_trajectory", "trajectory_mask"],
    "BatteryMFormer": ["cycle_curve_data", "cycle_attn_mask", "soh_input", "cycle_features", "soh_trajectory", "trajectory_mask"],
}


def main() -> int:
    corpus = DATA / "corpus.npz"
    with np.load(corpus, allow_pickle=False) as archive:
        keys = set(archive.files)
        curve_shape = list(archive["cycle_curve_data"].shape)
    vendor = ROOT / "baselines/BatteryMFormer"
    rows = []
    for model, required in MODELS.items():
        code = vendor / "models" / f"{model}.py"
        missing = sorted(set(required) - keys)
        rows.append({
            "model": model,
            "status": "READY" if code.is_file() and not missing else "BLOCKED",
            "implementation": str(code.relative_to(ROOT)) if code.is_file() else None,
            "implementation_sha256": sha256(code) if code.is_file() else None,
            "required_fields": required,
            "missing_fields": missing,
        })
    rows.append({"model": "TimesNet", "status": "IMPLEMENTATION_MISSING_NOT_MANDATORY", "implementation": None, "required_fields": [], "missing_fields": []})
    payload = {
        "status": "PASS" if all(row["status"] == "READY" for row in rows if row["model"] != "TimesNet") else "FAIL",
        "corpus_sha256": sha256(corpus),
        "curve_shape": curve_shape,
        "condition_policy": "fixed zero vector; target-domain metadata never used",
        "models": rows,
    }
    write_json(ROOT / "audit/BASELINE_DATA_DEPENDENCY_AUDIT.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

