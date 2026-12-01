"""Create compact, provenance-aware P3 input and baseline audit tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.shared_degradation_state_v1.data import ROOT


DOMAINS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
PARAMS = {
    "TimeMixerPP-VIQ": 62462025,
    "Mamba3-Flow": 163349,
    "Mamba3-Direct": 177109,
    "Vanilla-Mamba2-Flow": 100525,
    "BatteryMFormer-VIQ": 2581234,
    "CPMLP-VIQ": 453505,
    "IC2ML-VIQ": 7415907,
    "iTransformer-VIQ": 4684929,
    "S-Mamba-VIQ": None,
    "PatchTST-VIQ": 5038657,
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit_data(output: Path, corpus_root: Path) -> None:
    binding_path = ROOT / ".cache" / "shared_degradation_state_v1" / "BINDING_PRIVATE.json"
    binding = json.loads(binding_path.read_text(encoding="utf-8")) if binding_path.is_file() else None
    binding_cells = binding.get("cells", {}) if binding else {}
    manifest_path = ROOT.parent / "_causal_delta_bridge_20261028_worktree" / ".cache" / "causal_delta_bridge_20261028" / "P0_DATA_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    manifest_cells = manifest.get("cells", {}) if manifest else {}
    rows = []
    for domain in DOMAINS:
        path = corpus_root / f"{domain}.npz"
        domain_binding = {key: value for key, value in binding_cells.items() if value.get("domain") == domain}
        domain_manifest = [cell for cell in manifest_cells.values() if cell.get("domain") == domain]
        bridge_present = 0
        bridge_schema = "NA"
        manifest_root = manifest_path.parent
        for cell in domain_manifest:
            target_path = manifest_root / cell["target"]["path"]
            if target_path.is_file():
                bridge_present += 1
                if bridge_schema == "NA":
                    with np.load(target_path, allow_pickle=False) as target:
                        bridge_schema = ";".join(f"{name}={tuple(int(v) for v in target[name].shape)}" for name in ("target_encoded", "target_mask", "processed_ordinal_index"))
        physical_present = 0
        physical_schema = "NA"
        for cell in domain_binding.values():
            physical_path = Path(cell["path"])
            if physical_path.is_file():
                physical_present += 1
                if physical_schema == "NA":
                    with np.load(physical_path, allow_pickle=False) as physical:
                        shape = tuple(int(v) for v in physical["physical_viq"].shape)
                        mask_shape = tuple(int(v) for v in physical["point_mask"].shape)
                        physical_schema = f"physical_viq={shape};point_mask={mask_shape}"
        row: dict[str, object] = {
            "domain": domain,
            "status": "PHYSICAL_CANONICAL_IDENTITY_READY_R1_CACHE_PENDING",
            "reason": "十域 physical_viq/raw binding 与 canonical ID 可用，EO R1 static cache、scaler、calibration、source-role builder 尚未完成",
            "binding_cells": len(domain_binding),
            "physical_arrays_present": physical_present,
            "physical_schema": physical_schema,
            "binding_sha256": binding.get("physical_binding_sha256", "NA") if binding else "NA",
            "binding_file_sha256": _sha(binding_path) if binding_path.is_file() else "NA",
            "p0_manifest_cells": len(manifest_cells),
            "p0_manifest_sha256": _sha(manifest_path) if manifest_path.is_file() else "NA",
            "bridge_target_archives_present": bridge_present,
            "bridge_target_schema": bridge_schema,
            "canonical_label_contract": "corpus.npz:soh_trajectory+trajectory_mask",
            "bridge_target_role": "ordinal_mapping_only",
        }
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                ids = archive["battery_id"].astype(str)
                dataset_ids = archive["canonical_dataset_id"].astype(str)
                split = archive["split"].astype(str)
                label = archive["soh_trajectory"]
                label_mask = archive["trajectory_mask"].astype(bool)
                binding_ids = set(domain_binding)
                domain_mask = dataset_ids == domain
                domain_ids = set(ids[domain_mask].tolist())
                id_alignment = domain_ids == binding_ids
                k100_ok = bool(not np.any(label_mask[:, :100]))
                if k100_ok:
                    for mask_row in label_mask:
                        support = np.flatnonzero(mask_row)
                        if support.size and not np.array_equal(support, np.arange(support[0], support[-1] + 1)):
                            k100_ok = False
                            break
                row.update(
                    {
                        "candidate_corpus": str(path),
                        "candidate_corpus_sha256": _sha(path),
                        "candidate_cells": int(split.size),
                        "candidate_domain_cells": int(domain_mask.sum()),
                        "candidate_train": int(np.sum(split == "train")),
                        "candidate_val": int(np.sum(split == "val")),
                        "candidate_test": int(np.sum(split == "test")),
                        "candidate_schema": "BDTF cycle_curve_data, not EO R1 static cache",
                        "id_alignment": id_alignment,
                        "canonical_label_schema": f"soh_trajectory={tuple(int(v) for v in label.shape)};trajectory_mask={tuple(int(v) for v in label_mask.shape)}",
                        "canonical_k100_mask_ok": k100_ok,
                    }
                )
        else:
            row.update({"candidate_corpus": "NA", "candidate_corpus_sha256": "NA", "candidate_cells": "NA", "id_alignment": False})
        rows.append(row)
    _write(output, rows)


def audit_baselines(input_csv: Path, output: Path, comparison_output: Path) -> None:
    with input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [r for r in rows if r.get("seed") == "2024" and r.get("window") == "full"]
    by_model: dict[str, dict[str, dict[str, str]]] = {}
    for row in selected:
        by_model.setdefault(row["model"], {})[row["domain"]] = row
    out_rows = []
    for model, domains in sorted(by_model.items()):
        values = [float(domains[d]["MAPE"]) for d in DOMAINS if d in domains]
        item: dict[str, object] = {
            "Model": model,
            "Params": PARAMS.get(model, "NA"),
            "Seed": 2024,
            "TaskStatus": "TASK_MATCHED_TRAINING_DIFFERENT",
            "Equal-Domain MAPE": float(np.mean(values)) if len(values) == len(DOMAINS) else "NA",
        }
        for domain in DOMAINS:
            item[domain] = domains.get(domain, {}).get("MAPE", "NA")
        out_rows.append(item)
    for model, status in (("Route-10-FixedSpectrum", "NOT_RUN_SERVER_BLOCKED"), ("Route-10-FreeSpectrum", "NOT_RUN_SERVER_BLOCKED")):
        item = {"Model": model, "Params": 101459 if "Fixed" in model else 101463, "Seed": 2024, "TaskStatus": status, "Equal-Domain MAPE": "NA"}
        item.update({d: "NA" for d in DOMAINS})
        out_rows.append(item)
    _write(output, out_rows)
    _write(comparison_output, out_rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data")
    data.add_argument("--corpus-root", type=Path, default=ROOT.parent / "battery-tsfm-bdtf-paper" / "cache" / "fold_corpora")
    data.add_argument("--output", type=Path, default=ROOT / "research/eo_ddssm_final_validation/P3_DATA_IDENTITY_AUDIT.csv")
    base = sub.add_parser("baselines")
    base.add_argument("--input", type=Path, default=ROOT.parent / "PCSA/research/dataset_metadata_baseline_closure_v1/results/final_visualization/DOMAIN_SEED_WINDOW_METRICS.csv")
    base.add_argument("--output", type=Path, default=ROOT / "research/eo_ddssm_final_validation/P3_BASELINE_COMPARABILITY.csv")
    base.add_argument("--comparison-output", type=Path, default=ROOT / "research/eo_ddssm_final_validation/P3_BASELINE_COMPARISON.csv")
    args = parser.parse_args()
    if args.command == "data":
        audit_data(args.output, args.corpus_root)
    else:
        audit_baselines(args.input, args.output, args.comparison_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
