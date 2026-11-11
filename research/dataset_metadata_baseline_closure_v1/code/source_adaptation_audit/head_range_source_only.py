"""Zero-update source-only label/range compatibility audit.

The closed interval[0,1] gives the infimum error allowed by the SambaMixer
sigmoid head. These label projections are aggregate diagnostic bounds. They
are never stored as predictions or used for selection or model modification.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


SOURCE_ROLES = ("train", "val")
MODELS = ("Mamba3-Flow", "Vanilla-Mamba2-Flow", "BatteryMFormer-VIQ", "IC2ML-VIQ",
          "iTransformer-VIQ", "MambaSL-VIQ", "CPMLP-VIQ", "S-Mamba-VIQ", "RUL-Mamba-VIQ",
          "PatchTST-VIQ", "TimeMixerPP-VIQ", "SambaMixer-VIQ")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def role_guard(fold, role, folds):
    require(role in SOURCE_ROLES and fold in folds, "SOURCE_ONLY_FOLD_AND_ROLE_REQUIRED_BEFORE_LOAD")


def write_receipt(path, value):
    temporary = path.with_name(path.name + ".building")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fp32_native(encoded):
    """Identical operation order to historical source supervision and scoring."""
    return np.float32(0.8) + np.float32(0.2) * np.asarray(encoded, dtype=np.float32)


def finite_summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                minimum=float(values.min()), maximum=float(values.max()))


def interval_summary(native, mask, domains, lower=0.0, upper=1.0):
    values, mask = np.asarray(native, dtype=np.float64), np.asarray(mask)
    require(values.ndim == 2 and values.shape == mask.shape and mask.dtype == np.bool_
            and np.asarray(domains).shape == (len(values),), "SOURCE_RANGE_GEOMETRY")
    require(np.isfinite(values[mask]).all(), "SOURCE_SUPPORTED_LABEL_NONFINITE")
    clean = np.where(mask, values, 0.0)
    distance = np.where(mask, np.maximum(np.maximum(lower - clean, clean - upper), 0.0), 0.0)
    positive = mask & (clean > 0.01)
    support, mape_support = mask.sum(axis=1), positive.sum(axis=1)
    eligible, mape_eligible = support > 0, mape_support > 0
    absolute_sums = distance.sum(axis=1)
    ratio = np.zeros_like(clean)
    np.divide(distance, clean, out=ratio, where=positive)
    ratio_sums = ratio.sum(axis=1)
    per_cell_mae = np.divide(absolute_sums, support, out=np.zeros(len(values)), where=eligible)
    per_cell_mape = np.divide(100.0 * ratio_sums, mape_support,
                              out=np.zeros(len(values)), where=mape_eligible)
    selected, count = clean[mask], int(support.sum())
    low_count, high_count = int(((clean < lower) & mask).sum()), int(((clean > upper) & mask).sum())
    source_rows = {}
    for domain in sorted(set(np.asarray(domains).astype(str))):
        index = np.asarray(domains).astype(str) == domain
        denominator = int(support[index].sum())
        positive_count = int(mape_support[index].sum())
        source_rows[domain] = dict(cells=int((index & eligible).sum()), points=denominator,
            above_one=int(((clean[index] > upper) & mask[index]).sum()),
            below_zero=int(((clean[index] < lower) & mask[index]).sum()),
            point_MAE_lower_bound=float(absolute_sums[index].sum() / denominator) if denominator else None,
            point_MAPE_lower_bound_percent=float(100 * ratio_sums[index].sum() / positive_count) if positive_count else None,
            cell_equal_MAE_lower_bound=float(per_cell_mae[index & eligible].mean()) if (index & eligible).any() else None,
            cell_equal_MAPE_lower_bound_percent=float(per_cell_mape[index & mape_eligible].mean())
                if (index & mape_eligible).any() else None)
    domain_mae = [row["cell_equal_MAE_lower_bound"] for row in source_rows.values()
                  if row["cell_equal_MAE_lower_bound"] is not None]
    domain_mape = [row["cell_equal_MAPE_lower_bound_percent"] for row in source_rows.values()
                   if row["cell_equal_MAPE_lower_bound_percent"] is not None]
    return dict(cells=len(values), cells_with_legal_support=int(eligible.sum()), legal_points=count,
        above_one=high_count, below_zero=low_count,
        above_one_fraction=high_count / count if count else None,
        below_zero_fraction=low_count / count if count else None,
        native_minimum=float(selected.min()) if count else None, native_maximum=float(selected.max()) if count else None,
        range_MAE_lower_bound_point_weighted=float(absolute_sums.sum() / count) if count else None,
        range_MSE_lower_bound_point_weighted=float(np.square(distance).sum() / count) if count else None,
        range_MAPE_lower_bound_point_weighted_percent=float(100 * ratio_sums.sum() / mape_support.sum())
            if mape_support.sum() else None,
        cell_equal_MAE_lower_bound=finite_summary(per_cell_mae[eligible]),
        cell_equal_MAPE_lower_bound_percent=finite_summary(per_cell_mape[mape_eligible]),
        source_domain_equal_cell_MAE_lower_bound=float(np.mean(domain_mae)) if domain_mae else None,
        source_domain_equal_cell_MAPE_lower_bound_percent=float(np.mean(domain_mape)) if domain_mape else None,
        mape_legal_points=int(mape_support.sum()), mape_nonpositive_or_near_zero_points_excluded=count - int(mape_support.sum()),
        cells_with_range_conflict=int(((mask & ((clean < lower) | (clean > upper))).any(axis=1)).sum()),
        domains=source_rows)


def official_mambasl_evidence(project):
    path = project / ".cache/official_mamba_sources_v1/MambaSL/models/MambaSingleLayer.py"
    expected = "1cb2068ebbd17c184299df293d2d489d5cdb1ddacb3e9927d09c5d3bf8f0c90f"
    if not path.is_file():
        return dict(status="OFFICIAL_SOURCE_NOT_PRESENT", expected_sha256=expected)
    require(sha(path) == expected, "OFFICIAL_MAMBASL_PINNED_SOURCE_CHANGED")
    text = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(text)
    evidence = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            expression = ast.unparse(node)
            if any(token in expression for token in ("projection", "head", "Sigmoid", "softmax")):
                evidence.append(dict(line=node.lineno, statement=expression))
    return dict(status="AUTHENTICATED_OFFICIAL_SOURCE_DECLARATIONS", sha256=expected, statements=evidence,
                final_range_requires_reading_the_return_path=True)


class SourceOnlyLoader:
    def __init__(self, project):
        self.project = project.resolve()
        sys.path.insert(0, str(self.project))
        self.c = importlib.import_module("scripts.viq10lodo_source_adaptation.common")
        self.data = importlib.import_module("scripts.viq10lodo.data")
        self.native = importlib.import_module("scripts.viq10lodo_baseline_repair.train_native")
        require(self.c.ROOT.resolve() == self.project, "EXACT_SOURCE_PROJECT_REQUIRED")
        self.c.verify_lock()
        self.calls = []
        # The existing implementation is the authority for decoded FP32 labels.
        np.testing.assert_array_equal(self.native._native(np.asarray([-4, 0, 1], np.float32)),
                                      fp32_native(np.asarray([-4, 0, 1], np.float32)))

    def load(self, fold, role):
        role_guard(fold, role, self.c.FOLDS)
        receipt = self.data._cached_role_receipt(fold, role)
        require(receipt["role"] == role and receipt["fold"] == fold, "SOURCE_RECEIPT_ROLE_CHANGED")
        directory = self.data.c.PRIVATE / "data/folds" / fold
        manifest = self.c.read(self.data.c.PRIVATE / "data/DATA_MANIFEST.json")
        require(manifest.get("status") == "ALL_TEN_SOURCE_DATA_PREPARED"
                and manifest.get("cohort_batteries") == 576 and set(manifest["folds"]) == set(self.c.FOLDS),
                "FROZEN576_TEN_SOURCE_MANIFEST_REQUIRED")
        source_field = "source_train" if role == "train" else "source_validation"
        require(receipt["archive"] == manifest["folds"][fold][source_field]
                and self.c.sha(directory / "roles.json") == manifest["folds"][fold]["roles"]["sha256"],
                "SOURCE_MANIFEST_OR_SPLIT_IDENTITY_CHANGED")
        pack = self.c.load_source(fold, role)
        roles = self.c.read(directory / "roles.json")
        np.testing.assert_array_equal(np.asarray(pack["ids"]).astype(str), np.asarray(roles[role]))
        require(not (set(roles[role]) & set(roles["test"]))
                and bool((np.asarray(pack["domains"]).astype(str) != fold).all()), "HELDOUT_BATTERY_IN_SOURCE_PACK")
        np.testing.assert_array_equal(pack["query_records"], self.c.QUERY)
        decoded_fp32 = fp32_native(pack["target_encoded"])
        np.testing.assert_array_equal(decoded_fp32, self.native._native(pack["target_encoded"]))
        decoded = decoded_fp32.astype(np.float64)
        self.calls.append(dict(fold=fold, role=role))
        identity = dict(role_archive_sha256=receipt["archive"]["sha256"],
            role_receipt_sha256=self.c.sha(directory / (role + ".json")), split_sha256=receipt["split_sha256"],
            scaler_sha256=receipt["scaler_sha256"], source_fold=fold, role=role)
        return pack, decoded, identity


def run(project, output):
    loader = SourceOnlyLoader(project)
    result = dict(status="RUNNING_SOURCE_ONLY_HEAD_RANGE_AUDIT", created_utc=datetime.now(timezone.utc).isoformat(),
        source_lock_sha256=loader.c.sha(loader.c.lock_path()), audit_code_sha256=sha(Path(__file__)),
        target_role_calls=0, target_inputs_read=False, target_labels_read=False, model_forward_calls=0,
        backward_calls=0, optimizer_updates=0, per_battery_values_published=False,
        label_decode="FP32(0.8)+FP32(0.2)*FP32(encoded), then FP64 accumulation",
        bounded_head=dict(model="SambaMixer-VIQ", native_closure=[0, 1],
            exact_mathematical_range="(0,1); use closed-interval distance as a conservative infimum",
            diagnostics_are_deployable_predictions=False),
        interpretations=["A range lower bound allows an independent optimal value at each point and ignores model/query coupling.",
            "The MAPE bound uses the historical native_y>0.01 support.",
            "Source contexts overlap across LODO folds and must not be counted as independent batteries.",
            "Range conflict does not identify the cause of target-domain error or explain its full magnitude."], contexts=[])
    output.parent.mkdir(parents=True, exist_ok=True)
    for fold in loader.c.FOLDS:
        for role in SOURCE_ROLES:
            pack, decoded, identity = loader.load(fold, role)
            domains = np.asarray(pack["domains"]).astype(str)
            future = np.arange(5000)[None, :] >= 100
            arrays = loader.native.source_arrays(pack, "SambaMixer-VIQ")
            supports = {
                "all_legal_loss_support_including_history": (decoded, np.asarray(pack["loss_mask"], dtype=bool)),
                "future_dense_loss_support_K100": (decoded, np.asarray(pack["loss_mask"], dtype=bool) & future),
                "query_supervision_K100": (arrays["query_target"], arrays["query_mask"]),
                "anchor_supervision_K100": (arrays["anchor_target"][:, None], arrays["anchor_mask"][:, None]),
                "dense_source_selection_score_K100": (decoded, np.asarray(pack["score_mask"], dtype=bool)
                                                       & future & (decoded > 0.01)),
            }
            summaries = {name: interval_summary(values, mask, domains) for name, (values, mask) in supports.items()}
            result["contexts"].append(dict(**identity, summaries=summaries))
            result["source_role_load_calls"] = list(loader.calls)
            write_receipt(output, result)
            print("SOURCE_HEAD_RANGE", fold, role,
                  summaries["dense_source_selection_score_K100"]["range_MAPE_lower_bound_point_weighted_percent"], flush=True)
            del pack, decoded, arrays, supports, summaries
            gc.collect()
    result["mambasl_official_static_evidence"] = official_mambasl_evidence(project)
    result["status"] = "COMPLETE_SOURCE_ONLY_HEAD_RANGE_AUDIT"
    require(len(loader.calls) == 20 and all(row["role"] in SOURCE_ROLES for row in loader.calls), "EXACT20_SOURCE_CONTEXTS_REQUIRED")
    write_receipt(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.project.resolve(), args.output)["status"], flush=True)


if __name__ == "__main__":
    main()
