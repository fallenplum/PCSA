"""Authenticated native-SOH scoring and paired trajectory decomposition.

The module never fits a parameter, clips a prediction, changes support, or
selects a cell from its error. All per-cell outputs are written privately.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DOMAINS = (
    "CALCE",
    "HUST",
    "ISU_ILCC",
    "MATR",
    "MICH",
    "RWTH",
    "SNL",
    "Stanford_2",
    "Tongji",
    "UL_PUR",
)
SEEDS = (31415, 2024, 1234)
DOMAIN_COUNTS = dict(
    CALCE=5,
    HUST=44,
    ISU_ILCC=142,
    MATR=103,
    MICH=30,
    RWTH=48,
    SNL=32,
    Stanford_2=101,
    Tongji=69,
    UL_PUR=2,
)
WINDOWS = dict(
    full=(101, 5000),
    near=(101, 200),
    mid=(201, 500),
    far800=(501, 800),
    far1000=(501, 1000),
    tail=(1001, 5000),
)
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
METRICS = ("MAPE", "MAE", "RMSE")
ANCHOR_FIELDS = ("learned_anchor", "anchor_label_encoded", "anchor_capacity_state")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows):
    rows = list(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def authenticated_path(entry, base):
    path = Path(entry["path"])
    path = path if path.is_absolute() else Path(base) / path
    path = path.resolve(strict=True)
    require(
        path.is_file() and file_sha(path) == entry["sha256"], "ARTIFACT_SHA_MISMATCH"
    )
    return path


def native_decode(encoded):
    return (
        np.float32(0.8) + np.float32(0.2) * np.asarray(encoded, dtype=np.float32)
    ).astype(np.float64)


def verify_samba_numerical_certificate(certificate, units):
    require(
        certificate.get("status") in ("PASS", "COMPLETE"),
        "SAMBA_NUMERICAL_AUTHORIZATION_ALONE_IS_NOT_ACCEPTANCE",
    )
    identities = certificate.get(
        "target_evaluation_receipt_sha256",
        certificate.get("evaluation_receipt_sha256", {}),
    )
    require(
        len(identities) == 30
        and set(identities.values()) == {u["receipt"]["sha256"] for u in units},
        "SAMBA_COMMON_FINAL_NUMERICAL_RULE_REQUIRES_ALL_30_RECEIPTS",
    )
    algorithm = certificate.get("numerical_algorithm_sha256")
    require(
        isinstance(algorithm, str) and len(algorithm) == 64,
        "SAMBA_COMMON_NUMERICAL_ALGORITHM_SHA_MISSING",
    )
    return algorithm


def verify_manifest(manifest_path):
    """Authenticate all metadata before any target array is decoded."""
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = read_json(manifest_path)
    require(manifest.get("schema_version") == 1, "MANIFEST_SCHEMA")
    require(tuple(manifest.get("seeds", ())) == SEEDS, "THREE_FROZEN_SEEDS_REQUIRED")
    require(
        tuple(manifest.get("domains", ())) == DOMAINS, "TEN_FROZEN_DOMAINS_REQUIRED"
    )
    cohort_path = authenticated_path(manifest["cohort_manifest"], manifest_path.parent)
    cohort = read_json(cohort_path)["cells"]
    cohort_ids = {
        domain: sorted(name for name, row in cohort.items() if row["domain"] == domain)
        for domain in DOMAINS
    }
    require(
        {d: len(ids) for d, ids in cohort_ids.items()} == DOMAIN_COUNTS,
        "FROZEN_576_COHORT_CHANGED",
    )
    support_path = authenticated_path(
        manifest["source_query_support"], manifest_path.parent
    )
    support = read_json(support_path)
    require(support.get("source_only") is True, "SOURCE_ONLY_QUERY_RANGE_REQUIRED")
    source_max = {
        row["fold"]: int(row["roles"]["train"]["max_supported_query"])
        for row in support["folds"]
    }
    require(set(source_max) == set(DOMAINS), "SOURCE_RANGE_FOLDS_CHANGED")
    models = []
    excluded = []
    seen_names = set()
    for model in manifest["models"]:
        name = model["name"]
        require(name not in seen_names, "DUPLICATE_CANONICAL_MODEL")
        seen_names.add(name)
        units = model.get("units", [])
        keys = {(unit["fold"], int(unit["seed"])) for unit in units}
        full_matrix = (
            keys == {(fold, seed) for fold in DOMAINS for seed in SEEDS}
            and len(units) == 30
        )
        reason = None
        if model.get("role") not in ("main", "baseline"):
            reason = "ROLE_EXCLUDED"
        elif not full_matrix:
            reason = "INCOMPLETE_30_UNIT_MATRIX"
        elif not model.get("algorithm_identity"):
            reason = "ALGORITHM_IDENTITY_MISSING"
        elif model.get("status") != "CERTIFIED_COMPLETE":
            reason = "MODEL_NOT_CERTIFIED_COMPLETE"
        if reason:
            excluded.append(
                dict(
                    model=name,
                    role=model.get("role"),
                    reason=reason,
                    available_units=len(units),
                )
            )
            continue
        if "SambaMixer" in name:
            require(
                model.get("numerical_compat_certificate") is not None,
                "SAMBA_FULL_MATRIX_NUMERICAL_ACCEPTANCE_REQUIRED",
            )
            numerical_path = authenticated_path(
                model["numerical_compat_certificate"], manifest_path.parent
            )
            numerical_identity = verify_samba_numerical_certificate(
                read_json(numerical_path), units
            )
            require(
                model.get("numerical_compat_identity") == numerical_identity,
                "SAMBA_NUMERICAL_ALGORITHM_IDENTITY_CHANGED",
            )
        bound = []
        for unit in units:
            receipt_path = authenticated_path(unit["receipt"], manifest_path.parent)
            receipt = read_json(receipt_path)
            samba_direct = name == "SambaMixer-VIQ" and unit.get("samba_fp64_chain") is not None
            require(
                receipt.get("status") == ("TARGET_COMPLETE" if samba_direct else "COMPLETE"),
                "TARGET_RECEIPT_NOT_COMPLETE",
            )
            require(
                receipt.get("target_used_for_selection") is False,
                "TARGET_SELECTION_BOUNDARY_NOT_CERTIFIED",
            )
            output_role = unit.get("output_role", "target")
            output = receipt if samba_direct else receipt.get("outputs", {}).get(output_role)
            require(isinstance(output, dict), "CERTIFIED_TARGET_OUTPUT_MISSING")
            require(
                output.get("archive_sha256") == unit["archive"]["sha256"],
                "TARGET_ARCHIVE_RECEIPT_BINDING_CHANGED",
            )
            require(
                unit.get("algorithm_identity") == model["algorithm_identity"],
                "MODEL_NUMERICAL_ALGORITHM_CHANGED_ACROSS_UNITS",
            )
            identity = receipt.get("unit", {})
            require(
                identity.get("arm") == name
                and identity.get("fold") == unit["fold"]
                and int(identity.get("seed", -1)) == int(unit["seed"]),
                "TARGET_RECEIPT_UNIT_COORDINATES_CHANGED",
            )
            if unit.get("source_adaptation_chain") is not None:
                from final_identity import validate_adapted_chain

                validate_adapted_chain(unit["source_adaptation_chain"], receipt, unit, manifest_path.parent)
            elif samba_direct:
                from final_identity import validate_samba_chain

                numerical = validate_samba_chain(unit["samba_fp64_chain"], receipt, unit, manifest_path.parent)
                require(numerical == model["numerical_compat_identity"], "SAMBA_FINAL_RULE_CHANGED")
            elif unit.get("source_selection_certificate") is not None:
                certificate_path = authenticated_path(
                    unit["source_selection_certificate"], manifest_path.parent
                )
                certificate = read_json(certificate_path)
                historical_units = certificate.get("units")
                if isinstance(historical_units, list):
                    require(
                        certificate.get("status") == "PASS"
                        and certificate.get("new_optimizer_updates") == 0
                        and certificate.get("arrays_replayed", 0)
                        >= len(historical_units)
                        and certificate.get("independent_checks", 0) > 0,
                        "HISTORICAL_ARRAY_EXPORT_CERTIFICATE_NOT_VERIFIED",
                    )
                    matched = [
                        row
                        for row in historical_units
                        if row.get("evaluation_receipt_sha256")
                        == unit["receipt"]["sha256"]
                    ]
                    require(
                        len(matched) == 1,
                        "HISTORICAL_RECEIPT_BINDING_MISSING_OR_DUPLICATE",
                    )
                    original = matched[0]
                    require(
                        original.get("target_prediction_archive_sha256")
                        == unit["archive"]["sha256"]
                        and original.get("selected_checkpoint_sha256")
                        == receipt.get("selected_checkpoint_sha256")
                        and original.get("historical_source_selection_seal_sha256")
                        == receipt.get("source_selection_seal_sha256")
                        and original.get("fold") == unit["fold"]
                        and int(original.get("seed", -1)) == int(unit["seed"]),
                        "HISTORICAL_SELECTED_SOURCE_TARGET_IDENTITY_CHANGED",
                    )
                certified_receipts = certificate.get(
                    "target_evaluation_receipt_sha256", {}
                )
                if not certified_receipts:
                    certified_receipts = certificate.get(
                        "evaluation_receipt_sha256", {}
                    )
                certified_receipts = dict(certified_receipts)
                certified_receipts.update(
                    certificate.get("SR_reference_evaluation_receipt_sha256", {})
                )
                if isinstance(historical_units, list):
                    certified_receipts.update(
                        {
                            str(i): row["evaluation_receipt_sha256"]
                            for i, row in enumerate(historical_units)
                        }
                    )
                require(
                    unit["receipt"]["sha256"] in certified_receipts.values(),
                    "TARGET_RECEIPT_NOT_IN_VERIFIED_CHAIN",
                )
                require(
                    certificate.get("target_used_for_selection", False) is False,
                    "CERTIFICATE_USES_TARGET_SELECTION",
                )
            else:
                # Historical stages provide the original seal -> fit -> selected
                # checkpoint -> target receipt chain directly. Preserve that path.
                require(
                    "source_selection_seal" in unit and "fit_receipt" in unit,
                    "SOURCE_SELECTION_CHAIN_MISSING",
                )
                seal_path = authenticated_path(
                    unit["source_selection_seal"], manifest_path.parent
                )
                fit_path = authenticated_path(unit["fit_receipt"], manifest_path.parent)
                seal, fit = read_json(seal_path), read_json(fit_path)
                require(
                    receipt.get("source_selection_seal_sha256")
                    == unit["source_selection_seal"]["sha256"],
                    "SOURCE_SELECTION_SEAL_CHANGED",
                )
                require(
                    seal.get("fit_receipt_sha256", {}).get(identity["name"])
                    == unit["fit_receipt"]["sha256"],
                    "FIT_RECEIPT_NOT_IN_SOURCE_SEAL",
                )
                require(
                    seal.get("target_scored", False) is False
                    and seal.get("target_labels_used_for_selection", False) is False,
                    "SOURCE_SEAL_TARGET_BOUNDARY_CHANGED",
                )
                require(
                    fit.get("selected_checkpoint_sha256")
                    == receipt.get("selected_checkpoint_sha256")
                    and fit.get("selected_update") == receipt.get("selected_update"),
                    "SOURCE_SELECTED_CHECKPOINT_IDENTITY_CHANGED",
                )
            if "SambaMixer" in name:
                require(
                    bool(model.get("numerical_compat_identity"))
                    and unit.get("numerical_compat_identity")
                    == model["numerical_compat_identity"],
                    "SAMBA_REQUIRES_COMMON_APPROVED_FINAL_INFERENCE_IDENTITY",
                )
            array_path = authenticated_path(unit["archive"], manifest_path.parent)
            bound.append(
                dict(unit, archive_path=str(array_path), receipt_path=str(receipt_path))
            )
        models.append(dict(model, units=bound))
    require(
        any(m["name"] == "SR-111" and m["role"] == "main" for m in models),
        "CERTIFIED_SR111_REFERENCE_MISSING",
    )
    return manifest, models, excluded, cohort_ids, source_max


def load_native(unit, expected_ids):
    with np.load(unit["archive_path"], allow_pickle=False) as archive:
        required = (
            "prediction",
            "target_encoded",
            "score_mask",
            "ids",
            "domains",
            "query_records",
            "queries",
            "scaler_sha256",
        )
        require(
            all(key in archive.files for key in required),
            "CANONICAL_ARRAY_FIELDS_MISSING",
        )
        arrays = {key: np.asarray(archive[key]) for key in required}
        for key in ANCHOR_FIELDS:
            if key in archive.files:
                arrays[key] = np.asarray(archive[key])
    prediction = np.asarray(arrays["prediction"], np.float64)
    labels = np.asarray(arrays["target_encoded"], np.float64)
    mask = arrays["score_mask"]
    ids = arrays["ids"].astype(str)
    require(
        prediction.shape == labels.shape == mask.shape == (len(ids), 5000),
        "DENSE_GEOMETRY_CHANGED",
    )
    require(mask.dtype == np.bool_, "LEGAL_MASK_MUST_BE_BOOLEAN")
    require(
        sorted(ids.tolist()) == expected_ids and len(set(ids)) == len(ids),
        "EXACT_FROZEN_TARGET_COHORT_MISMATCH",
    )
    require(
        set(arrays["domains"].astype(str)) == {unit["fold"]}, "TARGET_DOMAIN_CHANGED"
    )
    np.testing.assert_array_equal(arrays["query_records"], QUERY)
    query = np.asarray(arrays["queries"], np.float64)
    require(query.shape == (len(ids), 128), "FIXED_QUERY_GEOMETRY_CHANGED")
    dense = np.stack([np.interp(np.arange(1, 5001), QUERY, row) for row in query])
    np.testing.assert_array_equal(prediction, dense)
    require(
        np.isfinite(prediction).all() and np.isfinite(labels[mask]).all(),
        "NONFINITE_LEGAL_ARRAY_VALUES",
    )
    order = np.argsort(ids)
    p, y = native_decode(prediction[order]), native_decode(labels[order])
    legal = mask[order] & (np.arange(1, 5001)[None] >= 101) & (y > 0.01)
    require(legal.any(axis=1).all(), "BATTERY_WITHOUT_LEGAL_FUTURE_SUPPORT")
    result = dict(
        ids=ids[order],
        prediction=p,
        target=y,
        mask=legal,
        scaler_sha256=str(arrays["scaler_sha256"].item()),
    )
    if all(key in arrays for key in ANCHOR_FIELDS):
        result["anchor_prediction"] = native_decode(
            arrays["learned_anchor"].reshape(-1)[order]
        )
        result["anchor_target"] = native_decode(
            arrays["anchor_label_encoded"].reshape(-1)[order]
        )
        result["anchor_state"] = arrays["anchor_capacity_state"].reshape(-1)[order]
    signature = hashlib.sha256()
    signature.update(json.dumps(result["ids"].tolist(), ensure_ascii=True).encode())
    signature.update(np.ascontiguousarray(legal).tobytes())
    signature.update(np.ascontiguousarray(y[legal]).tobytes())
    signature.update(result["scaler_sha256"].encode())
    if "anchor_target" in result:
        signature.update(np.ascontiguousarray(result["anchor_target"]).tobytes())
        signature.update(np.ascontiguousarray(result["anchor_state"]).tobytes())
    result["support_signature"] = signature.hexdigest()
    return result


def score_unit(data, model, fold, seed, source_max):
    coordinates = np.arange(1, 5001)
    regions = dict(WINDOWS)
    regions["inside_source_query_range"] = (101, source_max)
    regions["outside_source_query_range"] = (source_max + 1, 5000)
    rows, components = [], []
    for index, identity in enumerate(data["ids"]):
        for window, (left, right) in regions.items():
            keep = data["mask"][index] & (coordinates >= left) & (coordinates <= right)
            if not keep.any():
                continue
            target = data["target"][index, keep]
            prediction = data["prediction"][index, keep]
            error = prediction - target
            rows.append(
                dict(
                    model=model,
                    domain=fold,
                    seed=int(seed),
                    id=identity,
                    window=window,
                    points=int(keep.sum()),
                    MAPE=float(100 * np.mean(np.abs(error) / target)),
                    MAE=float(np.mean(np.abs(error))),
                    RMSE=float(np.sqrt(np.mean(error**2))),
                    bias=float(np.mean(error)),
                    mse=float(np.mean(error**2)),
                )
            )
            if "anchor_prediction" not in data or data["anchor_state"][index] != 1:
                continue
            anchor_prediction = float(data["anchor_prediction"][index])
            anchor_target = float(data["anchor_target"][index])
            require(
                np.isfinite([anchor_prediction, anchor_target]).all(),
                "NONFINITE_CERTIFIED_ANCHOR",
            )
            anchor_error = anchor_prediction - anchor_target
            delta_error = (prediction - anchor_prediction) - (target - anchor_target)
            np.testing.assert_allclose(
                error, anchor_error + delta_error, rtol=0, atol=1e-14
            )
            cross = float(2 * anchor_error * np.mean(delta_error))
            delta_mse = float(np.mean(delta_error**2))
            require(
                abs(float(np.mean(error**2)) - (anchor_error**2 + delta_mse + cross))
                <= 1e-12,
                "ANCHOR_CHANGE_MSE_DECOMPOSITION_FAILED",
            )
            components.append(
                dict(
                    model=model,
                    domain=fold,
                    seed=int(seed),
                    id=identity,
                    window=window,
                    points=int(keep.sum()),
                    anchor_target=anchor_target,
                    anchor_prediction=anchor_prediction,
                    anchor_error=anchor_error,
                    anchor_abs_error=abs(anchor_error),
                    trajectory_bias=float(error.mean()),
                    demeaned_shape_MAE=float(np.mean(np.abs(error - error.mean()))),
                    delta_bias=float(delta_error.mean()),
                    delta_MAE=float(np.mean(np.abs(delta_error))),
                    anchor_squared_error=anchor_error**2,
                    delta_mse=delta_mse,
                    anchor_delta_cross_term=cross,
                    oracle_true_anchor_MAE=float(np.mean(np.abs(delta_error))),
                    oracle_true_change_MAE=abs(anchor_error),
                    trajectory_MAE=float(np.mean(np.abs(error))),
                    trajectory_mse=float(np.mean(error**2)),
                )
            )
    return rows, components


def average_seeds(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["domain"], row["id"], row["window"])].append(row)
    output = []
    for (model, domain, identity, window), group in grouped.items():
        require(
            {r["seed"] for r in group} == set(SEEDS) and len(group) == 3,
            "PAIRED_SEED_SUPPORT_CHANGED",
        )
        require(len({r["points"] for r in group}) == 1, "SEED_POINT_SUPPORT_CHANGED")
        numeric = [
            key
            for key, item in group[0].items()
            if isinstance(item, (int, float)) and key not in ("seed", "points")
        ]
        output.append(
            dict(
                model=model,
                domain=domain,
                id=identity,
                window=window,
                points=group[0]["points"],
                **{key: float(np.mean([row[key] for row in group])) for key in numeric},
            )
        )
    return output


def public_aggregate(rows, with_seed=False):
    grouped = defaultdict(list)
    for row in rows:
        key = (row["model"], row["domain"], row["window"])
        if with_seed:
            key += (row["seed"],)
        grouped[key].append(row)
    output = []
    for key, group in sorted(grouped.items()):
        numeric = [
            name
            for name, item in group[0].items()
            if isinstance(item, (int, float)) and name not in ("seed", "points")
        ]
        entry = dict(
            model=key[0],
            domain=key[1],
            window=key[2],
            cells=len(group),
            points=sum(r["points"] for r in group),
        )
        if with_seed:
            entry["seed"] = key[3]
        entry.update(
            {name: float(np.mean([row[name] for row in group])) for name in numeric}
        )
        output.append(entry)
    return output


def overall(domain_rows):
    grouped = defaultdict(list)
    for row in domain_rows:
        grouped[(row["model"], row["window"])].append(row)
    result = []
    for (model, window), group in sorted(grouped.items()):
        result.append(
            dict(
                model=model,
                window=window,
                domains=len(group),
                cells=sum(r["cells"] for r in group),
                complete_ten_domains=len(group) == 10,
                **{
                    metric: float(np.mean([row[metric] for row in group]))
                    for metric in METRICS
                },
            )
        )
    return result


def global_battery_equal(seed_averaged_rows):
    """Mean the paired seed risks first, then weight every supported cell equally.

    RMSE is reported both as mean_cell_RMSE (the original mean risk) and as
    sqrt_mean_cell_MSE. Neither is the RMSE of the seed-mean prediction.
    """
    grouped = defaultdict(list)
    seen = set()
    for row in seed_averaged_rows:
        require("seed" not in row, "GLOBAL_BATTERY_EQUAL_EXPECTS_SEED_AVERAGED_RISKS")
        key = (row["model"], row["domain"], row["id"], row["window"])
        require(key not in seen, "GLOBAL_BATTERY_EQUAL_DUPLICATE_CELL")
        require(row["points"] > 0, "GLOBAL_BATTERY_EQUAL_LEGAL_SUPPORT_REQUIRED")
        seen.add(key)
        grouped[(row["model"], row["window"])].append(row)
    output = []
    for (model, window), rows in sorted(grouped.items()):
        mean_mse = float(np.mean([row["mse"] for row in rows]))
        output.append(dict(model=model, window=window, domains=len({row["domain"] for row in rows}),
            cells=len(rows), points=sum(row["points"] for row in rows), seeds_per_cell=len(SEEDS),
            MAPE=float(np.mean([row["MAPE"] for row in rows])),
            MAE=float(np.mean([row["MAE"] for row in rows])),
            mean_cell_RMSE=float(np.mean([row["RMSE"] for row in rows])),
            mean_cell_MSE=mean_mse, sqrt_mean_cell_MSE=float(np.sqrt(mean_mse)),
            aggregation="mean_three_seed_risks_per_cell_then_equal_weight_supported_cells"))
    return output


def select_baselines(all_risks, models):
    roles = {model["name"]: model["role"] for model in models}
    eligible = [
        row
        for row in all_risks
        if row["window"] == "full"
        and row["complete_ten_domains"]
        and roles[row["model"]] == "baseline"
    ]
    require(len(eligible) >= 5, "FEWER_THAN_FIVE_CERTIFIED_COMPLETE_BASELINES")
    eligible.sort(key=lambda row: (row["MAPE"], row["model"]))
    ranked = [
        dict(row, rank=index + 1, selected_for_figures=index < 5)
        for index, row in enumerate(eligible)
    ]
    return [row["model"] for row in ranked[:5]], ranked


def paired_near_far(seed_averaged_rows, models):
    lookup = {
        (r["model"], r["domain"], r["id"], r["window"]): r for r in seed_averaged_rows
    }
    anchors = [
        r
        for r in seed_averaged_rows
        if r["model"] == "SR-111" and r["window"] == "near"
    ]
    private = []
    for row in anchors:
        domain, identity = row["domain"], row["id"]
        if not all(
            (model, domain, identity, window) in lookup
            for model in models
            for window in ("near", "tail")
        ):
            continue
        for model in models:
            near = lookup[(model, domain, identity, "near")]
            far = lookup[(model, domain, identity, "tail")]
            private.append(
                dict(
                    model=model,
                    domain=domain,
                    id=identity,
                    near_points=near["points"],
                    far_points=far["points"],
                    near_MAE=near["MAE"],
                    far_MAE=far["MAE"],
                    near_MAPE=near["MAPE"],
                    far_MAPE=far["MAPE"],
                )
            )
    grouped = defaultdict(list)
    for row in private:
        grouped[(row["model"], row["domain"])].append(row)
    public = [
        dict(
            model=model,
            domain=domain,
            cells=len(group),
            **{
                key: float(np.mean([r[key] for r in group]))
                for key in ("near_MAE", "far_MAE", "near_MAPE", "far_MAPE")
            },
        )
        for (model, domain), group in sorted(grouped.items())
    ]
    return private, public


def example_selection(cohort_ids):
    rows = []
    for domain in DOMAINS:
        ordered = sorted(
            cohort_ids[domain],
            key=lambda identity: hashlib.sha256(
                f"20261111|{domain}|{identity}".encode()
            ).hexdigest(),
        )
        for index, identity in enumerate(ordered[:3]):
            rows.append(dict(domain=domain, id=identity, example_rank=index + 1))
    require(len(rows) == 29, "DETERMINISTIC_29_CELL_EXAMPLES_CHANGED")
    return rows
