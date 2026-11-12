"""Independent private-array replay for the sealed100-unit VIQ-only comparison.

This module neither imports the production scorer nor opens target archives
until the current experiment lock and all source selections are authenticated.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from . import common as c


WINDOWS = {
    "full": (101, 5000), "near": (101, 200), "mid": (201, 500),
    "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000),
}
GROUPS = ("all", "source_supervised_common", "source_unsupervised_stencil")


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def independent_dense(query_values, query_records):
    values = np.asarray(query_values, np.float64)
    query = np.asarray(query_records, np.int64)
    _require(values.ndim == 2 and values.shape[1] == 128 and
             np.array_equal(query, c.QUERY), "INDEPENDENT_FIXED_QUERY_GEOMETRY")
    position = np.arange(1, 5001)
    right = np.searchsorted(query, position, side="right")
    left = np.clip(right - 1, 0, 127)
    right = np.clip(right, 0, 127)
    distance = query[right] - query[left]
    fraction = np.divide(position - query[left], distance,
                         out=np.zeros(5000, np.float64), where=distance != 0)
    fraction = np.clip(fraction, 0., 1.)
    return values[:, left] + fraction * (values[:, right] - values[:, left])


def supervised_stencil(query_support):
    """A dense coordinate is supported when its actual interpolation nodes are."""
    support = np.asarray(query_support, bool)
    _require(support.shape == (128,), "SOURCE_QUERY_SUPPORT_GEOMETRY")
    positions = np.arange(1, 5001)
    right = np.clip(np.searchsorted(c.QUERY, positions, side="left"), 0, 127)
    left = np.clip(right - 1, 0, 127)
    supported = support[left] & support[right]
    exact = c.QUERY[right] == positions
    supported[exact] = support[right[exact]]
    supported[positions < c.QUERY[0]] = support[0]
    supported[positions > c.QUERY[-1]] = support[-1]
    return supported


def array_rows(archive, *, query_support=None):
    """Compute true-SOH cell risks from arrays, preserving every valid label."""
    query = np.asarray(archive["queries"], np.float64)
    stored = np.asarray(archive["prediction"], np.float64)
    dense = independent_dense(query, archive["query_records"])
    np.testing.assert_allclose(dense, stored, rtol=1e-12, atol=1e-11,
                               err_msg="INDEPENDENT_INTERPOLATION_REPLAY")
    target = np.asarray(archive["target_encoded"])
    mask = np.asarray(archive["score_mask"])
    _require(stored.shape == target.shape == mask.shape and mask.dtype == np.bool_
             and stored.shape == (len(query), 5000), "INDEPENDENT_SCORING_GEOMETRY")
    _require(np.isfinite(stored).all() and np.isfinite(target[mask]).all(),
             "INDEPENDENT_NONFINITE_SCORED_VALUES")
    # Preserve the certified archival convention's one FP32 affine conversion.
    prediction_native = np.add(np.float32(.8), np.multiply(np.float32(.2), stored.astype(np.float32)))
    target_native = np.add(np.float32(.8), np.multiply(np.float32(.2), target.astype(np.float32)))
    base = mask & (np.arange(5000)[None] >= 100) & (target_native > .01)
    supported = np.ones(5000, bool) if query_support is None else supervised_stencil(query_support)
    groups = {"all": np.ones(5000, bool),
              "source_supervised_common": supported,
              "source_unsupervised_stencil": ~supported}
    rows = []
    for group, group_mask in groups.items():
        if query_support is None and group != "all":
            continue
        for window, (start, end) in WINDOWS.items():
            coordinate = np.arange(1, 5001)
            eligible = base & (group_mask & (coordinate >= start) & (coordinate <= end))[None]
            for index in range(len(query)):
                valid = eligible[index]
                count = int(valid.sum())
                if count == 0:
                    continue
                truth = target_native[index, valid].astype(np.float64)
                error = prediction_native[index, valid].astype(np.float64) - truth
                bias = float(np.sum(error) / count)
                mse = float(np.dot(error, error) / count)
                row = dict(
                    battery_id=str(archive["ids"][index]), domain=str(archive["domains"][index]),
                    window=window, support_group=group, points=count,
                    MAPE=float(100. * np.sum(np.abs(error) / truth) / count),
                    MAE=float(np.abs(error).sum() / count), RMSE=math.sqrt(mse),
                    signed_bias=bias, level_MSE=bias * bias,
                    centered_MSE=max(0., mse - bias * bias),
                )
                rows.append(row)
    _require(sum(row["support_group"] == "all" and row["window"] == "full"
                 for row in rows) == len(query), "INDEPENDENT_EVERY_FROZEN_CELL_REQUIRED")
    return rows


def aggregate_archive_rows(rows):
    output = {}
    metrics = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
    for window in WINDOWS:
        block = [row for row in rows if row["window"] == window and row["support_group"] == "all"]
        sources = {}
        for domain in sorted({row["domain"] for row in block}):
            selected = [row for row in block if row["domain"] == domain]
            sources[domain] = dict(cells=len(selected), points=sum(row["points"] for row in selected),
                                   **{key: float(np.mean([row[key] for row in selected])) for key in metrics})
        count = sum(row["points"] for row in block)
        output[window] = dict(
            cells=len(block), points=count, sources=sources, source_count=len(sources),
            point_MAPE=float(sum(row["MAPE"] * row["points"] for row in block) / count) if count else None,
            **{key: float(np.mean([value[key] for value in sources.values()])) if sources else None for key in metrics},
        )
    return output


def _compare(actual, expected, differences):
    if isinstance(expected, dict):
        _require(isinstance(actual, dict) and set(actual) == set(expected), "INDEPENDENT_METRIC_KEYS_CHANGED")
        for key in expected:
            _compare(actual[key], expected[key], differences)
    elif expected is None:
        _require(actual is None, "INDEPENDENT_EMPTY_METRIC_CHANGED")
    elif isinstance(expected, (int, float)):
        _require(actual is not None and math.isfinite(float(actual)), "INDEPENDENT_NONFINITE_METRIC")
        difference = abs(float(actual) - float(expected))
        differences.append(difference)
        _require(difference <= 1e-8 + 1e-10 * abs(float(expected)), "INDEPENDENT_METRIC_REPLAY_MISMATCH")
    else:
        _require(actual == expected, "INDEPENDENT_METRIC_VALUE_CHANGED")


def _cohort_digest(archive):
    digest = hashlib.sha256()
    for key in ("ids", "domains", "target_encoded", "score_mask", "loss_mask", "legacy_score_mask",
                "anchor_label_encoded", "anchor_capacity_state", "scaler_sha256", "query_records"):
        value = np.asarray(archive[key])
        digest.update(key.encode())
        digest.update(str(value.shape).encode())
        if value.dtype.kind in "US":
            for text in value.reshape(-1).astype(str):
                encoded = text.encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "little"))
                digest.update(encoded)
        elif np.issubdtype(value.dtype, np.floating):
            digest.update(np.isnan(value).tobytes())
            digest.update(np.isposinf(value).tobytes())
            digest.update(np.isneginf(value).tobytes())
            value = np.nan_to_num(value.astype(np.float64), nan=0., posinf=0., neginf=0.)
            value[value == 0] = 0.
            digest.update(np.ascontiguousarray(value).tobytes())
        else:
            digest.update(np.ascontiguousarray(value.astype(np.int64)).tobytes())
    return digest.hexdigest()


def run():
    """Require the complete sealed experiment, then independently replay arrays."""
    c.verify_lock()
    c.verify_source_seal()
    units = c.units()
    _require(len(units) == 100, "INDEPENDENT_100_UNITS_REQUIRED")
    lock_sha = c.sha(c.REPORT / "EXPERIMENT_LOCK.json")
    seal_sha = c.sha(c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json")
    receipts = []
    for unit in units:
        path = c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
        _require(path.exists(), "INDEPENDENT_EVALUATION_INCOMPLETE_" + unit["name"])
        receipt = c.read(path)
        _require(receipt["status"] == "COMPLETE" and receipt["unit"] == unit
                 and receipt["lock_sha256"] == lock_sha
                 and receipt["source_selection_seal_sha256"] == seal_sha
                 and not receipt["target_used_for_selection"]
                 and receipt["new_optimizer_updates"] == 0, "INDEPENDENT_RECEIPT_IDENTITY")
        receipts.append(receipt)
    support = {}
    for fold in c.FOLDS:
        train = c.load_data(fold, "train", include_reference=False)
        counts = np.asarray(train["loss_mask"][:, c.QUERY - 1], bool).sum(0)
        support[fold] = dict(query_counts=counts.tolist(),
                             unsupported_query_records=c.QUERY[counts == 0].tolist(),
                             source_cells=len(train["ids"]))
        del train
    target_rows, receipt_rows, differences = [], [], []
    cohort_identity = {}
    fold_cells = {}
    for receipt in receipts:
        unit = receipt["unit"]
        roles = {}
        for role in ("source", "target"):
            path = c.PRIVATE / "evaluations" / unit["name"] / (role + ".npz")
            _require(c.sha(path) == receipt["outputs"][role]["archive_sha256"],
                     "INDEPENDENT_ARCHIVE_HASH_CHANGED")
            with np.load(path, allow_pickle=False) as archive_file:
                archive = {key: archive_file[key].copy() for key in archive_file.files}
            identity = _cohort_digest(archive)
            key = unit["fold"] + "/" + role
            _require(key not in cohort_identity or cohort_identity[key] == identity,
                     "INDEPENDENT_MATCHED_COHORT_CHANGED_" + key)
            cohort_identity[key] = identity
            rows = array_rows(archive, query_support=np.asarray(support[unit["fold"]]["query_counts"]) > 0)
            aggregate = aggregate_archive_rows(rows)
            _compare(aggregate, receipt["outputs"][role]["scoring"], differences)
            roles[role] = aggregate
            if role == "target":
                fold_cells[unit["fold"]] = len(archive["ids"])
                target_rows.extend(dict(row, arm=unit["arm"], fold=unit["fold"],
                                        seed=int(unit["seed"]), role="target") for row in rows)
            del archive, rows
        receipt_rows.append(dict(unit=unit, scoring=roles, parameters=receipt["parameters"]))
    _require(sum(fold_cells.values()) == 576 and len(fold_cells) == 10
             and fold_cells["CALCE"] == 5 and fold_cells["UL_PUR"] == 2,
             "INDEPENDENT_FROZEN_576_COHORT_CHANGED")
    private_path = c.PRIVATE / "report" / "TARGET_CELL_METRICS.json"
    c.write(private_path, target_rows)
    public = dict(
        status="PASS_INDEPENDENT_ARRAY_REPLAY", evaluation_units=100,
        target_domains=10, target_cells=sum(fold_cells.values()), target_cells_by_domain=fold_cells,
        metric_numbers_compared=len(differences), maximum_absolute_metric_difference=max(differences, default=0.),
        independent_interpolation="searchsorted_piecewise_linear_with_constant_endpoint_extension",
        native_conversion="FP32(0.8+0.2*encoded), FP64 risk accumulation",
        no_neural_forward=True, new_optimizer_updates=0,
        lock_sha256=lock_sha, source_selection_seal_sha256=seal_sha,
        source_query_support=support, matched_cohort_digests=cohort_identity,
        private_metric_archive_sha256=c.sha(private_path),
        evaluation_receipt_sha256={row["unit"]["name"]: c.sha(
            c.PUBLIC / "evaluation_receipts" / (row["unit"]["name"] + ".json")) for row in receipts},
    )
    c.write(c.PUBLIC / "INDEPENDENT_ARRAY_REVIEW.json", public)
    return public, target_rows, receipt_rows


if __name__ == "__main__":
    run()
