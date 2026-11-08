"""Independent array replay for the sealed nine-model, 180-unit comparison.

Pure array arithmetic is shared with the certified original study. Origin-aware
receipt, lock and seal validation is completed before either origin is opened.
"""
from __future__ import annotations

import numpy as np

from scripts.viq10lodo import independent_review as original
from . import common as c


WINDOWS = original.WINDOWS
GROUPS = original.GROUPS
independent_dense = original.independent_dense
supervised_stencil = original.supervised_stencil
array_rows = original.array_rows
aggregate_archive_rows = original.aggregate_archive_rows
_compare = original._compare
_cohort_digest = original._cohort_digest
_require = original._require


def origin_common(origin):
    if origin == "base":
        return c.base
    if origin == "extension":
        return c
    raise ValueError("UNREGISTERED_REPORT_UNIT_ORIGIN")


def combined_units():
    """Preserve each registered unit object and route its artifact origin."""
    bindings = [dict(unit_origin="base", unit=unit) for unit in c.base.units()]
    bindings += [dict(unit_origin="extension", unit=unit) for unit in c.units()]
    arms = (*c.base.ARMS, *c.ARMS)
    expected = {(arm, fold, seed) for arm in arms for fold in c.FOLDS for seed in c.SEEDS}
    actual = {(row["unit"]["arm"], row["unit"]["fold"], int(row["unit"]["seed"])) for row in bindings}
    _require(len(bindings) == 180 and len({row["unit"]["name"] for row in bindings}) == 180
             and len(arms) == len(set(arms)) == 9 and actual == expected,
             "INDEPENDENT_180_NINE_MODEL_UNITS_REQUIRED")
    _require(sum(row["unit"]["action"] == "new_train" for row in bindings) == 164
             and sum(row["unit"]["action"] == "reuse" for row in bindings) == 16,
             "INDEPENDENT_164_NEW_16_REUSED_REQUIRED")
    return bindings


def support_from_manifests(support_document, data_document):
    """Reuse authenticated source-only support counts without loading arrays."""
    _require(support_document["status"] == "SOURCE_QUERY_AND_ANCHOR_SUPPORT_AUDITED"
             and data_document["status"] == "ALL_TEN_SOURCE_DATA_PREPARED",
             "INDEPENDENT_SOURCE_MANIFEST_STATUS")
    source_cells = {row["fold"]: int(row["source_train"]) for row in data_document["fold_rows"]}
    _require(set(source_cells) == set(c.FOLDS) and len(data_document["fold_rows"]) == 10,
             "INDEPENDENT_SOURCE_DOMAIN_SUPPORT_REQUIRED")
    output = {}
    for fold in c.FOLDS:
        rows = [row for row in support_document["rows"] if row["fold"] == fold and row["role"] == "train"]
        counts = {int(row["query_record"]): int(row["supervised_batteries"]) for row in rows}
        _require(len(rows) == len(counts) == 128 and set(counts) == set(c.QUERY.tolist()),
                 "INDEPENDENT_SOURCE_QUERY_SUPPORT_REQUIRED")
        values = np.asarray([counts[int(query)] for query in c.QUERY], np.int64)
        _require(source_cells[fold] > 0 and np.all((values >= 0) & (values <= source_cells[fold])),
                 "INDEPENDENT_SOURCE_QUERY_COUNTS_INVALID")
        output[fold] = dict(query_counts=values.tolist(),
                            unsupported_query_records=c.QUERY[values == 0].tolist(),
                            source_cells=source_cells[fold])
    return output


def authenticated_receipts(bindings):
    """Preflight all receipts before any prediction archive is accessed."""
    origin_hashes = {}
    for origin in ("base", "extension"):
        common = origin_common(origin)
        origin_hashes[origin] = dict(
            lock_sha256=common.sha(common.REPORT / "EXPERIMENT_LOCK.json"),
            source_selection_seal_sha256=common.sha(common.PUBLIC / "SOURCE_SELECTIONS_SEALED.json"))
    receipts = []
    for binding in bindings:
        origin, unit = binding["unit_origin"], binding["unit"]
        common = origin_common(origin)
        path = common.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
        _require(path.exists(), "INDEPENDENT_EVALUATION_INCOMPLETE_" + unit["name"])
        receipt = common.read(path)
        expected = origin_hashes[origin]
        _require(receipt["status"] == "COMPLETE" and receipt["unit"] == unit
                 and receipt["lock_sha256"] == expected["lock_sha256"]
                 and receipt["source_selection_seal_sha256"] == expected["source_selection_seal_sha256"]
                 and receipt["target_used_for_selection"] is False
                 and receipt["new_optimizer_updates"] == 0, "INDEPENDENT_RECEIPT_IDENTITY")
        fit_path = (common.PUBLIC / "fits" / (unit["name"] + ".json")
                    if unit["action"] == "new_train" else common.base_binding(unit)["fit_receipt_path"])
        fit = common.read(fit_path)
        _require(fit["status"] == "COMPLETE"
                 and receipt["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                 and int(receipt["selected_update"]) == int(fit["selected_update"])
                 and int(receipt["parameters"]) > 0,
                 "INDEPENDENT_SELECTED_SOURCE_RECEIPT_IDENTITY")
        receipts.append(dict(binding, receipt=receipt, receipt_sha256=common.sha(path)))
    return receipts, origin_hashes


def run():
    """Verify both locks and the global 164+16 source seal, then replay 180 units."""
    c.base.verify_lock()
    c.verify_lock()
    c.verify_source_seal()
    c.base.verify_source_seal()
    bindings = combined_units()
    receipts, origin_hashes = authenticated_receipts(bindings)
    support_path = c.base.PUBLIC / "SOURCE_QUERY_ANCHOR_SUPPORT.json"
    data_path = c.base.PUBLIC / "SOURCE_DATA_PREPARATION.json"
    support = support_from_manifests(c.base.read(support_path), c.base.read(data_path))
    target_rows, receipt_rows, differences = [], [], []
    cohort_identity, fold_cells = {}, {}
    for item in receipts:
        origin, unit, receipt = item["unit_origin"], item["unit"], item["receipt"]
        common = origin_common(origin)
        roles = {}
        for role in ("source", "target"):
            path = common.PRIVATE / "evaluations" / unit["name"] / (role + ".npz")
            _require(common.sha(path) == receipt["outputs"][role]["archive_sha256"],
                     "INDEPENDENT_ARCHIVE_HASH_CHANGED")
            with np.load(path, allow_pickle=False) as archive_file:
                archive = {key: archive_file[key].copy() for key in archive_file.files}
            identity = _cohort_digest(archive)
            key = unit["fold"] + "/" + role
            _require(key not in cohort_identity or cohort_identity[key] == identity,
                     "INDEPENDENT_MATCHED_COHORT_CHANGED_" + key)
            cohort_identity[key] = identity
            if role == "target":
                _require(set(archive["domains"].astype(str)) == {unit["fold"]},
                         "INDEPENDENT_HELDOUT_DOMAIN_CHANGED")
            rows = array_rows(archive, query_support=np.asarray(support[unit["fold"]]["query_counts"]) > 0)
            aggregate = aggregate_archive_rows(rows)
            _compare(aggregate, receipt["outputs"][role]["scoring"], differences)
            roles[role] = aggregate
            if role == "target":
                fold_cells[unit["fold"]] = len(archive["ids"])
                target_rows.extend(dict(row, arm=unit["arm"], fold=unit["fold"],
                                        seed=int(unit["seed"]), role="target") for row in rows)
            del archive, rows
        receipt_rows.append(dict(unit=unit, unit_origin=origin, scoring=roles,
                                 parameters=receipt["parameters"],
                                 evaluation_receipt_sha256=item["receipt_sha256"]))
    _require(sum(fold_cells.values()) == 576 and len(fold_cells) == 10
             and fold_cells["CALCE"] == 5 and fold_cells["UL_PUR"] == 2,
             "INDEPENDENT_FROZEN_576_COHORT_CHANGED")
    private_path = c.PRIVATE / "report" / "TARGET_CELL_METRICS.json"
    c.write(private_path, target_rows)
    public = dict(
        status="PASS_INDEPENDENT_180_UNIT_ARRAY_REPLAY", evaluation_units=180,
        model_count=9, original_evaluation_units=100, extension_evaluation_units=80,
        target_domains=10, target_cells=sum(fold_cells.values()), target_cells_by_domain=fold_cells,
        metric_numbers_compared=len(differences), maximum_absolute_metric_difference=max(differences, default=0.),
        independent_interpolation="searchsorted_piecewise_linear_with_constant_endpoint_extension",
        native_conversion="FP32(0.8+0.2*encoded), FP64 risk accumulation",
        no_neural_forward=True, new_optimizer_updates=0,
        origin_execution_identities=origin_hashes,
        global_source_selection_seal_sha256=origin_hashes["extension"]["source_selection_seal_sha256"],
        source_query_support=support, matched_cohort_digests=cohort_identity,
        source_support_manifest_sha256=c.base.sha(support_path),
        source_data_preparation_sha256=c.base.sha(data_path),
        private_metric_archive_sha256=c.sha(private_path),
        evaluation_receipt_sha256={item["unit"]["name"]: item["receipt_sha256"] for item in receipts},
    )
    c.write(c.PUBLIC / "INDEPENDENT_ARRAY_REVIEW.json", public)
    return public, target_rows, receipt_rows


if __name__ == "__main__":
    run()
