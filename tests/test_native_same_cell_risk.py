"""Synthetic-only checks; no files, training or research artifacts are opened."""
from copy import deepcopy
import math

import pytest

from scripts.autonomous_research_20261020 import native_same_cell_risk as a


def _row(uid, domain, window, *, mae=1., bias=0., full_bias=0., mse=1., support=2):
    support = min(support, a.WINDOWS[window][1] - a.WINDOWS[window][0])
    # A full-centered decomposition with the original full bias retained.
    cross = 2 * full_bias * (bias - full_bias)
    return dict(battery_id=uid, domain=domain, horizon=window, support=support,
                mae=mae, mape=mae, bias=bias, mse=mse, rmse=math.sqrt(mse),
                level_mse=full_bias ** 2, residual_mse=mse - full_bias ** 2 - cross,
                cross_term=cross, negative_prediction_fraction=0.)


def _fixture(spec=None):
    # (task_index, fold_name, domain, battery IDs)
    spec = spec or [(0, "F0", "D0", ["private_cell_0"])]
    folds, records = [], []
    for ti, fid, domain, ids in spec:
        fold = dict(fold_id=fid, task=a.TASKS[ti], held_domain=domain,
                    roles={"held": list(ids)}, role_counts={"held": len(ids)})
        folds.append(fold)
        identity = {key: str(i + 1) * 64 for i, key in enumerate(a._HASH_FIELDS)}
        identity["supported_points"] = 2 * len(ids)
        for group in a.GROUPS:
            records.append(dict(fold_id=fid, task=fold["task"], held_domain=domain,
                                group=group, seed=None if group == "RIDGE" else 42,
                                summary={}, evaluation_identity=deepcopy(identity),
                                cells=[_row(uid, domain, window) for uid in ids for window in a.WINDOWS]))
    return records, folds


def _edit(records, fid, group, uid, window, **values):
    record = next(r for r in records if r["fold_id"] == fid and r["group"] == group)
    row = next(r for r in record["cells"] if r["battery_id"] == uid and r["horizon"] == window)
    row.update(values)
    if set(values) == {"mae"}:
        # Direction-only examples use feasible symmetric errors about zero.
        row["mape"] = row["mae"]
        row["mse"] = row["mae"] ** 2
        row["rmse"] = math.sqrt(row["mse"])
        row["residual_mse"] = row["mse"] - row["level_mse"] - row["cross_term"]


def _all(records, fid, uid, window, **values):
    for group in a.GROUPS:
        _edit(records, fid, group, uid, window, **values)


def _scope(public, control="H_STRONG", later="500_5000"):
    return public["comparisons"][f"F_vs_{control}"]["pairs"][f"near_100_150__{later}"]["ALL"]


@pytest.mark.parametrize("mutation,match", [
    (lambda rs: rs[0]["evaluation_identity"].update(scoring_support_sha256="a" * 64),
     "EVALUATION_IDENTITY_CHANGED"),
    (lambda rs: rs[0]["cells"][0].update(support=1), "SUPPORT"),
    (lambda rs: rs[0]["cells"].pop(), "TEN_ORIGINAL_WINDOWS"),
    (lambda rs: rs[0]["cells"].append(deepcopy(rs[0]["cells"][0])), "DUPLICATE_CELL_WINDOW"),
    (lambda rs: rs[0]["cells"][0].update(mae=float("nan")), "NONFINITE"),
    (lambda rs: rs[0].update(seed=3407), "P0_SEED42"),
    (lambda rs: rs[0]["cells"][0].update(mse=-1.), "NEGATIVE"),
    (lambda rs: rs[0]["cells"][0].update(rmse=2.), "RMSE_SQUARED"),
    (lambda rs: rs[0]["cells"][0].update(cross_term=.1, residual_mse=.9), "FULL_WINDOW_CROSS"),
])
def test_malformed_records_rejected(mutation, match):
    records, folds = _fixture()
    mutation(records)
    with pytest.raises(a.AnalysisError, match=match):
        a.analyze(records, folds)


def test_equal_point_count_does_not_waive_signature_or_cohort_checks():
    records, folds = _fixture([(0, "F0", "D0", ["private_cell_0", "private_cell_1"])])
    # Same total support, redistributed per recipient.
    _edit(records, "F0", "F", "private_cell_0", "100_500", support=1)
    _edit(records, "F0", "F", "private_cell_1", "100_500", support=3)
    # Raise full support identically so this specifically reaches paired-count check.
    for record in records:
        for row in record["cells"]:
            if row["horizon"] == "full":
                row["support"] = 4
        record["evaluation_identity"]["supported_points"] = 8
    with pytest.raises(a.AnalysisError, match="PAIRED_COHORT_OR_WINDOW_SUPPORT_CHANGED"):
        a.analyze(records, folds)
    records, folds = _fixture()
    records[-1] = deepcopy(records[0])
    with pytest.raises(a.AnalysisError, match="DUPLICATE"):
        a.analyze(records, folds)


def test_all_nine_directions_exact_ties_and_private_public_separation():
    ids = [f"private_cell_{i}" for i in range(9)]
    records, folds = _fixture([(0, "F0", "D0", ids)])
    for i, (near_state, later_state) in enumerate((x, y) for x in a.STATES for y in a.STATES):
        for w, state in (("near_100_150", near_state), ("500_5000", later_state)):
            _edit(records, "F0", "F", ids[i], w, mae={"improve": .5, "tie": 1., "worsen": 1.5}[state])
    public, private = a.analyze(records, folds)
    scope = _scope(public)
    assert len(scope["directions"]) == 9
    for direction in scope["directions"].values():
        assert direction["raw_count"] == 1
        assert direction["macro_fraction"] == pytest.approx(1 / 9)
    conditional = scope["later_worsen_given_near_improve"]
    assert conditional["macro_conditional_probability"] == pytest.approx(1 / 3)
    assert conditional["raw_conditional_probability"] == pytest.approx(1 / 3)
    assert len(private) == 9 * 4 * 4
    assert all(uid not in repr(public) for uid in ids)
    assert any(r["battery_id"] == ids[0] for r in private)


def test_same_intersection_exclusions_and_empty_is_none_not_zero():
    records, folds = _fixture([(0, "F0", "D0", ["both", "near_only", "later_only", "neither"])])
    for uid in ("near_only", "neither"):
        _all(records, "F0", uid, "500_5000", support=0)
    for uid in ("later_only", "neither"):
        _all(records, "F0", uid, "near_100_150", support=0)
    # Supported rows require all metrics; unsupported rows may omit them.
    for record in records:
        for row in record["cells"]:
            if row["support"] == 0:
                for metric in a.METRICS:
                    row.pop(metric)
    # A spectacular unpaired near result must not enter paired metrics.
    _edit(records, "F0", "F", "near_only", "near_100_150", mae=1000.)
    public, _ = a.analyze(records, folds)
    scope = _scope(public)
    assert scope["support"]["task_fold_battery_appearances"] == 1
    assert scope["windows_on_same_pair_intersection"]["near_100_150"]["candidate"]["mae"] == 1.
    assert all(v["task_fold_battery_appearances"] == 1 for v in scope["exclusions"].values())
    _all(records, "F0", "both", "500_5000", support=0)
    _all(records, "F0", "later_only", "500_5000", support=0)
    public, _ = a.analyze(records, folds)
    scope = _scope(public)
    assert scope["support"]["supported_folds"] == 0
    assert scope["support"]["supported_tasks"] == 0
    assert scope["support"]["possible_folds"] == scope["support"]["empty_folds"] == 1
    assert scope["support"]["possible_tasks"] == scope["support"]["empty_tasks"] == 1
    shape_support = scope["window_centered_l2"]["500_5000"]["shape_support"]
    assert shape_support["possible_folds"] == shape_support["empty_folds"] == 1
    assert all(v["macro_fraction"] is None and v["raw_count"] == 0
               for v in scope["directions"].values())
    assert scope["windows_on_same_pair_intersection"]["500_5000"]["candidate"]["mae"] is None
    assert scope["later_worsen_given_near_improve"]["macro_conditional_probability"] is None


def test_task_then_fold_equal_weight_and_conditional_is_ratio_of_joint_probabilities():
    records, folds = _fixture([(0, "F0", "D0", ["c0"]),
                              (0, "F1", "D1", ["c1", "c2", "c3"]),
                              (1, "F2", "D2", ["c4"] )])
    # Per-fold near improvement rates 1, 1/3, 0 -> macro 1/3, raw 2/5.
    for fid, uid in (("F0", "c0"), ("F1", "c1")):
        _edit(records, fid, "F", uid, "near_100_150", mae=.5)
    # One joint, in F0 -> macro 1/4, conditional (1/4)/(1/3)=3/4.
    _edit(records, "F0", "F", "c0", "500_5000", mae=1.5)
    public, _ = a.analyze(records, folds)
    conditional = _scope(public)["later_worsen_given_near_improve"]
    assert conditional["macro_near_improve_probability"] == pytest.approx(1 / 3)
    assert conditional["macro_joint_probability"] == pytest.approx(1 / 4)
    assert conditional["macro_conditional_probability"] == pytest.approx(3 / 4)
    assert conditional["raw_conditional_probability"] == .5


def test_same_battery_across_tasks_is_unique_once_but_two_appearances():
    records, folds = _fixture([(0, "F0", "D0", ["shared_private"]),
                              (1, "F1", "D0", ["shared_private"])])
    public, _ = a.analyze(records, folds)
    support = _scope(public)["support"]
    assert support["unique_battery_count"] == 1
    assert support["task_fold_battery_appearances"] == 2
    assert support["point_occurrences_across_task_folds"]["500_5000"] == 4
    assert support["supported_tasks"] == 2


def test_cross_term_and_new_window_centered_component_are_not_original_residual():
    records, folds = _fixture()
    for record in records:
        for row in record["cells"]:
            # Full e=(1,3): bias 2, MSE 5; near subset e=(1):
            # MSE 1 = full-level 4 + original residual 1 + cross -4.
            w = row["horizon"]
            values = _row("private_cell_0", "D0", w, mae=2., bias=2., full_bias=2., mse=5.)
            if w in ("near_100_150", "tau400"):
                values = _row("private_cell_0", "D0", w, mae=1., bias=1., full_bias=2., mse=1., support=1)
            row.update(values)
    public, _ = a.analyze(records, folds)
    scope = _scope(public, later="tau400")
    near = scope["windows_on_same_pair_intersection"]["near_100_150"]["candidate"]
    assert near["mse"] == 1.
    assert near["level_mse"] == 4.
    assert near["residual_mse"] == 1.
    assert near["cross_term"] == -4.
    assert not scope["window_centered_l2"]["tau400"]["available"]
    assert scope["window_centered_l2"]["tau400"]["candidate"]["window_centered_mse"] is None
    assert scope["window_centered_l2"]["near_100_150"]["shape_support"]["task_fold_battery_appearances"] == 0
    full = _scope(public, later="full")["window_centered_l2"]["full"]
    assert full["candidate"]["window_centered_mse"] == 1.
    assert full["candidate"]["window_bias_squared"] == 4.


def test_two_point_window_has_separate_shape_support_and_clipping_audit():
    records, folds = _fixture()
    for record in records:
        for row in record["cells"]:
            if row["horizon"] == "500_5000":
                # Original full bias is zero, so original residual=MSE.
                row.update(bias=1., mse=1. - 5e-13, residual_mse=1. - 5e-13)
    public, _ = a.analyze(records, folds)
    shape = _scope(public)["window_centered_l2"]["500_5000"]
    assert shape["candidate"]["window_centered_mse"] == 0.
    assert shape["tiny_negative_clipping_count"] == {"candidate": 1, "control": 1}
    assert shape["minimum_raw_window_centered_mse"]["candidate"] < 0
    _edit(records, "F0", "F", "private_cell_0", "500_5000", bias=2.)
    with pytest.raises(a.AnalysisError, match="NEGATIVE_BEYOND_TOLERANCE"):
        a.analyze(records, folds)


def test_bad_full_bias_decomposition_or_nan_in_empty_row_is_rejected():
    records, folds = _fixture()
    _edit(records, "F0", "F", "private_cell_0", "near_100_150", level_mse=.1, residual_mse=.9)
    with pytest.raises(a.AnalysisError, match="FULL_BIAS_SQUARED"):
        a.analyze(records, folds)
    records, folds = _fixture()
    _edit(records, "F0", "F", "private_cell_0", "500_5000", support=0, mae=float("nan"))
    with pytest.raises(a.AnalysisError, match="NONFINITE"):
        a.analyze(records, folds)
