"""Finite CPU synthetic checks for source-only range statistics."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import head_range_source_only as audit


def source_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def run():
    workspace = Path(__file__).resolve().parents[2]
    tests = []
    try:
        audit.role_guard("HUST", "test", ("HUST",))
    except ValueError as error:
        assert "BEFORE_LOAD" in str(error)
    else:
        raise AssertionError("TARGET_ROLE_ACCEPTED")
    audit.role_guard("HUST", "train", ("HUST",))
    audit.role_guard("HUST", "val", ("HUST",))
    tests.append("target_role_rejected_before_any_source_loader_access")

    native_path = workspace / "_baseline_validity_repair_v1/scripts/viq10lodo_baseline_repair/train_native.py"
    original_native = source_function(native_path, "_native", {"np": np})
    encoded = np.array([-4, -3.9, -0.5, 0, 0.5, 1, 5, np.nan], dtype=np.float64)
    np.testing.assert_array_equal(audit.fp32_native(encoded), original_native(encoded))
    assert audit.fp32_native(encoded).dtype == np.float32
    tests.append("native_decode_bitwise_identical_to_original_FP32_source_helper")

    native = np.array([[1.2, 0.9, 0, -0.2, np.nan]])
    mask = np.array([[True, True, True, True, False]])
    result = audit.interval_summary(native, mask, np.array(["SYNTHETIC"]))
    assert result["above_one"] == result["below_zero"] == 1
    assert result["legal_points"] == 4 and result["mape_legal_points"] == 2
    np.testing.assert_allclose(result["range_MAE_lower_bound_point_weighted"], 0.1, atol=1e-14)
    np.testing.assert_allclose(result["range_MAPE_lower_bound_point_weighted_percent"], 100 / 12, atol=1e-12)
    tests.append("analytic_interval_distance_and_MAPE_support_with_masked_nan")

    values = np.array([[1.2, 0.9], [0.8, np.nan]])
    support = np.array([[True, True], [True, False]])
    result = audit.interval_summary(values, support, np.array(["A", "B"]))
    np.testing.assert_allclose(result["range_MAE_lower_bound_point_weighted"], 0.2 / 3, atol=1e-14)
    np.testing.assert_allclose(result["cell_equal_MAE_lower_bound"]["mean"], 0.05, atol=1e-14)
    np.testing.assert_allclose(result["source_domain_equal_cell_MAE_lower_bound"], 0.05, atol=1e-14)
    tests.append("point_equal_cell_equal_and_domain_equal_are_distinguished")

    empty = audit.interval_summary(np.full((2, 3), np.nan), np.zeros((2, 3), dtype=bool), np.array(["A", "B"]))
    assert empty["legal_points"] == 0 and empty["native_minimum"] is None
    json.dumps(empty, allow_nan=False)
    inside = audit.interval_summary(np.array([[0, 0.5, 1.0]]), np.ones((1, 3), dtype=bool), np.array(["A"]))
    assert inside["range_MAE_lower_bound_point_weighted"] == 0
    assert inside["range_MAPE_lower_bound_point_weighted_percent"] == 0
    tests.append("all_missing_and_no_range_conflict_are_finite_and_explicit")

    rng = np.random.default_rng(20261111)
    labels = rng.uniform(-0.2, 1.4, size=(32, 128))
    allowed_prediction = rng.uniform(0, 1, size=labels.shape)
    distance = np.maximum(np.maximum(-labels, labels - 1), 0)
    assert np.all(np.abs(allowed_prediction - labels) >= distance - 1e-15)
    tests.append("bounded_predictions_cannot_beat_the_interval_distance_infimum")

    metrics_path = workspace / "_srsr_kernel_efficiency_evidence_v1/private/portable/scripts/signal_only_4lodo_epo/metrics.py"
    windows = {"full": (101, 5000), "near": (101, 200), "mid": (201, 500),
               "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000)}
    original_score = source_function(metrics_path, "score", {"np": np, "c": SimpleNamespace(require=audit.require), "WINDOWS": windows})
    target_native = np.full((2, 5000), np.float32(0.9))
    target_native[0, 100:102] = [1.2, 1.1]
    target_encoded = ((target_native - np.float32(0.8)) / np.float32(0.2)).astype(np.float32)
    decoded = audit.fp32_native(target_encoded).astype(np.float64)
    scored = np.zeros_like(decoded, dtype=bool)
    scored[0, 100:103] = True
    scored[1, 100:102] = True
    projected = np.maximum(np.minimum(decoded, 1), 0).astype(np.float32)
    prediction_encoded = (projected - np.float32(0.8)) / np.float32(0.2)
    metrics, _ = original_score(prediction_encoded, target_encoded, scored, np.array(["A", "B"]))
    bound = audit.interval_summary(decoded, scored, np.array(["A", "B"]))
    np.testing.assert_allclose(metrics["full"]["point_MAPE"], bound["range_MAPE_lower_bound_point_weighted_percent"], atol=1e-7)
    np.testing.assert_allclose(metrics["full"]["MAPE"], bound["source_domain_equal_cell_MAPE_lower_bound_percent"], atol=1e-7)
    tests.append("lower_bound_aggregation_replays_original_source_selection_scoring")

    return dict(status="PASS", checks=tests, synthetic_cases=len(tests),
                audit_code_sha256=audit.sha(Path(audit.__file__)),
                original_native_helper_sha256=audit.sha(native_path), original_metrics_sha256=audit.sha(metrics_path),
                real_source_arrays_opened=0, real_target_arrays_opened=0,
                model_forward_calls=0, backward_calls=0, optimizer_updates=0)


if __name__ == "__main__":
    result = run()
    output = Path(__file__).with_name("HEAD_RANGE_SYNTHETIC_ACCEPTANCE.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
