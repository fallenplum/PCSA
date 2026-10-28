"""V1.1 priority repair; the frozen V1 classifier is never modified."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from .observation import RULE_CONFIG as V1_RULE_CONFIG
from .observation import classify_record as classify_record_v1

REPAIR_REASON = "phase_or_time_measurement_incomplete"
REPAIRED_REASON = "all_zero_current_charge_discharge_capacity_without_measurement_source_priority_v1_1"
REPAIR_CONFIG = {
    "version": "OBSERVATION_SUPPORT_V1_1_PRIORITY_REPAIR",
    "selected_v1_reason": REPAIR_REASON,
    "zero_fields": ["current_in_A", "charge_capacity_in_Ah", "discharge_capacity_in_Ah"],
    "zero_rule": "all_three_present_nonempty_1D_equal_length_all_finite_exact_zero",
    "independent_measurement_source_required_absent": True,
    "permitted_state_change": "uncertain_to_invalid_only",
    "all_other_v1_classifications_unchanged": True,
    "model_predictions_or_scores_used": False,
}


def classify_record_v1_1(record, nominal_Ah, dod, *, config=None):
    """Recognise a definite zero placeholder before incomplete V/time priority.

    Missing, nonfinite, unequal or nonzero I/Qc/Qd does not receive this repair.
    There is no health-value, dataset, identity or prediction-dependent rule.
    """
    result = classify_record_v1(record, nominal_Ah, dod, config=config)
    if result["reason"] != REPAIR_REASON:
        return result
    if V1_RULE_CONFIG["independent_capacity_source_registry"]:
        raise RuntimeError("PRIORITY_REPAIR_REQUIRES_FROZEN_ABSENT_INDEPENDENT_SOURCE_REGISTRY")
    if not isinstance(record, Mapping):
        return result
    try:
        arrays = [np.asarray(record[key], dtype=np.float64) for key in REPAIR_CONFIG["zero_fields"]]
    except (KeyError, TypeError, ValueError, OverflowError):
        return result
    if (any(a.ndim != 1 or not len(a) for a in arrays)
            or len({len(a) for a in arrays}) != 1
            or not all(np.isfinite(a).all() and (a == 0).all() for a in arrays)):
        return result
    result = dict(result)
    result.update(capacity_observation_state="invalid", capacity_state=2, reason=REPAIRED_REASON)
    return result


classify_record_v2 = classify_record_v1_1
