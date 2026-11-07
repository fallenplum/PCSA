"""Keep certified physical-cycle holes and reject future-dependent inputs.

These primitives consume a previously authenticated physical-cycle map. They
cannot certify a map merely from a processed file's compact cycle numbers.
"""
import numpy as np


class DataContractError(RuntimeError):
    """Required raw provenance or cycle-coordinate evidence is missing."""


def physical_slot_indices(cycle_numbers, cutoff):
    """Map complete post-origin cycles 1..cutoff to raw rows without backfill.

    Zero is reserved for records excluded by an already documented origin/role
    policy. Ambiguous repeated physical cycles require source-level resolution.
    """
    numbers = np.asarray(cycle_numbers)
    if numbers.ndim != 1 or numbers.dtype.kind not in 'iu':
        raise DataContractError('EXPLICIT_INTEGER_PHYSICAL_CYCLE_MAP_REQUIRED')
    if cutoff < 1 or np.any(numbers < 0):
        raise DataContractError('INVALID_PHYSICAL_CYCLE_RANGE')
    observed = np.flatnonzero((numbers > 0) & (numbers <= cutoff))
    if len(np.unique(numbers[observed])) != len(observed):
        raise DataContractError('MULTIPLE_RAW_RECORDS_FOR_ONE_PHYSICAL_CYCLE')
    if np.any(np.diff(numbers[observed]) <= 0):
        raise DataContractError('PHYSICAL_CYCLE_ORDER_MUST_BE_AUTHENTICATED')
    indices = np.full(cutoff, -1, np.int64)
    indices[numbers[observed] - 1] = observed
    return indices


def align_prefix(physical_viq, point_mask, cycle_numbers, cutoff):
    """Select the legal raw rows before checking values or numerical transforms."""
    values, mask = np.asarray(physical_viq), np.asarray(point_mask)
    if values.shape != (len(cycle_numbers), 2, 150, 3):
        raise DataContractError('REGISTERED_VIQ_GEOMETRY_REQUIRED')
    if mask.shape != values.shape[:-1] or mask.dtype != np.bool_:
        raise DataContractError('EXPLICIT_POINT_MASK_REQUIRED')
    indices = physical_slot_indices(cycle_numbers, cutoff)
    result = np.zeros((cutoff, 2, 150, 3), dtype=np.float32)
    support = np.zeros(result.shape[:-1], dtype=np.bool_)
    present = indices >= 0
    selected_values, selected_mask = values[indices[present]], mask[indices[present]]
    if not np.isfinite(selected_values[selected_mask]).all():
        raise DataContractError('NONFINITE_LEGAL_OBSERVATION')
    result[present] = np.where(selected_mask[..., None], selected_values, 0.)
    support[present] = selected_mask
    return result, support, indices


def check_prefix_dependencies(indices, point_mask, maximum_dependency_cycle, cutoff,
                              maximum_slot_decision_dependency_cycle):
    """Include selection, filtering, imputation and time-repair dependencies.

    A value of -1 denotes unknown provenance and prevents acceptance. This
    check does not recover erased dependencies from a processed product.
    Mask and absence decisions are checked for every slot, including holes
    and rows whose entire waveform has been screened out.
    """
    indices, mask = np.asarray(indices), np.asarray(point_mask)
    dependency = np.asarray(maximum_dependency_cycle)
    decisions = np.asarray(maximum_slot_decision_dependency_cycle)
    if indices.shape != (cutoff,) or indices.dtype.kind not in 'iu':
        raise DataContractError('ONE_EXPLICIT_SOURCE_INDEX_PER_PHYSICAL_SLOT_REQUIRED')
    if mask.shape[0] != cutoff or mask.dtype != np.bool_:
        raise DataContractError('EXPLICIT_POINT_MASK_REQUIRED')
    if dependency.ndim != 1 or dependency.dtype.kind not in 'iu':
        raise DataContractError('INTEGER_SOURCE_DEPENDENCY_MAP_REQUIRED')
    if decisions.shape != (cutoff,) or decisions.dtype.kind not in 'iu':
        raise DataContractError('MASK_AND_ABSENCE_DECISION_DEPENDENCIES_REQUIRED')
    if np.any(decisions < 0) or np.any(decisions > cutoff):
        raise DataContractError('UNKNOWN_OR_FUTURE_MASK_DECISION_DEPENDENCY')
    visible = mask.reshape(cutoff, -1).any(-1)
    if np.any(indices[visible] < 0) or np.any(indices < -1):
        raise DataContractError('VISIBLE_SLOT_WITHOUT_RAW_SOURCE')
    selected = indices[indices >= 0]
    if np.any(selected >= len(dependency)):
        raise DataContractError('SOURCE_INDEX_OUTSIDE_DEPENDENCY_MAP')
    used = dependency[selected]
    if np.any(used < 0) or np.any(used > cutoff):
        raise DataContractError('UNKNOWN_OR_FUTURE_PREFIX_DEPENDENCY')


def align_capacity_observations(encoded, capacity_state, cycle_numbers, length=5000):
    """Scatter existing label values/support onto certified cycles, without fill."""
    encoded, state = np.asarray(encoded), np.asarray(capacity_state)
    if encoded.ndim != 1 or state.shape != encoded.shape or len(encoded) != len(cycle_numbers):
        raise DataContractError('LABEL_AND_RAW_COORDINATE_LENGTH_MISMATCH')
    if state.dtype.kind not in 'iu' or not np.isin(state, (0, 1, 2, 3)).all():
        raise DataContractError('ORIGINAL_CAPACITY_SUPPORT_STATES_REQUIRED')
    if not np.isfinite(encoded[state == 1]).all():
        raise DataContractError('NONFINITE_OBSERVED_CAPACITY_LABEL')
    indices = physical_slot_indices(cycle_numbers, length)
    aligned = np.zeros(length, dtype=encoded.dtype)
    support = np.zeros(length, dtype=state.dtype)
    present = indices >= 0
    support[present] = state[indices[present]]
    aligned[present] = np.where(support[present] == 1, encoded[indices[present]], 0.)
    return aligned, support


def anchor_supervision(encoded, capacity_state, cutoff):
    """Require a confirmed capacity at the declared cutoff, retaining absence."""
    if not 1 <= cutoff <= len(encoded) or len(encoded) != len(capacity_state):
        raise DataContractError('ANCHOR_COORDINATE_OUTSIDE_LABEL_AXIS')
    valid = bool(capacity_state[cutoff - 1] == 1)
    return (float(encoded[cutoff - 1]) if valid else 0.), valid
