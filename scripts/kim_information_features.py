"""Input-budget controls for the separately registered Kim information study.

Only synthetic acceptance is performed by this module's tests. Importing reads
no data, fits no scaler/model, and changes no legacy module globals. Callers
must supply the legacy scaler's H static vector, including zero DI values.

All arms allocate 53,458 parameters and share complete initialization with the
legacy QueryMLP. Counts below exclude first-layer weights on permanently zero
columns only; they are potential data-gradient paths, not effective capacity.
Constant masks, repeated past-category columns, and other dependencies remain.
At the zero-head initialization, upstream gradients are temporarily zero.
"""
from __future__ import annotations

import numpy as np
import torch

import kim_operation_baseline_core as core


INFORMATION_ARMS = ("HF", "HP", "HC", "HO")
PARAMETER_COUNT = 53458
NONZERO_CAPABLE_INPUT_COLUMNS = {"HF": 23, "HP": 39, "HC": 47, "HO": 123}
POTENTIAL_GRADIENT_PATH_PARAMETERS = {
    "HF": 34428, "HP": 37196, "HC": 38580, "HO": 51728,
}


def _checked_information(information: str) -> str:
    if information not in INFORMATION_ARMS:
        raise ValueError("INFORMATION_MUST_BE_HF_HP_HC_HO")
    return information


def _require_h_static_numpy(static: np.ndarray) -> None:
    value = np.asarray(static)
    if value.ndim != 2 or value.shape[1] != core.STATIC_DIM:
        raise ValueError("H_STATIC_REQUIRES_46_COLUMNS")
    if not np.isfinite(value).all() or np.any(value[:, 10:20] != 0):
        raise ValueError("H_STATIC_REQUIRES_FINITE_VALUES_AND_ZERO_DI")


def _require_h_static_torch(static: torch.Tensor) -> None:
    if static.ndim != 2 or static.shape[1] != core.STATIC_DIM:
        raise ValueError("H_STATIC_REQUIRES_46_COLUMNS")
    if not bool(torch.isfinite(static).all()) or bool((static[:, 10:20] != 0).any()):
        raise ValueError("H_STATIC_REQUIRES_FINITE_VALUES_AND_ZERO_DI")


def build_query_features(static: np.ndarray, future_plan: np.ndarray,
                         information: str) -> np.ndarray:
    """Return FP32 [batch, query20, 133] without changing caller inputs.

    HC puts the current planned category in fixed global columns 122:126;
    counts 126:130 remain the legacy cumulative *future* intervals / 20.
    No arm consumes a planned interval beyond the query being predicted.
    HO delegates exactly to the frozen legacy NumPy feature implementation.
    """
    information = _checked_information(information)
    _require_h_static_numpy(static)
    features = core.build_query_features(static, future_plan)
    if information == "HO":
        return features
    if information == "HF":
        features[:, :, 30:46] = 0.0
    features[:, :, 46:126] = 0.0
    if information in ("HF", "HP"):
        features[:, :, 126:130] = 0.0
    else:
        # The legacy feature builder already validates category shape/range.
        plan = np.asarray(future_plan, dtype=np.int64)
        features[:, :, 122:126] = np.eye(core.N_CLASSES, dtype=np.float32)[plan]
    return features


def _build_query_features_torch(static: torch.Tensor, future_plan: torch.Tensor,
                                information: str) -> torch.Tensor:
    information = _checked_information(information)
    _require_h_static_torch(static)
    plan = core._torch_feature_inputs(static, future_plan)
    ordered, counts, h = core._torch_query_parts(static, plan)
    if information == "HF":
        static = torch.cat((static[:, :30], torch.zeros_like(static[:, 30:46])), dim=-1)
    if information in ("HF", "HP"):
        ordered = torch.zeros_like(ordered)
        counts = torch.zeros_like(counts)
    elif information == "HC":
        current = torch.nn.functional.one_hot(plan, core.N_CLASSES).to(dtype=static.dtype)
        ordered = torch.cat((torch.zeros_like(ordered[:, :, :76]), current), dim=-1)
    return torch.cat((static[:, None].expand(-1, core.N_FUTURE, -1), ordered, counts, h), dim=-1)


class InformationQueryMLP(core.QueryMLP):
    """Same parameters/state keys as QueryMLP; only legal input slots differ."""

    def __init__(self, information: str) -> None:
        information = _checked_information(information)
        super().__init__()
        self.information = information

    def residuals(self, static: torch.Tensor, future_plan: torch.Tensor) -> torch.Tensor:
        _require_h_static_torch(static)
        if self.information == "HO":
            # Preserve the frozen legacy Torch operation sequence, not merely
            # a mathematically equivalent new implementation.
            return super().residuals(static, future_plan)
        features = _build_query_features_torch(static, future_plan, self.information)
        return self.head(self.hidden(features)).squeeze(-1)


def build_model(seed: int, information: str) -> InformationQueryMLP:
    """Complete same-seed state matches legacy build_model('MLP', seed)."""
    information = _checked_information(information)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return InformationQueryMLP(information)
