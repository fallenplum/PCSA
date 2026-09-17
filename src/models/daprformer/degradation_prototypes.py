from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans


DESCRIPTOR_NAMES = (
    "discharge_capacity_rel_slope",
    "discharge_capacity_rel_delta",
    "charge_capacity_rel_slope",
    "coulombic_efficiency_median",
    "coulombic_efficiency_rel_slope",
    "charge_duration_rel_slope",
    "discharge_duration_rel_slope",
    "c_rate_proxy_median",
    "voltage_mean_rel_slope",
    "voltage_range_rel_slope",
)


@dataclass(frozen=True)
class DegradationPrototypeFit:
    names: tuple[str, ...]
    raw_descriptors: np.ndarray
    standardized_descriptors: np.ndarray
    impute_values: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    prototypes: np.ndarray
    assignments: np.ndarray
    distances: np.ndarray


def _finite_values(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    selected = values[valid & np.isfinite(values)]
    return selected.astype(np.float64, copy=False)


def _relative_slope(values: np.ndarray) -> float:
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return float("nan")
    indices = np.flatnonzero(valid).astype(np.float64)
    observed = values[valid].astype(np.float64)
    denominator = max(abs(float(observed[0])), 1e-8)
    return float(np.polyfit(indices, observed / denominator, 1)[0])


def _relative_delta(values: np.ndarray) -> float:
    observed = values[np.isfinite(values)].astype(np.float64)
    if observed.size < 2:
        return float("nan")
    return float((observed[-1] - observed[0]) / max(abs(float(observed[0])), 1e-8))


def extract_early_degradation_descriptors(
    x: np.ndarray,
    mask: np.ndarray,
    channels: list[str],
) -> np.ndarray:
    """Extract source-agnostic relative degradation summaries from observed early cycles."""
    required = {
        "voltage_in_V",
        "current_in_A",
        "charge_capacity_in_Ah",
        "discharge_capacity_in_Ah",
        "time_in_s",
    }
    missing = sorted(required - set(channels))
    if missing:
        raise ValueError(f"Missing channels required for degradation prototypes: {missing}")
    channel_index = {name: channels.index(name) for name in required}
    samples, cycles = x.shape[:2]
    descriptors = np.full((samples, len(DESCRIPTOR_NAMES)), np.nan, dtype=np.float64)

    for sample in range(samples):
        charge_capacity = np.full(cycles, np.nan)
        discharge_capacity = np.full(cycles, np.nan)
        charge_duration = np.full(cycles, np.nan)
        discharge_duration = np.full(cycles, np.nan)
        c_rate_proxy = np.full(cycles, np.nan)
        voltage_mean = np.full(cycles, np.nan)
        voltage_range = np.full(cycles, np.nan)

        for cycle in range(cycles):
            def observed(name: str) -> np.ndarray:
                index = channel_index[name]
                return _finite_values(x[sample, cycle, :, index], mask[sample, cycle, :, index] > 0.5)

            voltage = observed("voltage_in_V")
            current = observed("current_in_A")
            time_values = observed("time_in_s")
            charge = observed("charge_capacity_in_Ah")
            discharge = observed("discharge_capacity_in_Ah")
            if charge.size:
                charge_capacity[cycle] = float(np.max(charge))
            if discharge.size:
                discharge_capacity[cycle] = float(np.max(discharge))
            if voltage.size:
                voltage_mean[cycle] = float(np.mean(voltage))
                voltage_range[cycle] = float(np.max(voltage) - np.min(voltage))
            if current.size and time_values.size == current.size:
                threshold = max(1e-6, 0.05 * float(np.max(np.abs(current))))
                positive = current > threshold
                negative = current < -threshold
                if positive.sum() >= 2:
                    charge_duration[cycle] = float(np.max(time_values[positive]) - np.min(time_values[positive]))
                if negative.sum() >= 2:
                    discharge_duration[cycle] = float(np.max(time_values[negative]) - np.min(time_values[negative]))
                capacity_scale = np.nanmax([charge_capacity[cycle], discharge_capacity[cycle]])
                if np.isfinite(capacity_scale) and capacity_scale > 1e-8:
                    active = np.abs(current) > threshold
                    c_rate_proxy[cycle] = float(np.median(np.abs(current[active])) / capacity_scale)

        efficiency = discharge_capacity / np.where(np.abs(charge_capacity) > 1e-8, charge_capacity, np.nan)
        descriptors[sample] = np.asarray(
            [
                _relative_slope(discharge_capacity),
                _relative_delta(discharge_capacity),
                _relative_slope(charge_capacity),
                float(np.nanmedian(efficiency)) if np.isfinite(efficiency).any() else float("nan"),
                _relative_slope(efficiency),
                _relative_slope(charge_duration),
                _relative_slope(discharge_duration),
                float(np.nanmedian(c_rate_proxy)) if np.isfinite(c_rate_proxy).any() else float("nan"),
                _relative_slope(voltage_mean),
                _relative_slope(voltage_range),
            ],
            dtype=np.float64,
        )
    return descriptors


def fit_degradation_prototypes(
    raw_descriptors: np.ndarray,
    fit_indices: np.ndarray,
    num_prototypes: int,
    seed: int,
) -> DegradationPrototypeFit:
    """Fit robust scaling and K-means prototypes using source fit cells only."""
    fit_raw = raw_descriptors[fit_indices]
    impute_values = np.nanmedian(fit_raw, axis=0)
    impute_values = np.where(np.isfinite(impute_values), impute_values, 0.0)
    imputed = np.where(np.isfinite(raw_descriptors), raw_descriptors, impute_values)
    fit_imputed = imputed[fit_indices]
    centers = np.median(fit_imputed, axis=0)
    q25, q75 = np.percentile(fit_imputed, [25, 75], axis=0)
    scales = (q75 - q25) / 1.349
    fallback = np.std(fit_imputed, axis=0)
    scales = np.where(scales > 1e-8, scales, fallback)
    scales = np.where(scales > 1e-8, scales, 1.0)
    standardized = np.clip((imputed - centers) / scales, -5.0, 5.0).astype(np.float32)
    kmeans = KMeans(n_clusters=num_prototypes, n_init=20, random_state=seed)
    kmeans.fit(standardized[fit_indices])
    distances = kmeans.transform(standardized).astype(np.float32)
    assignments = np.argmin(distances, axis=1).astype(np.int64)
    return DegradationPrototypeFit(
        names=DESCRIPTOR_NAMES,
        raw_descriptors=raw_descriptors.astype(np.float32),
        standardized_descriptors=standardized,
        impute_values=impute_values.astype(np.float32),
        centers=centers.astype(np.float32),
        scales=scales.astype(np.float32),
        prototypes=kmeans.cluster_centers_.astype(np.float32),
        assignments=assignments,
        distances=distances,
    )
