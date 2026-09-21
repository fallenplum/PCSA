from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np


def equal_dataset_macro(values: dict[str, Iterable[float]]) -> float:
    means = [float(np.mean(list(items))) for items in values.values() if len(list(items))]
    if not means:
        raise ValueError("No dataset values")
    return float(np.mean(means))


def hierarchical_bootstrap(rows: list[dict], value_key: str, repeats: int = 10000, seed: int = 20260908) -> dict:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[str(row["dataset"])].append(float(row[value_key]))
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats, dtype=np.float64)
    for repeat in range(repeats):
        dataset_means = []
        for values in groups.values():
            array = np.asarray(values)
            dataset_means.append(float(rng.choice(array, size=len(array), replace=True).mean()))
        samples[repeat] = np.mean(dataset_means)
    return {
        "estimate": float(np.mean([np.mean(v) for v in groups.values()])),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "repeats": repeats,
        "datasets": len(groups),
    }

