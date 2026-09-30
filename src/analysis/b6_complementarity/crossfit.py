"""Deterministic battery-level inner-fold assignment for B6."""
from __future__ import annotations

import hashlib
import numpy as np


def battery_inner_groups(file_names: np.ndarray, inner_folds: int = 3, hash_seed: int = 20261001) -> np.ndarray:
    if inner_folds != 3:
        raise ValueError("B6 locks three inner folds")
    return np.asarray([int(hashlib.sha256(f"{hash_seed}|{name}".encode()).hexdigest(), 16) % inner_folds for name in file_names], dtype=np.int64)


def gate_meta_split(n: int, hash_seed: int = 20261001) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort([int(hashlib.sha256(f"{hash_seed}|{i}".encode()).hexdigest(), 16) for i in range(n)])
    meta_n = max(1, int(round(0.2 * n)))
    return order[meta_n:], order[:meta_n]
