"""Cross-dataset retrieval and non-parametric trajectory diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from .trajectory_geometry import cosine_distance, interpolate_normalized, mape_percent, trajectory_l1, trajectory_l2


K_VALUES = (1, 3, 5)
RANDOM_REPEATS = 100


def cross_dataset_mask(train_dataset: np.ndarray, query_dataset: str) -> np.ndarray:
    return np.asarray(train_dataset).astype(str) != str(query_dataset)


def nearest_indices(
    query_embedding: np.ndarray,
    train_embedding: np.ndarray,
    train_dataset: np.ndarray,
    query_dataset: str,
    k: int,
    *,
    allow_same_dataset: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    distances = cosine_distance(np.asarray(query_embedding)[None, :], train_embedding)[0]
    eligible = np.ones(train_embedding.shape[0], dtype=bool)
    if not allow_same_dataset:
        eligible &= cross_dataset_mask(train_dataset, query_dataset)
    candidate = np.flatnonzero(eligible)
    order = np.lexsort((candidate, distances[candidate]))
    selected = candidate[order[: min(k, candidate.size)]]
    return selected, distances[selected]


def train_cross_dataset_tau(train_embedding: np.ndarray, train_dataset: np.ndarray) -> float:
    """Use the median of all source-train cross-dataset distances."""

    distances = cosine_distance(train_embedding, train_embedding)
    dataset = np.asarray(train_dataset).astype(str)
    eligible = np.triu(np.ones(distances.shape, dtype=bool), k=1)
    eligible &= dataset[:, None] != dataset[None, :]
    values = distances[eligible]
    if values.size == 0:
        return 1.0
    return float(max(np.median(values), 1e-8))


def weighted_trajectory(
    neighbor_indices: np.ndarray,
    neighbor_distances: np.ndarray,
    train_future: np.ndarray,
    tau: float,
) -> np.ndarray:
    distances = np.asarray(neighbor_distances, dtype=np.float64)
    logits = -distances / max(float(tau), 1e-8)
    logits -= np.max(logits)
    weights = np.exp(logits)
    weights /= np.maximum(weights.sum(), 1e-12)
    return np.sum(train_future[np.asarray(neighbor_indices)] * weights[:, None], axis=0)


def anchored_mape(
    predicted_residual: np.ndarray,
    query_future_soh: np.ndarray,
    query_anchor: float,
) -> float:
    predicted = float(query_anchor) + interpolate_normalized(predicted_residual, len(query_future_soh))
    return mape_percent(predicted, query_future_soh)


def global_mean_prediction(train_future: np.ndarray) -> np.ndarray:
    return np.mean(np.asarray(train_future, dtype=np.float64), axis=0)


def random_cross_dataset_indices(
    train_dataset: np.ndarray,
    query_dataset: str,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    eligible = np.flatnonzero(cross_dataset_mask(train_dataset, query_dataset))
    if eligible.size < k:
        raise RuntimeError(f"Only {eligible.size} cross-dataset train batteries available for k={k}")
    return np.sort(rng.choice(eligible, size=k, replace=False))


def pairwise_query_geometry(
    query_embedding: np.ndarray,
    train_embedding: np.ndarray,
    query_future: np.ndarray,
    train_future: np.ndarray,
    train_dataset: np.ndarray,
    query_dataset: str,
) -> dict[str, np.ndarray]:
    """Return all, within-dataset, and cross-dataset query-to-train pairs."""

    embedding_distance = cosine_distance(query_embedding[None, :], train_embedding)[0]
    future_distance = trajectory_l1(query_future, train_future)[0]
    future_l2_distance = trajectory_l2(query_future, train_future)[0]
    same = np.asarray(train_dataset).astype(str) == str(query_dataset)
    return {
        "embedding_distance": embedding_distance,
        "future_distance": future_distance,
        "future_l2_distance": future_l2_distance,
        "within": same,
        "cross": ~same,
    }


def retrieval_row(
    *,
    fold: str,
    representation: str,
    query_local: int,
    query_row: int,
    query_dataset: str,
    k: int,
    neighbor_indices: np.ndarray,
    neighbor_distances: np.ndarray,
    train_future: np.ndarray,
    query_future: np.ndarray,
    random_distances: np.ndarray,
) -> dict[str, Any]:
    nn_future_distance = float(np.mean(trajectory_l1(query_future, train_future[neighbor_indices])[0]))
    random_future_distance = float(np.mean(random_distances))
    return {
        "fold": fold,
        "representation": representation,
        "query_local_index": int(query_local),
        "query_row_index": int(query_row),
        "query_dataset": query_dataset,
        "k": int(k),
        "nn_future_distance": nn_future_distance,
        "random_future_distance": random_future_distance,
        "retrieval_improvement": 1.0 - nn_future_distance / max(random_future_distance, 1e-12),
        "embedding_distance_mean": float(np.mean(neighbor_distances)),
        "neighbor_indices": ",".join(str(int(value)) for value in neighbor_indices.tolist()),
    }
