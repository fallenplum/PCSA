"""Unsupervised train-only cluster diagnostics for B2."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .trajectory_geometry import trajectory_l1


CLUSTER_K_VALUES = (4, 8)
CLUSTER_SEED = 20260930
RANDOM_PARTITIONS = 1000


def fit_clusters(train_embedding: np.ndarray, k: int) -> KMeans:
    return KMeans(
        n_clusters=int(k),
        n_init=50,
        random_state=CLUSTER_SEED,
        algorithm="lloyd",
    ).fit(np.asarray(train_embedding, dtype=np.float32))


def dispersion_matrix(trajectories: np.ndarray) -> np.ndarray:
    return trajectory_l1(trajectories, trajectories)


def within_dispersion(distance_matrix: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    values: list[float] = []
    for cluster in np.unique(labels):
        members = np.flatnonzero(labels == cluster)
        if members.size < 2:
            continue
        upper = distance_matrix[np.ix_(members, members)][np.triu_indices(members.size, k=1)]
        values.extend(upper.tolist())
    return float(np.mean(values)) if values else float("nan")


def random_partition_dispersion(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    repeats: int = RANDOM_PARTITIONS,
) -> np.ndarray:
    sizes = [int(np.sum(labels == cluster)) for cluster in np.unique(labels)]
    template = np.concatenate([np.full(size, index, dtype=np.int64) for index, size in enumerate(sizes)])
    values = np.empty(repeats, dtype=np.float64)
    for repeat in range(repeats):
        shuffled = template.copy()
        rng.shuffle(shuffled)
        values[repeat] = within_dispersion(distance_matrix, shuffled)
    return values


def cluster_rows(
    *,
    fold: str,
    representation: str,
    k: int,
    train_dataset: np.ndarray,
    train_future: np.ndarray,
    validation_dataset: np.ndarray,
    validation_future: np.ndarray,
    train_embedding: np.ndarray,
    validation_embedding: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    model = fit_clusters(train_embedding, k)
    train_labels = model.labels_
    validation_labels = model.predict(np.asarray(validation_embedding, dtype=np.float32))
    distance = dispersion_matrix(train_future)
    random_values = random_partition_dispersion(
        distance,
        train_labels,
        np.random.default_rng(CLUSTER_SEED + k),
    )
    observed = within_dispersion(distance, train_labels)
    random_mean = float(np.mean(random_values))
    dataset_values = np.asarray(train_dataset).astype(str)
    composition: list[dict[str, Any]] = []
    dispersion: list[dict[str, Any]] = []
    for cluster in range(k):
        train_members = np.flatnonzero(train_labels == cluster)
        val_members = np.flatnonzero(validation_labels == cluster)
        counts: dict[str, int] = {}
        for value in dataset_values[train_members]:
            counts[value] = counts.get(value, 0) + 1
        probability = np.asarray(list(counts.values()), dtype=np.float64)
        probability /= max(probability.sum(), 1.0)
        entropy = float(-np.sum(probability * np.log2(np.maximum(probability, 1e-12)))) if probability.size else 0.0
        composition.append(
            {
                "fold": fold,
                "representation": representation,
                "cluster_k": k,
                "cluster": cluster,
                "train_count": int(train_members.size),
                "validation_count": int(val_members.size),
                "distinct_train_datasets": int(len(counts)),
                "dataset_entropy_bits": entropy,
                "nmi_train_dataset": float(normalized_mutual_info_score(dataset_values, train_labels)),
                "ari_train_dataset": float(adjusted_rand_score(dataset_values, train_labels)),
                "dataset_composition": json_composition(counts),
            }
        )
        if train_members.size:
            mean_curve = np.mean(train_future[train_members], axis=0)
            std_curve = np.std(train_future[train_members], axis=0)
            if train_members.size >= 2:
                cluster_pairwise = distance[np.ix_(train_members, train_members)]
                cluster_within = cluster_pairwise[np.triu_indices(train_members.size, k=1)]
                cluster_within_value = float(np.mean(cluster_within)) if cluster_within.size else float("nan")
            else:
                cluster_within_value = float("nan")
        else:
            mean_curve = np.full(train_future.shape[1], np.nan)
            std_curve = np.full(train_future.shape[1], np.nan)
            cluster_within_value = float("nan")
        row: dict[str, Any] = {
            "fold": fold,
            "representation": representation,
            "cluster_k": k,
            "cluster": cluster,
            "observed_within_dispersion": observed,
            "cluster_within_dispersion": cluster_within_value,
            "random_dispersion_mean": random_mean,
            "random_dispersion_std": float(np.std(random_values)),
            "dispersion_ratio": observed / max(random_mean, 1e-12),
            "random_partition_fraction_le_observed": float(np.mean(random_values <= observed)),
            "train_count": int(train_members.size),
            "validation_count": int(val_members.size),
        }
        for index, value in enumerate(mean_curve):
            row[f"mean_residual_u{index:02d}"] = float(value)
            row[f"std_residual_u{index:02d}"] = float(std_curve[index])
        dispersion.append(row)
    return composition, dispersion


def json_composition(values: dict[str, int]) -> str:
    import json

    return json.dumps(dict(sorted(values.items())), ensure_ascii=False, sort_keys=True)
