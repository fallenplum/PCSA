"""Run the four-fold B2 latent-regime screening audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.latent_regime.cluster_audit import (  # noqa: E402
    CLUSTER_K_VALUES,
    cluster_rows,
    fit_clusters,
)
from src.analysis.latent_regime.cross_dataset_knn import (  # noqa: E402
    K_VALUES,
    RANDOM_REPEATS,
    anchored_mape,
    global_mean_prediction,
    nearest_indices,
    pairwise_query_geometry,
    random_cross_dataset_indices,
    retrieval_row,
    train_cross_dataset_tau,
    weighted_trajectory,
)
from src.analysis.latent_regime.extract_embeddings import (  # noqa: E402
    P1_FOLDS,
    FoldData,
    extract_fold,
)
from src.analysis.latent_regime.trajectory_geometry import (  # noqa: E402
    interpolate_normalized,
    spearman,
    trajectory_l1,
    trajectory_l2,
)


GATE_K = 5
RANDOM_SEED = 20260930


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean: dict[str, Any] = {}
            for key in fields:
                value = row.get(key, "")
                if isinstance(value, (np.floating, np.integer)):
                    value = value.item()
                if isinstance(value, float) and not math.isfinite(value):
                    value = ""
                clean[key] = value
            writer.writerow(clean)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def dataset_macro(rows: Iterable[dict[str, Any]], value_key: str) -> float:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        value = row.get(value_key)
        if value is None or not np.isfinite(float(value)):
            continue
        grouped.setdefault(str(row["query_dataset"]), []).append(float(value))
    if not grouped:
        return float("nan")
    return float(np.mean([np.mean(values) for values in grouped.values()]))


def validation_positions(fd: FoldData) -> np.ndarray:
    return np.flatnonzero(fd.val_mask)


def run_geometry(fd: FoldData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    val_positions = validation_positions(fd)
    train_positions = np.flatnonzero(fd.train_mask)
    for representation, values in fd.representations.items():
        all_emb: list[float] = []
        all_future: list[float] = []
        all_future_l2: list[float] = []
        within_emb: list[float] = []
        within_future: list[float] = []
        within_future_l2: list[float] = []
        cross_emb: list[float] = []
        cross_future: list[float] = []
        cross_future_l2: list[float] = []
        for query_local in val_positions:
            geometry = pairwise_query_geometry(
                values[query_local],
                values[train_positions],
                fd.future_trajectories[query_local],
                fd.future_trajectories[train_positions],
                fd.dataset[train_positions],
                str(fd.dataset[query_local]),
            )
            all_emb.extend(geometry["embedding_distance"].tolist())
            all_future.extend(geometry["future_distance"].tolist())
            all_future_l2.extend(geometry["future_l2_distance"].tolist())
            within = geometry["within"]
            cross = geometry["cross"]
            within_emb.extend(geometry["embedding_distance"][within].tolist())
            within_future.extend(geometry["future_distance"][within].tolist())
            within_future_l2.extend(geometry["future_l2_distance"][within].tolist())
            cross_emb.extend(geometry["embedding_distance"][cross].tolist())
            cross_future.extend(geometry["future_distance"][cross].tolist())
            cross_future_l2.extend(geometry["future_l2_distance"][cross].tolist())
        for pair_type, emb, future in (
            ("ALL-PAIR", all_emb, all_future),
            ("WITHIN-DATASET", within_emb, within_future),
            ("CROSS-DATASET", cross_emb, cross_future),
        ):
            l2 = {
                "ALL-PAIR": all_future_l2,
                "WITHIN-DATASET": within_future_l2,
                "CROSS-DATASET": cross_future_l2,
            }[pair_type]
            rows.append(
                {
                    "fold": fd.fold,
                    "representation": representation,
                    "pair_type": pair_type,
                    "pair_count": len(emb),
                    "spearman_rho": spearman(emb, future),
                    "embedding_distance_mean": float(np.mean(emb)) if emb else float("nan"),
                    "future_l1_distance_mean": float(np.mean(future)) if future else float("nan"),
                    "future_l2_distance_mean": float(np.mean(l2)) if l2 else float("nan"),
                }
            )
    return rows


def run_retrieval_and_knn(
    fd: FoldData,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    retrieval_detail: list[dict[str, Any]] = []
    knn_detail: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    train_positions = np.flatnonzero(fd.train_mask)
    val_positions = validation_positions(fd)
    for representation, values in fd.representations.items():
        train_embedding = values[train_positions]
        val_embedding = values[val_positions]
        train_dataset = fd.dataset[train_positions]
        train_future = fd.future_trajectories[train_positions]
        tau = train_cross_dataset_tau(train_embedding, train_dataset)
        global_prediction = global_mean_prediction(train_future)
        for k in K_VALUES:
            stable_offset = sum((index + 1) * ord(char) for index, char in enumerate(f"{fd.fold}:{representation}:{k}"))
            rng = np.random.default_rng(RANDOM_SEED + stable_offset)
            for val_offset, query_local in enumerate(val_positions):
                query_dataset = str(fd.dataset[query_local])
                neighbor, distance = nearest_indices(
                    val_embedding[val_offset],
                    train_embedding,
                    train_dataset,
                    query_dataset,
                    k,
                )
                random_distances: list[float] = []
                for _ in range(RANDOM_REPEATS):
                    random_neighbor = random_cross_dataset_indices(train_dataset, query_dataset, k, rng)
                    random_distances.append(
                        float(np.mean(trajectory_l1(fd.future_trajectories[query_local], train_future[random_neighbor])[0]))
                    )
                row = retrieval_row(
                    fold=fd.fold,
                    representation=representation,
                    query_local=int(query_local),
                    query_row=int(fd.source_rows[query_local]),
                    query_dataset=query_dataset,
                    k=k,
                    neighbor_indices=neighbor,
                    neighbor_distances=distance,
                    train_future=train_future,
                    query_future=fd.future_trajectories[query_local],
                    random_distances=np.asarray(random_distances),
                )
                row["random_future_distance_std"] = float(np.std(random_distances))
                retrieval_detail.append(row)

                query_future_soh = fd.future_soh[query_local]
                query_anchor = float(fd.anchors[query_local])
                predicted = weighted_trajectory(neighbor, distance, train_future, tau)
                random_neighbor = random_cross_dataset_indices(train_dataset, query_dataset, k, rng)
                random_prediction = np.mean(train_future[random_neighbor], axis=0)
                knn_detail.append(
                    {
                        "audit": "C",
                        "fold": fd.fold,
                        "representation": representation,
                        "query_local_index": int(query_local),
                        "query_row_index": int(fd.source_rows[query_local]),
                        "query_dataset": query_dataset,
                        "k": int(k),
                        "tau": tau,
                        "knn_mape_percent": anchored_mape(predicted, query_future_soh, query_anchor),
                        "global_mean_mape_percent": anchored_mape(global_prediction, query_future_soh, query_anchor),
                        "random_knn_mape_percent": anchored_mape(random_prediction, query_future_soh, query_anchor),
                        "b0_parametric_mape_percent": float(fd.b0_val_mape[query_local]),
                    }
                )
        for k in K_VALUES:
            retrieval_rows = [
                row
                for row in retrieval_detail
                if row["fold"] == fd.fold and row["representation"] == representation and row["k"] == k
            ]
            knn_rows = [
                row
                for row in knn_detail
                if row["fold"] == fd.fold and row["representation"] == representation and row["k"] == k
            ]
            summary[f"{representation}_retrieval_k{k}"] = {
                "mean_nn_future_distance": float(np.mean([row["nn_future_distance"] for row in retrieval_rows])),
                "mean_random_future_distance": float(np.mean([row["random_future_distance"] for row in retrieval_rows])),
                "mean_improvement": float(np.mean([row["retrieval_improvement"] for row in retrieval_rows])),
                "positive_query_fraction": float(np.mean([row["retrieval_improvement"] > 0 for row in retrieval_rows])),
            }
            summary[f"{representation}_knn_k{k}"] = {
                "knn_dataset_macro_mape": dataset_macro(knn_rows, "knn_mape_percent"),
                "global_dataset_macro_mape": dataset_macro(knn_rows, "global_mean_mape_percent"),
                "random_dataset_macro_mape": dataset_macro(knn_rows, "random_knn_mape_percent"),
                "b0_dataset_macro_mape": dataset_macro(knn_rows, "b0_parametric_mape_percent"),
                "gain_vs_global_pp": dataset_macro(knn_rows, "global_mean_mape_percent")
                - dataset_macro(knn_rows, "knn_mape_percent"),
            }
    return retrieval_detail, knn_detail, summary


def run_support_and_hard_cases(fd: FoldData) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    val_positions = validation_positions(fd)
    train_positions = np.flatnonzero(fd.train_mask)
    for representation, values in fd.representations.items():
        train_embedding = values[train_positions]
        train_dataset = fd.dataset[train_positions]
        train_future = fd.future_trajectories[train_positions]
        for query_local in val_positions:
            query_dataset = str(fd.dataset[query_local])
            all_indices, all_distances = nearest_indices(
                values[query_local],
                train_embedding,
                train_dataset,
                query_dataset,
                10,
                allow_same_dataset=True,
            )
            cross_indices, cross_distances = nearest_indices(
                values[query_local],
                train_embedding,
                train_dataset,
                query_dataset,
                10,
                allow_same_dataset=False,
            )
            all_future = trajectory_l1(fd.future_trajectories[query_local], train_future[all_indices])[0]
            cross_future = trajectory_l1(fd.future_trajectories[query_local], train_future[cross_indices])[0]
            rows.append(
                {
                    "fold": fd.fold,
                    "representation": representation,
                    "query_local_index": int(query_local),
                    "query_row_index": int(fd.source_rows[query_local]),
                    "query_dataset": query_dataset,
                    "b0_mape_percent": float(fd.b0_val_mape[query_local]),
                    "distinct_datasets_top10": int(np.unique(train_dataset[all_indices]).size),
                    "cross_dataset_neighbor_fraction_top10": float(np.mean(train_dataset[all_indices] != query_dataset)),
                    "mean_embedding_distance_top10": float(np.mean(all_distances)),
                    "nearest_embedding_distance": float(np.min(all_distances)),
                    "mean_future_distance_top10": float(np.mean(all_future)),
                    "mean_cross_dataset_future_distance_top10": float(np.mean(cross_future)),
                    "nearest_cross_dataset_future_distance": float(np.min(cross_future)),
                    "cross_dataset_neighbor_datasets": ",".join(sorted(np.unique(train_dataset[cross_indices]).tolist())),
                }
            )
    hard_rows: list[dict[str, Any]] = []
    r2_rows = [row for row in rows if row["representation"] == "R2"]
    ordered = sorted(r2_rows, key=lambda row: row["b0_mape_percent"])
    count = max(1, int(math.ceil(len(ordered) * 0.10)))
    easy_keys = {(row["query_local_index"]): "bottom_10_percent" for row in ordered[:count]}
    hard_keys = {(row["query_local_index"]): "top_10_percent" for row in ordered[-count:]}
    for row in r2_rows:
        group = hard_keys.get(row["query_local_index"], easy_keys.get(row["query_local_index"], "middle_80_percent"))
        hard_rows.append({**row, "hard_case_group": group, "cluster_size": "not_used_in_hard_case_gate"})
    return rows, hard_rows


def make_plots(fd: FoldData, output: Path, geometry_rows: list[dict[str, Any]], support_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    output.mkdir(parents=True, exist_ok=True)
    train_positions = np.flatnonzero(fd.train_mask)
    val_positions = validation_positions(fd)
    r2 = fd.representations["R2"]
    pca = PCA(n_components=2, random_state=RANDOM_SEED).fit(r2[train_positions])
    train_2d = pca.transform(r2[train_positions])
    val_2d = pca.transform(r2[val_positions])
    cluster_model = fit_clusters(r2[train_positions], 4)
    labels = cluster_model.labels_
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(train_2d[:, 0], train_2d[:, 1], c=labels, s=14, alpha=0.55, cmap="tab10", label="source train")
    ax.scatter(val_2d[:, 0], val_2d[:, 1], c=cluster_model.predict(r2[val_positions]), s=34, marker="x", cmap="tab10", label="source val")
    ax.set_title(f"{fd.fold} R2 PCA; train-fitted KMeans K=4")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.legend()
    fig.colorbar(scatter, ax=ax, label="cluster")
    fig.tight_layout()
    fig.savefig(output / "pca_r2_clusters.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster in range(4):
        members = labels == cluster
        if not np.any(members):
            continue
        mean = np.mean(fd.future_trajectories[train_positions][members], axis=0)
        std = np.std(fd.future_trajectories[train_positions][members], axis=0)
        x = np.linspace(0.0, 1.0, mean.size)
        ax.plot(x, mean, label=f"cluster {cluster} (n={int(members.sum())})")
        ax.fill_between(x, mean - std, mean + std, alpha=0.15)
    ax.set_title(f"{fd.fold} R2 cluster future residuals")
    ax.set_xlabel("normalized future life")
    ax.set_ylabel("normalized SOH residual")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "cluster_future_residuals.png", dpi=140)
    plt.close(fig)

    cross = [row for row in geometry_rows if row["representation"] == "R2" and row["pair_type"] == "CROSS-DATASET"]
    if cross:
        # Reconstruct a deterministic sample of pairs for the audit scatter.
        emb_values: list[float] = []
        future_values: list[float] = []
        train_emb = r2[train_positions]
        train_future = fd.future_trajectories[train_positions]
        for query_local in val_positions:
            geom = pairwise_query_geometry(
                r2[query_local],
                train_emb,
                fd.future_trajectories[query_local],
                train_future,
                fd.dataset[train_positions],
                str(fd.dataset[query_local]),
            )
            mask = geom["cross"]
            emb_values.extend(geom["embedding_distance"][mask].tolist())
            future_values.extend(geom["future_distance"][mask].tolist())
        rng = np.random.default_rng(RANDOM_SEED)
        keep = np.arange(len(emb_values))
        if len(keep) > 12000:
            keep = rng.choice(keep, size=12000, replace=False)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(np.asarray(emb_values)[keep], np.asarray(future_values)[keep], s=4, alpha=0.25)
        ax.set_title(f"{fd.fold} R2 cross-dataset embedding vs future distance")
        ax.set_xlabel("cosine embedding distance")
        ax.set_ylabel("future residual L1 distance")
        fig.tight_layout()
        fig.savefig(output / "embedding_vs_future_distance.png", dpi=140)
        plt.close(fig)

    train_emb = r2[train_positions]
    train_ds = fd.dataset[train_positions]
    train_future = fd.future_trajectories[train_positions]
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for axis, query_local in zip(axes, val_positions[:3]):
        query_dataset = str(fd.dataset[query_local])
        indices, distances = nearest_indices(r2[query_local], train_emb, train_ds, query_dataset, 3)
        actual = fd.future_soh[query_local] - fd.anchors[query_local]
        x_actual = np.linspace(0.0, 1.0, actual.size)
        axis.plot(x_actual, actual, color="black", linewidth=2, label="query GT")
        for rank, train_index in enumerate(indices):
            axis.plot(np.linspace(0.0, 1.0, 64), train_future[train_index], alpha=0.7, label=f"NN{rank+1}: {train_ds[train_index]}")
        prediction = weighted_trajectory(indices, distances, train_future, train_cross_dataset_tau(train_emb, train_ds))
        axis.plot(np.linspace(0.0, 1.0, 64), prediction, color="red", linestyle="--", label="weighted kNN")
        axis.set_ylabel(f"q{int(query_local)}")
        axis.legend(fontsize=7, ncol=2)
    axes[-1].set_xlabel("normalized future life")
    fig.suptitle(f"{fd.fold} R2 nearest cross-dataset future trajectories")
    fig.tight_layout()
    fig.savefig(output / "nearest_neighbor_future_trajectories.png", dpi=140)
    plt.close(fig)

    support = [row for row in support_rows if row["representation"] == "R2"]
    if support:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(
            [row["nearest_cross_dataset_future_distance"] for row in support],
            [row["b0_mape_percent"] for row in support],
            s=18,
            alpha=0.7,
        )
        ax.set_title(f"{fd.fold} B0 validation error vs cross-dataset support distance")
        ax.set_xlabel("nearest cross-dataset future distance")
        ax.set_ylabel("B0 K=100 per-battery MAPE (%)")
        fig.tight_layout()
        fig.savefig(output / "b0_error_vs_support_distance.png", dpi=140)
        plt.close(fig)


def battery_embedding_rows(fd: FoldData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for local, row_index in enumerate(fd.source_rows):
        row: dict[str, Any] = {
            "fold": fd.fold,
            "row_index": int(row_index),
            "split": "train" if fd.train_mask[local] else "val",
            "dataset": str(fd.dataset[local]),
            "battery_id": str(fd.battery_id[local]),
        }
        for representation, values in fd.representations.items():
            for dimension, value in enumerate(values[local]):
                row[f"{representation}_{dimension:03d}"] = float(value)
        rows.append(row)
    return rows


def battery_descriptor_rows(fd: FoldData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for local, descriptor in enumerate(fd.descriptors):
        rows.append(
            {
                "fold": fd.fold,
                "row_index": int(fd.source_rows[local]),
                "split": "train" if fd.train_mask[local] else "val",
                "dataset": str(fd.dataset[local]),
                "battery_id": str(fd.battery_id[local]),
                **descriptor,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", type=Path, default=ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts/no_lora/seed42")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "results/rde_b1_dev/B0")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/latent_regime_p1")
    parser.add_argument("--p0-json", type=Path, default=ROOT / "audit/LATENT_REGIME_P0.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    p0 = json.loads(args.p0_json.read_text(encoding="utf-8"))
    if p0.get("status") != "PASS":
        raise RuntimeError("P0 is not PASS; P1 is locked out")
    args.output_root.mkdir(parents=True, exist_ok=True)

    all_embeddings: list[dict[str, Any]] = []
    all_descriptors: list[dict[str, Any]] = []
    all_geometry: list[dict[str, Any]] = []
    all_retrieval: list[dict[str, Any]] = []
    all_knn: list[dict[str, Any]] = []
    all_composition: list[dict[str, Any]] = []
    all_dispersion: list[dict[str, Any]] = []
    all_support: list[dict[str, Any]] = []
    all_hard: list[dict[str, Any]] = []
    fold_summaries: dict[str, Any] = {}
    for fold in P1_FOLDS:
        fold_output = args.output_root / fold
        status_path = fold_output / "FOLD_STATUS.json"
        if args.resume and status_path.is_file():
            existing = json.loads(status_path.read_text(encoding="utf-8"))
            if existing.get("status") == "COMPLETE":
                raise RuntimeError("Resume of compact P1 outputs is not supported; rerun without --resume")
        fd = extract_fold(args.feature_root.resolve(), args.checkpoint_root.resolve(), fold, device=args.device)
        geometry = run_geometry(fd)
        retrieval, knn, summary = run_retrieval_and_knn(fd)
        support, hard = run_support_and_hard_cases(fd)
        train_positions = np.flatnonzero(fd.train_mask)
        val_positions = validation_positions(fd)
        for representation in ("R1", "R2"):
            for cluster_k in CLUSTER_K_VALUES:
                composition, dispersion = cluster_rows(
                    fold=fold,
                    representation=representation,
                    k=cluster_k,
                    train_dataset=fd.dataset[train_positions],
                    train_future=fd.future_trajectories[train_positions],
                    validation_dataset=fd.dataset[val_positions],
                    validation_future=fd.future_trajectories[val_positions],
                    train_embedding=fd.representations[representation][train_positions],
                    validation_embedding=fd.representations[representation][val_positions],
                )
                all_composition.extend(composition)
                all_dispersion.extend(dispersion)
        make_plots(fd, fold_output / "plots", geometry, support)
        write_json(
            fold_output / "FOLD_STATUS.json",
            {
                "status": "COMPLETE",
                "fold": fold,
                "source_rows": int(fd.source_rows.size),
                "train_rows": int(fd.train_mask.sum()),
                "validation_rows": int(fd.val_mask.sum()),
                "outer_test_rows_sealed": int(fd.test_count),
                "feature_sha256": fd.feature_sha256,
                "checkpoint_sha256": fd.checkpoint_sha256,
                "pca": fd.pca_info,
                "summary": summary,
            },
        )
        fold_summaries[fold] = summary
        all_embeddings.extend(battery_embedding_rows(fd))
        all_descriptors.extend(battery_descriptor_rows(fd))
        all_geometry.extend(geometry)
        all_retrieval.extend(retrieval)
        all_knn.extend(knn)
        all_support.extend(support)
        all_hard.extend(hard)

    write_csv(args.output_root / "per_battery_embedding.csv", all_embeddings)
    write_csv(args.output_root / "per_battery_future_descriptors.csv", all_descriptors)
    write_csv(args.output_root / "per_fold_distance_correlations.csv", all_geometry)
    write_csv(args.output_root / "per_fold_cross_dataset_knn.csv", all_retrieval + all_knn)
    write_csv(args.output_root / "cluster_composition.csv", all_composition)
    write_csv(args.output_root / "cluster_future_dispersion.csv", all_dispersion)
    write_csv(args.output_root / "support_analysis.csv", all_support)
    write_csv(args.output_root / "hard_case_analysis.csv", all_hard)
    write_json(
        args.output_root / "P1_RUN_STATUS.json",
        {
            "protocol": "B2_LATENT_REGIME_DISCOVERABILITY_V1_P1",
            "status": "COMPLETE",
            "folds": list(P1_FOLDS),
            "seed": RANDOM_SEED,
            "K": 100,
            "trajectory_points": 64,
            "retrieval_k_values": list(K_VALUES),
            "random_retrieval_repeats": RANDOM_REPEATS,
            "cluster_k_values": list(CLUSTER_K_VALUES),
            "cluster_random_partitions": 1000,
            "gate_k": GATE_K,
            "outer_test": "sealed_not_evaluated",
            "fold_summaries": fold_summaries,
        },
    )
    print(json.dumps({"status": "COMPLETE", "folds": list(P1_FOLDS), "output": str(args.output_root)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
