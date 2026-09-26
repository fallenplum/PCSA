"""Read-only audit of the causal 11D Observable Degradation State.

This script only reads materialized clean fold corpora and their split labels. It
never reads trajectory labels and never writes to source data. Per-fold statistics
use split=="train" batteries only (the source-train portion of each Li LODO fold).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

STATE_NAMES = [
    "absolute_soh",
    "delta5_soh",
    "delta5_ce",
    "delta5_ee",
    "delta25_soh",
    "delta25_ce",
    "delta25_ee",
    "deltafirst_soh",
    "deltafirst_ce",
    "deltafirst_ee",
    "visible_progress",
]
STATE_GROUPS = {
    "short": [1, 2, 3],
    "medium": [4, 5, 6],
    "long": [7, 8, 9],
}


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks without requiring scipy (ties receive mean rank)."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks_sorted = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks_sorted[start:stop] = (start + 1 + stop) / 2.0
        start = stop
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx = _rankdata(x)
    ry = _rankdata(y)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return pearson, spearman


def _state_for_fold(data: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split = data["split"].astype(str)
    train_indices = np.flatnonzero(split == "train")
    mask = data["cycle_attn_mask"].astype(bool)
    raw = np.concatenate(
        [data["soh_input"][..., None], data["cycle_features"]], axis=-1
    ).astype(np.float64)
    train_valid = raw[train_indices][mask[train_indices]]
    mean = train_valid.mean(axis=0)
    std = train_valid.std(axis=0)
    std[std < 1e-6] = 1.0
    physical = (raw - mean) / std
    physical = np.clip(physical, -5.0, 5.0)
    physical[~mask] = 0.0
    rows: list[np.ndarray] = []
    for idx in train_indices:
        values = physical[idx]
        valid = mask[idx]
        count = max(1, int(valid.sum()))
        positions = np.flatnonzero(valid)
        previous5 = np.maximum(positions - 5, 0)
        previous25 = np.maximum(positions - 25, 0)
        first = values[0]
        short = np.clip(values[positions] - values[previous5], -5.0, 5.0)
        medium = np.clip(values[positions] - values[previous25], -5.0, 5.0)
        long = np.clip(values[positions] - first, -5.0, 5.0)
        progress = (np.arange(1, len(positions) + 1, dtype=np.float64) / count)[:, None]
        state = np.concatenate(
            [values[positions, :1], short, medium, long, progress], axis=1
        )
        rows.append(state)
    if not rows:
        raise RuntimeError("No source-train batteries found in fold")
    return np.concatenate(rows, axis=0), train_indices, mean


def _duplication_rows(fold: str, state: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    # The rows are concatenated battery sequences; early-lag proportions are
    # computed directly from a reconstructed position-aware state below. This
    # summary is filled by the caller, which retains the exact per-battery rows.
    return rows


def _state_rows_with_positions(data: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split = data["split"].astype(str)
    train_indices = np.flatnonzero(split == "train")
    mask = data["cycle_attn_mask"].astype(bool)
    raw = np.concatenate([data["soh_input"][..., None], data["cycle_features"]], axis=-1).astype(np.float64)
    train_valid = raw[train_indices][mask[train_indices]]
    mean = train_valid.mean(axis=0)
    std = train_valid.std(axis=0)
    std[std < 1e-6] = 1.0
    physical = np.clip((raw - mean) / std, -5.0, 5.0)
    physical[~mask] = 0.0
    all_states: list[np.ndarray] = []
    all_positions: list[np.ndarray] = []
    for idx in train_indices:
        values = physical[idx]
        positions = np.flatnonzero(mask[idx])
        count = max(1, len(positions))
        previous5 = np.maximum(positions - 5, 0)
        previous25 = np.maximum(positions - 25, 0)
        first = values[0]
        short = np.clip(values[positions] - values[previous5], -5.0, 5.0)
        medium = np.clip(values[positions] - values[previous25], -5.0, 5.0)
        long = np.clip(values[positions] - first, -5.0, 5.0)
        progress = (np.arange(1, len(positions) + 1, dtype=np.float64) / count)[:, None]
        state = np.concatenate([values[positions, :1], short, medium, long, progress], axis=1)
        all_states.append(state)
        all_positions.append(positions)
    return np.concatenate(all_states, axis=0), np.concatenate(all_positions, axis=0), train_indices


def _duplication_summary(state: np.ndarray, positions: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    short = state[:, 1:4]
    medium = state[:, 4:7]
    long = state[:, 7:10]
    first = long
    for label, lhs, rhs, selector in [
        ("delta5_equals_deltafirst", short, first, positions < 5),
        ("delta25_equals_deltafirst", medium, first, positions < 25),
    ]:
        selected = selector
        exact = np.all(lhs[selected] == rhs[selected], axis=1) if selected.any() else np.asarray([], dtype=bool)
        rows.append({
            "record_type": "early_lag_duplication",
            "metric": label,
            "dimension": "SOH_CE_EE",
            "n_rows": int(selected.sum()),
            "n_exact": int(exact.sum()),
            "proportion_exact": float(exact.mean()) if len(exact) else float("nan"),
        })
    groups = [("short", short), ("medium", medium), ("long", long)]
    for i, (name_a, values_a) in enumerate(groups):
        for name_b, values_b in groups[i + 1 :]:
            exact = np.all(values_a == values_b, axis=1)
            corr = [_corr(values_a[:, j], values_b[:, j]) for j in range(3)]
            for j, ((pearson, spearman), dim) in enumerate(zip(corr, ["soh", "ce", "ee"])):
                rows.append({
                    "record_type": "all_valid_group_comparison",
                    "metric": f"{name_a}_vs_{name_b}_exact_or_corr",
                    "dimension": dim,
                    "n_rows": int(len(values_a)),
                    "n_exact": int(exact.sum()),
                    "proportion_exact": float(exact.mean()),
                    "pearson": pearson,
                    "spearman": spearman,
                })
    return rows


def audit_fold(path: Path, output: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    fold = path.stem
    data = np.load(path, allow_pickle=False)
    state, positions, train_indices = _state_rows_with_positions(data)
    stats: list[dict[str, object]] = []
    for idx, name in enumerate(STATE_NAMES):
        values = state[:, idx]
        stats.append({
            "fold": fold,
            "record_type": "state_stats",
            "state_index": idx,
            "state_name": name,
            "n_rows": int(len(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
            "near_zero_variance": bool(np.var(values) <= 1e-8),
        })
    corr_rows: list[dict[str, object]] = []
    for i in range(state.shape[1]):
        for j in range(i + 1, state.shape[1]):
            pearson, spearman = _corr(state[:, i], state[:, j])
            corr_rows.append({
                "fold": fold,
                "state_i": i,
                "state_i_name": STATE_NAMES[i],
                "state_j": j,
                "state_j_name": STATE_NAMES[j],
                "n_rows": int(len(state)),
                "pearson": pearson,
                "spearman": spearman,
                "high_correlation_flag": bool(np.isfinite(pearson) and abs(pearson) >= 0.95),
            })
    centered = state - state.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    threshold = singular_values[0] * 1e-8 if len(singular_values) else 0.0
    effective_rank = int(np.sum(singular_values > threshold))
    positive = singular_values[singular_values > threshold]
    condition = float(positive[0] / positive[-1]) if len(positive) else float("inf")
    rank_rows = [{
        "fold": fold,
        "record_type": "rank_summary",
        "n_source_train_batteries": int(len(train_indices)),
        "n_valid_state_rows": int(len(state)),
        "effective_rank_threshold": threshold,
        "effective_rank": effective_rank,
        "condition_number": condition,
        "singular_values": json.dumps([float(x) for x in singular_values]),
        "near_zero_variance_dimensions": json.dumps([STATE_NAMES[i] for i in range(state.shape[1]) if np.var(state[:, i]) <= 1e-8]),
        "high_correlation_pairs": json.dumps([
            f"{STATE_NAMES[r['state_i']]}~{STATE_NAMES[r['state_j']]}"
            for r in corr_rows if r["high_correlation_flag"]
        ]),
    }]
    dup_rows = _duplication_summary(state, positions)
    for row in dup_rows:
        row["fold"] = fold
    stats_df = pd.DataFrame(stats)
    corr_df = pd.DataFrame(corr_rows)
    rank_df = pd.DataFrame(rank_rows + dup_rows)
    return stats_df, corr_df, rank_df, dup_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="cache/fold_corpora")
    parser.add_argument("--output-dir", default="results/ods_audit_v1")
    parser.add_argument("--folds", nargs="*", default=None)
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(cache_dir.glob("*.npz"))
    if args.folds:
        wanted = set(args.folds)
        paths = [p for p in paths if p.stem in wanted]
    if len(paths) != 10:
        raise RuntimeError(f"Expected 10 Li LODO fold corpora, found {len(paths)}: {[p.stem for p in paths]}")
    all_stats: list[pd.DataFrame] = []
    all_corr: list[pd.DataFrame] = []
    all_rank: list[pd.DataFrame] = []
    for path in paths:
        stats, corr, rank, _ = audit_fold(path, output)
        all_stats.append(stats)
        all_corr.append(corr)
        all_rank.append(rank)
        print(f"audited {path.stem}: stats={len(stats)} correlations={len(corr)}", flush=True)
    pd.concat(all_stats, ignore_index=True).to_csv(output / "per_fold_state_stats.csv", index=False)
    pd.concat(all_corr, ignore_index=True).to_csv(output / "state_pairwise_correlation.csv", index=False)
    pd.concat(all_rank, ignore_index=True).to_csv(output / "state_rank_summary.csv", index=False)
    metadata = {
        "protocol": "PCSA_CORE_MECHANISM_ODS_AUDIT_V1",
        "source": "cache/fold_corpora/*.npz",
        "source_train_only": True,
        "trajectory_labels_read": False,
        "folds": [p.stem for p in paths],
        "state_names": STATE_NAMES,
        "clamp_rule": "previous index max(t-lag, 0)",
    }
    (output / "audit_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
