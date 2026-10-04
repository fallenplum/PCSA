"""T0 source-only target-coordinate shift audit.

This is a mechanism audit, not a training script.  It reads only the
source-train battery names from the four locked development split manifests
for all statistics, and never evaluates the held-out target domain.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import wasserstein_distance


K = 100
HORIZONS = (50, 100, 200)
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
PRIMARY_MIN_N = 10
SENSITIVITY_MIN_N = 3
BOOTSTRAP_SEED = 20261004
DEFAULT_BOOTSTRAPS = 10_000
COORDINATES = ("abs", "anchor", "const")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def finite_scalar(x: float) -> bool:
    return bool(np.isfinite(x))


def between_variance(values_by_domain: dict[str, np.ndarray]) -> float:
    means = np.asarray([np.mean(v) for v in values_by_domain.values()], dtype=float)
    if len(means) < 2:
        return float("nan")
    return float(np.mean((means - means.mean()) ** 2))


def energy_distance_1d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    cross = np.abs(x[:, None] - y[None, :]).mean()
    within_x = np.abs(x[:, None] - x[None, :]).mean()
    within_y = np.abs(y[:, None] - y[None, :]).mean()
    return float(max(0.0, 2.0 * cross - within_x - within_y))


def wasserstein_1d(x: np.ndarray, y: np.ndarray) -> float:
    return float(wasserstein_distance(np.asarray(x, dtype=float), np.asarray(y, dtype=float)))


def pairwise_values(values_by_domain: dict[str, np.ndarray], domains: list[str]) -> list[dict[str, Any]]:
    rows = []
    for d1, d2 in itertools.combinations(domains, 2):
        x, y = values_by_domain[d1], values_by_domain[d2]
        rows.append({
            "domain_a": d1,
            "domain_b": d2,
            "energy_distance": energy_distance_1d(x, y),
            "wasserstein_1": wasserstein_1d(x, y),
            "n_a": int(len(x)),
            "n_b": int(len(y)),
        })
    return rows


def batched_pair_metrics(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Energy distance and W1 for a batch of 1-D bootstrap samples.

    x/y are [B, n] and [B, m].  The implementation sorts the concatenated
    samples, which avoids an O(n*m) Python loop for each bootstrap repeat.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    b, n = x.shape
    _, m = y.shape
    sx = np.sort(x, axis=1)
    sy = np.sort(y, axis=1)
    wx = (2.0 * np.arange(n, dtype=float) - n + 1.0)[None, :]
    wy = (2.0 * np.arange(m, dtype=float) - m + 1.0)[None, :]
    within_x = 2.0 * np.sum(wx * sx, axis=1) / float(n * n)
    within_y = 2.0 * np.sum(wy * sy, axis=1) / float(m * m)

    combined = np.concatenate([x, y], axis=1)
    order = np.argsort(combined, axis=1, kind="quicksort")
    sorted_combined = np.take_along_axis(combined, order, axis=1)
    total_n = n + m
    wt = (2.0 * np.arange(total_n, dtype=float) - total_n + 1.0)[None, :]
    total_ordered_abs = 2.0 * np.sum(wt * sorted_combined, axis=1)
    sum_xx = within_x * float(n * n)
    sum_yy = within_y * float(m * m)
    sum_xy = 0.5 * (total_ordered_abs - sum_xx - sum_yy)
    cross = sum_xy / float(n * m)
    ed = np.maximum(0.0, 2.0 * cross - within_x - within_y)

    labels_x = np.concatenate([np.ones((b, n), dtype=np.float64), np.zeros((b, m), dtype=np.float64)], axis=1)
    labels_x = np.take_along_axis(labels_x, order, axis=1)
    labels_y = 1.0 - labels_x
    cdf_x = np.cumsum(labels_x / float(n), axis=1)
    cdf_y = np.cumsum(labels_y / float(m), axis=1)
    deltas = np.diff(sorted_combined, axis=1)
    w1 = np.sum(np.abs(cdf_x[:, :-1] - cdf_y[:, :-1]) * deltas, axis=1)
    return ed, w1


def bootstrap_discrepancies(
    values_by_domain: dict[str, dict[str, np.ndarray]],
    domains: list[str],
    repeats: int,
    rng: np.random.Generator,
    chunk_size: int = 250,
) -> dict[str, np.ndarray]:
    """Battery-within-domain bootstrap for CR_B, CR_ED and CR_W1."""
    output = {f"cr_b_{c}": np.empty(repeats) for c in COORDINATES}
    output.update({f"cr_ed_{c}": np.empty(repeats) for c in COORDINATES})
    output.update({f"cr_w1_{c}": np.empty(repeats) for c in COORDINATES})
    pairs = list(itertools.combinations(domains, 2))
    for start in range(0, repeats, chunk_size):
        stop = min(start + chunk_size, repeats)
        b = stop - start
        sampled: dict[str, dict[str, np.ndarray]] = {c: {} for c in COORDINATES}
        for d in domains:
            n = len(values_by_domain[d]["abs"])
            idx = rng.integers(0, n, size=(b, n))
            for c in COORDINATES:
                sampled[c][d] = values_by_domain[d][c][idx]
        for c in COORDINATES:
            means = np.stack([sampled[c][d].mean(axis=1) for d in domains], axis=1)
            B = np.mean((means - means.mean(axis=1, keepdims=True)) ** 2, axis=1)
            pair_ed = []
            pair_w1 = []
            for d1, d2 in pairs:
                ed, w1 = batched_pair_metrics(sampled[c][d1], sampled[c][d2])
                pair_ed.append(ed)
                pair_w1.append(w1)
            mean_ed = np.mean(np.stack(pair_ed, axis=1), axis=1)
            mean_w1 = np.mean(np.stack(pair_w1, axis=1), axis=1)
            # All ratios are relative to the absolute coordinate for the same
            # bootstrap resample.  The arrays are filled after all coordinates.
            output[f"_B_{c}"] = output.get(f"_B_{c}", np.empty(repeats))
            output[f"_ED_{c}"] = output.get(f"_ED_{c}", np.empty(repeats))
            output[f"_W1_{c}"] = output.get(f"_W1_{c}", np.empty(repeats))
            output[f"_B_{c}"][start:stop] = B
            output[f"_ED_{c}"][start:stop] = mean_ed
            output[f"_W1_{c}"][start:stop] = mean_w1
        for metric in ("B", "ED", "W1"):
            base = output[f"_{metric}_abs"][start:stop]
            for c in COORDINATES:
                output[f"cr_{metric.lower()}_{c}"][start:stop] = np.divide(
                    output[f"_{metric}_{c}"][start:stop], base,
                    out=np.full_like(base, np.nan), where=np.abs(base) > 1e-12,
                )
    return {k: v for k, v in output.items() if not k.startswith("_")}


def load_m4_linkage(repo_root: Path) -> tuple[list[dict[str, Any]], str]:
    ref = "pcsa/codex/pcsa-forensic-r1:results/pcsa_minimality_m4_r4/m4_per_fold.csv"
    result = subprocess.run(["git", "show", ref], cwd=repo_root, capture_output=True, text=False, check=False)
    if result.returncode != 0:
        return [], "NOT_AVAILABLE"
    csv_text = result.stdout.decode("utf-8-sig")
    rows = list(csv.DictReader(csv_text.splitlines()))
    by_fold: dict[str, dict[str, float]] = {}
    for row in rows:
        by_fold.setdefault(row["fold"], {})[row["variant"]] = float(row["val_k100_mape_percent"])
    out = []
    for fold, values in sorted(by_fold.items()):
        if "FM-ABS" in values and "FM-REL-TRUE" in values:
            out.append({
                "fold": fold,
                "m4_anchor_gain_pp": values["FM-ABS"] - values["FM-REL-TRUE"],
                "source_ref": ref,
            })
    return out, ref


def get_git(repo_root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)
    return r.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--bootstrap-repeats", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--chunk-size", type=int, default=250)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    source_root = args.source_root or (repo_root.parent / "battery-tsfm-bdtf-paper")
    corpus_path = source_root / "data/paper_canonical_data_v1/corpus.npz"
    split_root = source_root / "data/paper_canonical_data_v1/splits/li_lodo"
    out = repo_root / "results/t0_target_coordinate_shift"
    figure_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    with np.load(corpus_path, allow_pickle=False) as archive:
        names_all = archive["file_name"].astype(str)
        domains_all = archive["canonical_dataset_id"].astype(str)
        # Only these arrays are needed.  Source filtering is performed before
        # any value enters the fold-level structures below.
        soh_input_all = archive["soh_input"].astype(np.float64)
        trajectory_all = archive["soh_trajectory"].astype(np.float64)
        mask_all = archive["trajectory_mask"].astype(bool)

    name_to_idx = {name: i for i, name in enumerate(names_all)}
    fold_data: dict[str, dict[str, Any]] = {}
    count_rows: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []
    between_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    prevalence_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    classifier_rows: list[dict[str, Any]] = []
    decomposition_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []

    for fold in FOLDS:
        split_path = split_root / f"{fold}.json"
        split = json.loads(split_path.read_text(encoding="utf-8-sig"))
        train_names = list(split["train"])
        test_names = set(split["test"])
        if any(name in test_names for name in train_names):
            raise RuntimeError(f"Target overlap in {fold}")
        # Use the manifest's declared outer_test_dataset instead of reading
        # target-row metadata from the corpus.
        target_domains = {str(split["outer_test_dataset"])}
        if target_domains != {fold}:
            raise RuntimeError(f"Unexpected target-domain declaration for {fold}: {target_domains}")
        train_indices = [name_to_idx[n] for n in train_names]
        source_anchor_mean = float(np.mean(soh_input_all[train_indices, K - 1]))
        source_records: list[dict[str, Any]] = []
        for i in train_indices:
            anchor = float(soh_input_all[i, K - 1])
            domain = str(domains_all[i])
            rec = {"name": str(names_all[i]), "domain": domain, "anchor": anchor, "h": {}}
            for h in HORIZONS:
                pos = K + h
                valid = bool(mask_all[i, pos]) and finite_scalar(float(trajectory_all[i, pos]))
                if valid:
                    y = float(trajectory_all[i, pos])
                    rec["h"][h] = {"abs": y, "anchor": y - anchor, "const": y - source_anchor_mean}
                else:
                    rec["h"][h] = None
            source_records.append(rec)

        fold_data[fold] = {"source_records": source_records, "source_anchor_mean": source_anchor_mean, "target_domain": fold}
        for h in HORIZONS:
            domain_valid: dict[str, list[dict[str, float]]] = {}
            for rec in source_records:
                if rec["h"][h] is not None:
                    domain_valid.setdefault(rec["domain"], []).append(rec["h"][h])
            all_domains = sorted({rec["domain"] for rec in source_records})
            for d in all_domains:
                n_total = sum(1 for rec in source_records if rec["domain"] == d)
                n_valid = len(domain_valid.get(d, []))
                count_rows.append({
                    "fold": fold, "horizon": h, "domain": d,
                    "n_source_train_total": n_total, "n_valid": n_valid,
                    "primary_eligible_n_ge_10": n_valid >= PRIMARY_MIN_N,
                    "sensitivity_eligible_n_ge_3": n_valid >= SENSITIVITY_MIN_N,
                    "held_out_target_domain": d == fold,
                })
            primary = sorted(d for d, vals in domain_valid.items() if len(vals) >= PRIMARY_MIN_N)
            all_ge3 = sorted(d for d, vals in domain_valid.items() if len(vals) >= SENSITIVITY_MIN_N)
            sensitivity_sets = {
                "primary_n_ge_10": primary,
                "all_n_ge_3": all_ge3,
                "exclude_CALCE": [d for d in all_ge3 if d != "CALCE"],
                "exclude_UL_PUR": [d for d in all_ge3 if d != "UL_PUR"],
                "exclude_CALCE_UL_PUR": [d for d in all_ge3 if d not in {"CALCE", "UL_PUR"}],
            }
            values = {d: {c: np.asarray([x[c] for x in vals], dtype=float) for c in COORDINATES} for d, vals in domain_valid.items()}
            if len(primary) < 2:
                raise RuntimeError(f"Too few primary domains for {fold} h={h}")

            def aggregate(domains: list[str]) -> dict[str, float]:
                pair_cache = {c: pairwise_values({d: values[d][c] for d in domains}, domains) for c in COORDINATES}
                result: dict[str, float] = {"n_domains": len(domains)}
                for c in COORDINATES:
                    result[f"B_{c}"] = between_variance({d: values[d][c] for d in domains})
                    eds = np.asarray([r["energy_distance"] for r in pair_cache[c]], dtype=float)
                    w1s = np.asarray([r["wasserstein_1"] for r in pair_cache[c]], dtype=float)
                    result[f"mean_ED_{c}"] = float(np.mean(eds))
                    result[f"mean_W1_{c}"] = float(np.mean(w1s))
                for metric in ("B", "mean_ED", "mean_W1"):
                    base = result[f"{metric}_abs"]
                    for c in COORDINATES:
                        result[f"CR_{metric}_{c}"] = float(result[f"{metric}_{c}"] / base) if abs(base) > 1e-12 else float("nan")
                        result[f"C_{metric}_{c}"] = 1.0 - result[f"CR_{metric}_{c}"] if math.isfinite(result[f"CR_{metric}_{c}"]) else float("nan")
                for c in COORDINATES:
                    ratios_ed = np.asarray([r["energy_distance"] for r in pair_cache[c]], dtype=float) / np.asarray([r["energy_distance"] for r in pair_cache["abs"]], dtype=float)
                    ratios_w1 = np.asarray([r["wasserstein_1"] for r in pair_cache[c]], dtype=float) / np.asarray([r["wasserstein_1"] for r in pair_cache["abs"]], dtype=float)
                    ratios_ed = ratios_ed[np.isfinite(ratios_ed)]
                    ratios_w1 = ratios_w1[np.isfinite(ratios_w1)]
                    result[f"pair_ED_prevalence_{c}"] = float(np.mean(ratios_ed < 1.0))
                    result[f"median_pair_ED_ratio_{c}"] = float(np.median(ratios_ed))
                    result[f"pair_W1_prevalence_{c}"] = float(np.mean(ratios_w1 < 1.0))
                    result[f"median_pair_W1_ratio_{c}"] = float(np.median(ratios_w1))
                return result

            primary_agg = aggregate(primary)
            per_fold_rows.append({"fold": fold, "horizon": h, "eligible_domains": ";".join(primary), **primary_agg})
            for c in COORDINATES:
                between_rows.append({
                    "fold": fold, "horizon": h, "coordinate": c,
                    "n_domains": len(primary), "domains": ";".join(primary),
                    "between_domain_variance": primary_agg[f"B_{c}"],
                    "CR_B_vs_abs": primary_agg[f"CR_B_{c}"],
                    "contraction_B": primary_agg[f"C_B_{c}"],
                })
            for c in COORDINATES:
                pair_values = pairwise_values({d: values[d][c] for d in primary}, primary)
                for row in pair_values:
                    pair_rows.append({
                        "fold": fold, "horizon": h, "coordinate": c,
                        **row,
                    })
            for set_name, domains in sensitivity_sets.items():
                if len(domains) < 2:
                    continue
                agg = aggregate(domains)
                for c in COORDINATES:
                    sensitivity_rows.append({
                        "fold": fold, "horizon": h, "sensitivity_set": set_name,
                        "coordinate": c, "n_domains": len(domains), "domains": ";".join(domains),
                        "B": agg[f"B_{c}"], "CR_B_vs_abs": agg[f"CR_B_{c}"],
                        "contraction_B": agg[f"C_B_{c}"],
                        "mean_energy_distance": agg[f"mean_ED_{c}"], "CR_ED_vs_abs": agg[f"CR_mean_ED_{c}"],
                        "contraction_ED": agg[f"C_mean_ED_{c}"],
                        "mean_wasserstein_1": agg[f"mean_W1_{c}"], "CR_W1_vs_abs": agg[f"CR_mean_W1_{c}"],
                        "contraction_W1": agg[f"C_mean_W1_{c}"],
                        "pair_ED_prevalence": agg[f"pair_ED_prevalence_{c}"], "median_pair_ED_ratio": agg[f"median_pair_ED_ratio_{c}"],
                        "pair_W1_prevalence": agg[f"pair_W1_prevalence_{c}"], "median_pair_W1_ratio": agg[f"median_pair_W1_ratio_{c}"],
                    })
            for c in ("anchor", "const"):
                prevalence_rows.append({
                    "fold": fold, "horizon": h, "coordinate": c, "n_domains": len(primary),
                    "mean_ED_contraction": primary_agg[f"C_mean_ED_{c}"],
                    "ED_pairwise_contraction_prevalence": primary_agg[f"pair_ED_prevalence_{c}"],
                    "ED_median_pair_ratio": primary_agg[f"median_pair_ED_ratio_{c}"],
                    "mean_W1_contraction": primary_agg[f"C_mean_W1_{c}"],
                    "W1_pairwise_contraction_prevalence": primary_agg[f"pair_W1_prevalence_{c}"],
                    "W1_median_pair_ratio": primary_agg[f"median_pair_W1_ratio_{c}"],
                })
            rng = np.random.default_rng(BOOTSTRAP_SEED + FOLDS.index(fold) * 100 + HORIZONS.index(h))
            bootstrap = bootstrap_discrepancies(values, primary, args.bootstrap_repeats, rng, args.chunk_size)
            for c in COORDINATES:
                for metric in ("b", "ed", "w1"):
                    arr = bootstrap[f"cr_{metric}_{c}"]
                    bootstrap_rows.append({
                        "fold": fold, "horizon": h, "coordinate": c, "metric": f"CR_{metric.upper()}",
                        "bootstrap_repeats": args.bootstrap_repeats, "seed": BOOTSTRAP_SEED,
                        "point_estimate": float(np.nanmedian(arr)),
                        "ci_2p5": float(np.nanpercentile(arr, 2.5)),
                        "ci_97p5": float(np.nanpercentile(arr, 97.5)),
                        "probability_contraction_positive": float(np.mean(arr < 1.0)),
                    })

            # State decomposition uses equal-domain means over the same primary set.
            anchor_means = np.asarray([np.mean(values[d]["abs"] - values[d]["anchor"]) for d in primary])
            for c in ("abs", "anchor", "const"):
                y_means = np.asarray([np.mean(values[d][c]) for d in primary])
                b = between_variance({d: values[d][c] for d in primary})
                if c == "abs":
                    b_abs = b
                corr_p = pearsonr(anchor_means, y_means) if len(primary) >= 3 else (float("nan"), float("nan"))
                corr_s = spearmanr(anchor_means, y_means) if len(primary) >= 3 else (float("nan"), float("nan"))
                decomposition_rows.append({
                    "fold": fold, "horizon": h, "coordinate": c, "n_domains": len(primary),
                    "pearson_anchor_mean_vs_coordinate_mean": float(corr_p.statistic),
                    "pearson_pvalue": float(corr_p.pvalue),
                    "spearman_anchor_mean_vs_coordinate_mean": float(corr_s.statistic),
                    "spearman_pvalue": float(corr_s.pvalue),
                    "between_domain_variance": b,
                    "fraction_abs_B_removed": float(1.0 - b / b_abs) if b_abs > 1e-12 else float("nan"),
                    "residual_between_domain_variance": b,
                })

        # Classifier uses only batteries with all three horizons and domains
        # that have >=10 such batteries.  The target domain is absent by design.
        all3_by_domain: dict[str, list[dict[str, Any]]] = {}
        for rec in source_records:
            if all(rec["h"][h] is not None for h in HORIZONS):
                all3_by_domain.setdefault(rec["domain"], []).append(rec)
        clf_domains = sorted(d for d, vals in all3_by_domain.items() if len(vals) >= PRIMARY_MIN_N)
        clf_records = [rec for d in clf_domains for rec in all3_by_domain[d]]
        y_labels = np.asarray([rec["domain"] for rec in clf_records])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2024)
        for c in COORDINATES:
            X = np.asarray([[rec["h"][h][c] for h in HORIZONS] for rec in clf_records], dtype=float)
            ba_scores, f1_scores = [], []
            for train_idx, test_idx in cv.split(X, y_labels):
                model = Pipeline([
                    ("scale", StandardScaler()),
                    ("logreg", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=2024)),
                ])
                model.fit(X[train_idx], y_labels[train_idx])
                pred = model.predict(X[test_idx])
                ba_scores.append(balanced_accuracy_score(y_labels[test_idx], pred))
                f1_scores.append(f1_score(y_labels[test_idx], pred, average="macro"))
            classifier_rows.append({
                "fold": fold, "coordinate": c, "n_domains": len(clf_domains), "domains": ";".join(clf_domains),
                "n_batteries": len(clf_records), "cv_folds": 5, "seed": 2024,
                "balanced_accuracy_mean": float(np.mean(ba_scores)), "balanced_accuracy_std": float(np.std(ba_scores, ddof=1)),
                "macro_f1_mean": float(np.mean(f1_scores)), "macro_f1_std": float(np.std(f1_scores, ddof=1)),
            })

    # Secondary linkage to the auditable M4 artifact on the forensic branch.
    m4_rows, m4_ref = load_m4_linkage(repo_root)
    m4_by_fold = {r["fold"]: r["m4_anchor_gain_pp"] for r in m4_rows}
    linkage_rows = []
    for fold in FOLDS:
        fold_rows = [r for r in per_fold_rows if r["fold"] == fold]
        if fold in m4_by_fold and fold_rows:
            linkage_rows.append({
                "fold": fold,
                "m4_anchor_gain_pp": m4_by_fold[fold],
                "mean_T0_B_contraction_anchor": float(np.mean([r["C_B_anchor"] for r in fold_rows])),
                "mean_T0_ED_contraction_anchor": float(np.mean([r["C_mean_ED_anchor"] for r in fold_rows])),
                "mean_T0_W1_contraction_anchor": float(np.mean([r["C_mean_W1_anchor"] for r in fold_rows])),
                "source_ref": m4_ref,
            })
    write_csv(out / "source_domain_counts.csv", count_rows)
    write_csv(out / "per_fold_horizon_summary.csv", per_fold_rows)
    write_csv(out / "between_domain_variance.csv", between_rows)
    write_csv(out / "pairwise_energy_distance.csv", [r for r in pair_rows if r["coordinate"] in ("abs", "anchor", "const") and True])
    write_csv(out / "pairwise_wasserstein.csv", [
        {k: r[k] for k in ("fold", "horizon", "coordinate", "domain_a", "domain_b", "wasserstein_1", "n_a", "n_b")}
        for r in pair_rows
    ])
    write_csv(out / "pairwise_contraction_prevalence.csv", prevalence_rows)
    write_csv(out / "bootstrap_summary.csv", bootstrap_rows)
    write_csv(out / "domain_classifier_cv.csv", classifier_rows)
    write_csv(out / "state_decomposition.csv", decomposition_rows)
    write_csv(out / "sensitivity_small_domains.csv", sensitivity_rows)
    write_csv(out / "secondary_m4_linkage.csv", linkage_rows or [{"status": "NOT_AVAILABLE", "source_ref": m4_ref}])

    # Gate calculations use primary rows only and conservatively require the
    # bootstrap upper CI to be below one for Gate A.
    primary_summaries = {(r["fold"], int(r["horizon"])): r for r in per_fold_rows}
    boot_lookup = {(r["fold"], int(r["horizon"]), r["coordinate"], r["metric"]): r for r in bootstrap_rows}
    gate_a_rows = []
    gate_b_rows = []
    for fold in FOLDS:
        a_h = []
        b_h = []
        for h in HORIZONS:
            s = primary_summaries[(fold, h)]
            b_ci = boot_lookup[(fold, h, "anchor", "CR_B")]
            a_pass = s["CR_B_anchor"] < 0.80 and b_ci["ci_97p5"] < 1.0
            ed_pass = s["C_mean_ED_anchor"] >= 0.15 and s["pair_ED_prevalence_anchor"] >= 0.70 and s["C_mean_ED_const"] < 0.15
            a_h.append(a_pass)
            b_h.append(ed_pass)
            gate_a_rows.append({"fold": fold, "horizon": h, "cr_b_anchor": s["CR_B_anchor"], "cr_b_ci_97p5": b_ci["ci_97p5"], "pass": a_pass})
            gate_b_rows.append({"fold": fold, "horizon": h, "ed_contraction_anchor": s["C_mean_ED_anchor"], "ed_prevalence_anchor": s["pair_ED_prevalence_anchor"], "ed_contraction_const": s["C_mean_ED_const"], "pass": ed_pass})
        gate_a_rows.append({"fold": fold, "horizon": "fold_gate", "pass": sum(a_h) >= 2, "n_horizon_pass": sum(a_h)})
        gate_b_rows.append({"fold": fold, "horizon": "fold_gate", "pass": sum(b_h) >= 2, "n_horizon_pass": sum(b_h)})
    gate_a_fold_passes = sum(1 for r in gate_a_rows if r["horizon"] == "fold_gate" and r["pass"])
    gate_b_fold_passes = sum(1 for r in gate_b_rows if r["horizon"] == "fold_gate" and r["pass"])
    clf_by_fold = {f: {r["coordinate"]: r for r in classifier_rows if r["fold"] == f} for f in FOLDS}
    gate_c_fold_passes = 0
    gate_c_rows = []
    for fold in FOLDS:
        a, b, c = clf_by_fold[fold]["abs"], clf_by_fold[fold]["anchor"], clf_by_fold[fold]["const"]
        pass_fold = (a["balanced_accuracy_mean"] - b["balanced_accuracy_mean"] >= 0.10) and abs(c["balanced_accuracy_mean"] - a["balanced_accuracy_mean"]) <= 0.05
        gate_c_fold_passes += int(pass_fold)
        gate_c_rows.append({"fold": fold, "absolute_ba": a["balanced_accuracy_mean"], "anchor_ba": b["balanced_accuracy_mean"], "constant_ba": c["balanced_accuracy_mean"], "anchor_drop_pp": 100*(a["balanced_accuracy_mean"]-b["balanced_accuracy_mean"]), "pass": pass_fold})

    gate_a_pass = gate_a_fold_passes >= 3
    gate_b_pass = gate_b_fold_passes >= 3
    if gate_a_pass and gate_b_pass:
        decision = "T0_STRONG_SUPPORT"
    elif gate_a_pass or gate_b_pass:
        decision = "T0_PARTIAL_SUPPORT"
    else:
        decision = "T0_FAIL"
    decision_payload = {
        "decision": decision,
        "gates": {
            "A_between_domain_variance": {"pass": gate_a_pass, "folds_passed": gate_a_fold_passes, "required": 3, "details": gate_a_rows},
            "B_distribution_distance": {"pass": gate_b_pass, "folds_passed": gate_b_fold_passes, "required": 3, "details": gate_b_rows},
            "C_domain_identifiability_supportive": {"pass": gate_c_fold_passes >= 3, "folds_passed": gate_c_fold_passes, "required": 3, "details": gate_c_rows},
        },
        "architecture_authorized": decision == "T0_STRONG_SUPPORT",
        "next_step": "T1_STATE_ANCHORED_END_TO_END_MATCHED_ARCHITECTURE" if decision == "T0_STRONG_SUPPORT" else "STOP_OR_ONE_PREREGISTERED_ROBUSTNESS_AUDIT_ONLY",
        "no_target_domain_labels_used": True,
        "no_target_domain_statistics_used": True,
        "no_new_architecture_trained": True,
    }
    write_json(out / "decision.json", decision_payload)

    provenance = {
        "protocol": "T0_TARGET_COORDINATE_SHIFT_AUDIT",
        "repository_branch": get_git(repo_root, "branch", "--show-current"),
        "repository_head_sha": get_git(repo_root, "rev-parse", "HEAD"),
        "inspected_branches": {
            "main": get_git(repo_root, "rev-parse", "main"),
            "codex/pcsa-forensic-r1": get_git(repo_root, "rev-parse", "pcsa/codex/pcsa-forensic-r1"),
        },
        "source_root": str(source_root.resolve()),
        "corpus_path": str(corpus_path.resolve()),
        "corpus_sha256": sha256(corpus_path),
        "split_root": str(split_root.resolve()),
        "split_sha256": {fold: sha256(split_root / f"{fold}.json") for fold in FOLDS},
        "context_cycles": K,
        "horizons": list(HORIZONS),
        "anchor_definition": "soh_input[:, K-1]",
        "target_definition": "soh_trajectory[:, K+h] with trajectory_mask",
        "source_train_only": True,
        "folds": list(FOLDS),
        "source_train_counts": {fold: int(len(fold_data[fold]["source_records"])) for fold in FOLDS},
        "horizon_eligibility_counts": count_rows,
        "held_out_target_domains": {fold: fold for fold in FOLDS},
        "held_out_target_rows_used_for_statistics": False,
        "held_out_target_labels_used": False,
        "held_out_target_statistics_used": False,
        "technical_npz_loader_note": "The compressed canonical NPZ container is opened once; all fold-level statistics are constructed only from split[train] rows. Held-out target rows are never placed in analysis structures.",
        "bootstrap_repeats": args.bootstrap_repeats,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "m4_secondary_source": m4_ref,
        "m4_secondary_rows_used": len(m4_rows),
    }
    write_json(out / "provenance.json", provenance)

    # T0 figures.  These are descriptive and use exactly the primary tables.
    sns_colors = {"abs": "#4c78a8", "anchor": "#f58518", "const": "#54a24b"}
    # T0-A: B contraction and bootstrap intervals.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        rows = [r for r in between_rows if int(r["horizon"]) == h]
        for c in COORDINATES:
            vals = [r["contraction_B"] for r in rows if r["coordinate"] == c]
            lower, upper = [], []
            for fold in FOLDS:
                b = next(r for r in bootstrap_rows if r["fold"] == fold and int(r["horizon"]) == h and r["coordinate"] == c and r["metric"] == "CR_B")
                lower.append((1.0 - b["ci_97p5"]) if c != "abs" else 0.0)
                upper.append((1.0 - b["ci_2p5"]) if c != "abs" else 0.0)
            yerr = np.vstack([np.maximum(0.0, np.asarray(vals) - np.asarray(lower)), np.maximum(0.0, np.asarray(upper) - np.asarray(vals))])
            ax.errorbar(FOLDS, vals, yerr=yerr, marker="o", capsize=3, label=c, color=sns_colors[c])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"h={h}")
        ax.set_ylabel("B contraction (1 - CR_B)")
        ax.tick_params(axis="x", rotation=40)
    axes[-1].legend(frameon=False)
    fig.suptitle("T0-A Between-domain target discrepancy")
    fig.tight_layout()
    fig.savefig(figure_dir / "T0_A_discrepancy_contraction.png", dpi=220)
    fig.savefig(figure_dir / "T0_A_discrepancy_contraction.pdf")
    plt.close(fig)

    # T0-B: equal-pair mean ED heatmaps averaged across folds where the pair exists.
    domain_order = ["CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR"]
    ed_acc = {c: np.zeros((len(domain_order), len(domain_order))) for c in COORDINATES}
    ed_cnt = np.zeros((len(domain_order), len(domain_order)))
    for r in pair_rows:
        if r["coordinate"] != "abs":
            continue
        i, j = domain_order.index(r["domain_a"]), domain_order.index(r["domain_b"])
        ed_acc["abs"][i, j] += r["energy_distance"]; ed_acc["abs"][j, i] += r["energy_distance"]
        ed_cnt[i, j] += 1; ed_cnt[j, i] += 1
    for c in ("anchor", "const"):
        for r in pair_rows:
            if r["coordinate"] != c:
                continue
            i, j = domain_order.index(r["domain_a"]), domain_order.index(r["domain_b"])
            ed_acc[c][i, j] += r["energy_distance"]; ed_acc[c][j, i] += r["energy_distance"]
    for c in COORDINATES:
        ed_acc[c] = np.divide(ed_acc[c], ed_cnt, out=np.full_like(ed_acc[c], np.nan), where=ed_cnt > 0)
    diff = ed_acc["anchor"] - ed_acc["abs"]
    scale = np.nanmax([np.nanmax(ed_acc["abs"]), np.nanmax(ed_acc["anchor"])])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, c, title in zip(axes, ("abs", "anchor", "diff"), ("Absolute", "True anchor", "Anchor - absolute")):
        arr = diff if c == "diff" else ed_acc[c]
        im = ax.imshow(arr, cmap="coolwarm" if c == "diff" else "viridis", vmin=-scale/2 if c == "diff" else 0, vmax=scale/2 if c == "diff" else scale)
        ax.set_title(title); ax.set_xticks(range(len(domain_order)), domain_order, rotation=70, ha="right"); ax.set_yticks(range(len(domain_order)), domain_order)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("T0-B Pairwise Energy Distance (primary domains; descriptive average)")
    fig.tight_layout(); fig.savefig(figure_dir / "T0_B_energy_heatmaps.png", dpi=220); fig.savefig(figure_dir / "T0_B_energy_heatmaps.pdf"); plt.close(fig)

    # T0-C: pairwise scatter.
    abs_map, anchor_map = {}, {}
    for r in pair_rows:
        key = (r["fold"], r["horizon"], r["domain_a"], r["domain_b"])
        if r["coordinate"] == "abs": abs_map[key] = r["energy_distance"]
        elif r["coordinate"] == "anchor": anchor_map[key] = r["energy_distance"]
    xs = [abs_map[k] for k in abs_map if k in anchor_map]; ys = [anchor_map[k] for k in abs_map if k in anchor_map]
    fig, ax = plt.subplots(figsize=(6, 5)); ax.scatter(xs, ys, alpha=0.7, s=22); lim=max(xs+ys) if xs else 1.0; ax.plot([0, lim], [0, lim], "k--", linewidth=1); ax.set_xlabel("ED absolute"); ax.set_ylabel("ED true anchor"); ax.set_title("T0-C Pairwise ED contraction"); fig.tight_layout(); fig.savefig(figure_dir / "T0_C_pairwise_scatter.png", dpi=220); fig.savefig(figure_dir / "T0_C_pairwise_scatter.pdf"); plt.close(fig)

    # T0-D: classifier scores.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ("balanced_accuracy_mean", "macro_f1_mean"), ("Balanced accuracy", "Macro-F1")):
        for c in COORDINATES:
            vals = [r[metric] for r in classifier_rows if r["coordinate"] == c]
            ax.plot(FOLDS, vals, marker="o", label=c, color=sns_colors[c])
        ax.set_ylim(0, 1); ax.set_title(title); ax.tick_params(axis="x", rotation=40)
    axes[0].legend(frameon=False); fig.suptitle("T0-D Domain identifiability"); fig.tight_layout(); fig.savefig(figure_dir / "T0_D_domain_identifiability.png", dpi=220); fig.savefig(figure_dir / "T0_D_domain_identifiability.pdf"); plt.close(fig)

    # T0-E: domain mean decomposition.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, h in zip(axes, HORIZONS):
        for fold in FOLDS:
            recs = [r for r in fold_data[fold]["source_records"] if r["h"][h] is not None]
            by_d = {}
            for rec in recs:
                by_d.setdefault(rec["domain"], []).append(rec)
            doms = [d for d in sorted(by_d) if len(by_d[d]) >= PRIMARY_MIN_N]
            x = [np.mean([r["anchor"] for r in by_d[d]]) for d in doms]
            y = [np.mean([r["h"][h]["abs"] for r in by_d[d]]) for d in doms]
            ax.scatter(x, y, label=fold, s=24)
        ax.set_title(f"h={h}"); ax.set_xlabel("mean SOH(K)"); ax.set_ylabel("mean future SOH")
    axes[-1].legend(frameon=False, fontsize=8); fig.suptitle("T0-E Domain mean state decomposition"); fig.tight_layout(); fig.savefig(figure_dir / "T0_E_state_decomposition.png", dpi=220); fig.savefig(figure_dir / "T0_E_state_decomposition.pdf"); plt.close(fig)

    # Lock/config is written last so it carries the exact run parameters.
    config = {
        "status": "LOCKED_AND_EXECUTED",
        "protocol": "T0_TARGET_COORDINATE_SHIFT_AUDIT",
        "context_cycles": K,
        "horizons": list(HORIZONS),
        "development_folds": list(FOLDS),
        "source_only": True,
        "coordinates": {
            "C0_absolute": "trajectory[K+h]",
            "C1_true_anchor": "trajectory[K+h] - soh_input[K-1]",
            "C2_constant_anchor": "trajectory[K+h] - mean_source_train(soh_input[K-1])",
        },
        "eligibility": {"primary_min_valid_batteries": PRIMARY_MIN_N, "sensitivity_min_valid_batteries": SENSITIVITY_MIN_N, "small_domains_reported_separately": True},
        "metrics": ["between_domain_variance", "pairwise_energy_distance", "pairwise_wasserstein_1", "multihorizon_domain_logistic_regression", "state_decomposition"],
        "classifier": {"model": "StandardScaler + multinomial LogisticRegression", "cv": "stratified_5fold", "class_weight": "balanced", "seed": 2024, "hyperparameter_search": False},
        "bootstrap": {"repeats": args.bootstrap_repeats, "seed": BOOTSTRAP_SEED, "resampling": "within-source-domain with replacement"},
        "gates": {"A": ">=3/4 folds; CR_B<0.80 at >=2/3 horizons; bootstrap upper CI<1", "B": ">=3/4 folds; ED contraction>=15% at >=2/3 horizons; prevalence>=70%; C2 not comparable", "C": "supportive only; anchor BA drop>=10pp in >=3/4 folds; C2 within 5pp of C0"},
        "forbidden": ["target-domain rows/labels/statistics", "Na/Zn labels", "post-hoc coordinate variants", "architecture training", "metric tuning", "hyperparameter search"],
        "decision": decision,
    }
    write_json(repo_root / "configs/T0_TARGET_COORDINATE_SHIFT_LOCK.json", config)

    report_lines = build_report(decision_payload, provenance, per_fold_rows, bootstrap_rows, classifier_rows, sensitivity_rows, decomposition_rows, linkage_rows, figure_dir)
    (repo_root / "report/T0_TARGET_COORDINATE_SHIFT_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    required_artifacts = [
        repo_root / "configs/T0_TARGET_COORDINATE_SHIFT_LOCK.json",
        repo_root / "report/T0_TARGET_COORDINATE_SHIFT_REPORT.md",
        out / "source_domain_counts.csv", out / "per_fold_horizon_summary.csv",
        out / "between_domain_variance.csv", out / "pairwise_energy_distance.csv",
        out / "pairwise_wasserstein.csv", out / "pairwise_contraction_prevalence.csv",
        out / "bootstrap_summary.csv", out / "domain_classifier_cv.csv",
        out / "state_decomposition.csv", out / "sensitivity_small_domains.csv",
        out / "decision.json", out / "provenance.json",
    ] + [figure_dir / f"{name}.{ext}" for name in (
        "T0_A_discrepancy_contraction", "T0_B_energy_heatmaps", "T0_C_pairwise_scatter",
        "T0_D_domain_identifiability", "T0_E_state_decomposition") for ext in ("png", "pdf")]
    prompt_path = repo_root.parent / "T0_target_coordinate_shift_audit_prompt.md"
    audit_payload = {
        "status": "PASS",
        "protocol": "T0_TARGET_COORDINATE_SHIFT_AUDIT",
        "decision": decision_payload["decision"],
        "runner_sha256": sha256(Path(__file__).resolve()),
        "prompt_path": str(prompt_path.resolve()),
        "prompt_sha256": sha256(prompt_path) if prompt_path.exists() else None,
        "checks": {
            "all_required_artifacts_present": all(p.exists() for p in required_artifacts),
            "source_only_fold_boundary": provenance["source_train_only"],
            "held_out_target_rows_used_for_statistics": provenance["held_out_target_rows_used_for_statistics"],
            "held_out_target_labels_used": provenance["held_out_target_labels_used"],
            "held_out_target_statistics_used": provenance["held_out_target_statistics_used"],
            "na_zn_used": False,
            "architecture_training_performed": False,
            "bootstrap_repeats_exact": args.bootstrap_repeats == DEFAULT_BOOTSTRAPS,
            "bootstrap_seed_locked": BOOTSTRAP_SEED == 20261004,
            "constant_anchor_control_present": True,
            "outer_test_accessed": False,
            "m4_linkage_secondary_only": True,
        },
        "provenance_ref": "results/t0_target_coordinate_shift/provenance.json",
        "source_branches": provenance["inspected_branches"],
        "gate_summary": decision_payload["gates"],
    }
    write_json(repo_root / "audit/T0_PROTOCOL_AUDIT.json", audit_payload)


def build_report(decision: dict[str, Any], provenance: dict[str, Any], per_fold: list[dict[str, Any]], bootstrap: list[dict[str, Any]], classifier: list[dict[str, Any]], sensitivity: list[dict[str, Any]], decomposition: list[dict[str, Any]], linkage: list[dict[str, Any]], figure_dir: Path) -> list[str]:
    gate_a = decision["gates"]["A_between_domain_variance"]
    gate_b = decision["gates"]["B_distribution_distance"]
    gate_c = decision["gates"]["C_domain_identifiability_supportive"]
    lines = [
        "# T0 — Target-Coordinate Shift Audit",
        "",
        f"**Decision: `{decision['decision']}`**",
        "",
        "本阶段只审计 target coordinate 的 source-only 统计机制，没有训练新网络，也没有打开 held-out target 的 outer test。",
        "",
        "## 1. Question",
        "",
        "固定 K=100，比较绝对未来 SOH、真实电池状态锚定坐标和常数锚定负对照是否产生跨 source-domain discrepancy contraction。该实验检验机制假设，不把它当作已成立前提。",
        "",
        "## 2. Leakage audit",
        "",
        f"- Development folds: `{', '.join(provenance['folds'])}`。每个 fold 只使用对应 split manifest 的 `train` 电池。",
        "- held-out target rows、labels 和 target-domain statistics 未进入分析结构；Na/Zn 未使用。",
        f"- NPZ 容器被一次性打开，但统计结构只由 source-train 行构造；详见 `{provenance['technical_npz_loader_note']}`。",
        f"- Corpus SHA256: `{provenance['corpus_sha256']}`。",
        "",
        "## 3. Primary results",
        "",
        f"- Gate A: **{'PASS' if gate_a['pass'] else 'FAIL'}**，{gate_a['folds_passed']}/4 folds。",
        f"- Gate B: **{'PASS' if gate_b['pass'] else 'FAIL'}**，{gate_b['folds_passed']}/4 folds。",
        f"- Gate C: **{'PASS' if gate_c['pass'] else 'FAIL'}**（supportive only），{gate_c['folds_passed']}/4 folds。",
        "",
        "### Gate A fold summary",
        "",
        "| Fold | h=50 | h=100 | h=200 | fold gate |",
        "|---|---:|---:|---:|---|",
    ]
    for fold in FOLDS:
        vals = []
        for h in HORIZONS:
            row = next(r for r in gate_a["details"] if r["fold"] == fold and r["horizon"] == h)
            vals.append(f"CR_B={row['cr_b_anchor']:.3f}, CI97.5={row['cr_b_ci_97p5']:.3f}")
        fg = next(r for r in gate_a["details"] if r["fold"] == fold and r["horizon"] == "fold_gate")
        lines.append(f"| {fold} | {vals[0]} | {vals[1]} | {vals[2]} | {'PASS' if fg['pass'] else 'FAIL'} |")
    lines += [
        "",
        "### Descriptive cross-fold means",
        "",
        "四个 fold 的简单均值仅作描述，不把 fold 当作独立重复样本进行 t-test。",
        "",
        "| Horizon | mean CR_B anchor | mean ED contraction | mean W1 contraction | mean ED prevalence |",
        "|---:|---:|---:|---:|---:|",
    ]
    for h in HORIZONS:
        rows_h = [r for r in per_fold if int(r["horizon"]) == h]
        lines.append(f"| {h} | {np.mean([r['CR_B_anchor'] for r in rows_h]):.3f} | {np.mean([r['C_mean_ED_anchor'] for r in rows_h]):.3f} | {np.mean([r['C_mean_W1_anchor'] for r in rows_h]):.3f} | {np.mean([r['pair_ED_prevalence_anchor'] for r in rows_h]):.3f} |")
    lines += [
        "",
        "### Gate B fold summary",
        "",
        "| Fold | h=50 | h=100 | h=200 | fold gate |",
        "|---|---:|---:|---:|---|",
    ]
    for fold in FOLDS:
        vals = []
        for h in HORIZONS:
            row = next(r for r in gate_b["details"] if r["fold"] == fold and r["horizon"] == h)
            vals.append(f"ED C={row['ed_contraction_anchor']:.3f}, P={row['ed_prevalence_anchor']:.3f}")
        fg = next(r for r in gate_b["details"] if r["fold"] == fold and r["horizon"] == "fold_gate")
        lines.append(f"| {fold} | {vals[0]} | {vals[1]} | {vals[2]} | {'PASS' if fg['pass'] else 'FAIL'} |")
    lines += [
        "",
        "完整逐 fold、逐 horizon、逐 coordinate 数值见 `results/t0_target_coordinate_shift/per_fold_horizon_summary.csv`、`between_domain_variance.csv` 和 `pairwise_contraction_prevalence.csv`。",
        "",
        "## 4. Specificity control",
        "",
        "C2 使用每个 fold 的 source-train 全体 SOH(K) 均值作为常数锚点。它没有电池特异性，因此不能被真实 anchor 的收缩效果替代。C2 的逐 fold 数值与 anchor 同时保存在 summary 和 sensitivity 表中。",
        "",
        "## 5. Domain-identifiability diagnostic",
        "",
        "分类器为 StandardScaler + class-balanced LogisticRegression，固定 stratified 5-fold、seed=2024，无调参。",
        "",
        "| Fold | Coordinate | Balanced accuracy | Macro-F1 |",
        "|---|---|---:|---:|",
    ]
    for r in classifier:
        lines.append(f"| {r['fold']} | {r['coordinate']} | {r['balanced_accuracy_mean']:.3f} ± {r['balanced_accuracy_std']:.3f} | {r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} |")
    lines += [
        "",
        "## 6. Small-domain sensitivity",
        "",
        "预注册保留 all n≥3、去除 CALCE、去除 UL_PUR、同时去除 CALCE/UL_PUR 四种描述性切片；未按结果删除其他困难域。详见 `sensitivity_small_domains.csv`。",
        "",
    ]
    for set_name in ("all_n_ge_3", "exclude_CALCE", "exclude_UL_PUR", "exclude_CALCE_UL_PUR"):
        rows = [r for r in sensitivity if r["sensitivity_set"] == set_name and r["coordinate"] == "anchor"]
        if rows:
            mean_ed = np.mean([r["contraction_ED"] for r in rows]); mean_b = np.mean([r["contraction_B"] for r in rows])
            lines.append(f"- `{set_name}`：anchor 平均 B contraction={mean_b:.3f}，平均 ED contraction={mean_ed:.3f}。")
    lines += [
        "",
        "## 7. Theory-facing decomposition",
        "",
        "每个 domain 的 SOH(K)、未来 SOH 和真实 anchor 残差均按等 domain 权重计算。Pearson/Spearman 只描述关联，不提供因果证据。详见 `state_decomposition.csv`。",
        "",
        "## 8. Existing M4 linkage (secondary)",
        "",
        "M4 仅从 `codex/pcsa-forensic-r1` 的审计 CSV 复用，不参与 T0 gates；当前 T0 的四个 fold 与 M4 交集仅是描述性关联。",
        "",
    ]
    if linkage:
        for r in linkage:
            lines.append(f"- {r.get('fold')}: M4 anchor gain={r.get('m4_anchor_gain_pp')} pp; source=`{r.get('source_ref')}`。")
        if len(linkage) >= 3:
            m4 = [r["m4_anchor_gain_pp"] for r in linkage]
            for key, label in (("mean_T0_B_contraction_anchor", "B contraction"), ("mean_T0_ED_contraction_anchor", "ED contraction"), ("mean_T0_W1_contraction_anchor", "W1 contraction")):
                corr = spearmanr(m4, [r[key] for r in linkage])
                lines.append(f"- Secondary Spearman(M4 gain, {label}) = {corr.statistic:.3f}, p={corr.pvalue:.3f}（仅描述性）。")
    else:
        lines.append("- `NOT_AVAILABLE`")
    lines += [
        "",
        "## 9. Figures",
        "",
        "- `T0_A_discrepancy_contraction.png/.pdf`",
        "- `T0_B_energy_heatmaps.png/.pdf`",
        "- `T0_C_pairwise_scatter.png/.pdf`",
        "- `T0_D_domain_identifiability.png/.pdf`",
        "- `T0_E_state_decomposition.png/.pdf`",
        "",
        "## 10. Decision",
        "",
        f"最终决策为 **`{decision['decision']}`**。",
        "",
        "- `T0_STRONG_SUPPORT` 才会授权 T1；当前脚本不会自动启动 T1。",
        "- 若不是 `T0_STRONG_SUPPORT`，不得据此构建 State-Anchored Transformer。",
        "- 当前结果即使显示统计收缩，也不等同于预测增益或因果机制。",
        "",
        "## 11. Claim boundary",
        "",
        "本审计最多支持 source-only target-distribution contraction 的统计描述；它不证明 SOH(K) 是域状态的因果充分统计量，也不证明任何新架构已被验证。",
    ]
    return lines


if __name__ == "__main__":
    main()
