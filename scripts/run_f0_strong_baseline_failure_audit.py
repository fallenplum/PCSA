"""F0: source-validation failure regimes with frozen, outcome-blind rules.

No neural model is trained here. Future knee/shape labels are retrospective
outcomes; train-reference ambiguity uses no validation future labels. All
resampling clusters by battery, including its repeated folds and seeds.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_t1_target_coordinate_matched as t1
from recover_f0_selected_predictions import original_root

LOCK = ROOT / "configs/F0_STRONG_BASELINE_FAILURE_MODE_LOCK.json"
CFG = json.loads(LOCK.read_text(encoding="utf-8"))
OUT = ROOT / "results/f0_strong_baseline_failure"
BASELINES = ("A1_clean_3seed", "A0_absolute_3seed", "N4R_restart_1seed")
CANDIDATES = {
    "future_knee": ("knee_eligible", "future_knee"),
    "knee_ratio1p5": ("knee_eligible", "knee_ratio1p5"),
    "knee_ratio3": ("knee_eligible", "knee_ratio3"),
    "RAW_SOH_ambiguity": ("RAW_plus_SOH_eligible", "RAW_plus_SOH_high"),
    "SOH_only_ambiguity": ("SOH_only_eligible", "SOH_only_high"),
    "rank2_shape_outlier": ("shape_eligible", "shape_high"),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    t1.write_csv(path, rows)


def mean(v):
    a = np.asarray(list(v), dtype=float)
    return float(np.mean(a[np.isfinite(a)])) if np.isfinite(a).any() else float("nan")


def real_soh(x):
    return np.asarray(x, dtype=np.float64) * 0.2 + 0.8


def identity_key(dataset, battery):
    return str(dataset) + "::" + str(battery)


def raw_signature(data, indices):
    result = []
    for chunk in np.array_split(indices, max(1, math.ceil(len(indices) / 20))):
        # RAW V/I/Q only; the fourth within-cycle coordinate is deterministic.
        x = data["cycle_curve_data"][chunk, :, :3].astype(np.float32)
        result.append(x.reshape(len(chunk), 10, 10, 3, 10, 30).mean(axis=(2, 5)).reshape(len(chunk), -1))
    return np.concatenate(result).astype(np.float64)


def knee_features(y, mask, anchor):
    k = CFG["knee"]
    times = np.flatnonzero(mask & (np.arange(len(mask)) >= 100) & np.isfinite(y) & (y > 0.01))
    f = {"future_valid_points": len(times), "soh100": float(anchor), "knee_eligible": False, "future_knee": False, "knee_ratio1p5": False, "knee_ratio3": False}
    if not len(times):
        return f
    end = int(times[-1]) + 1
    span = end - 100
    coverage = len(times) / max(span, 1)
    f.update(observed_future_endpoint_cycle=end, future_span_cycles=span, future_coverage=coverage, future_net_drop=float(anchor - np.median(y[times[-min(10, len(times)):]])))
    if len(times) < k["minimum_future_valid_points"] or coverage < k["minimum_coverage"] or f["future_net_drop"] < k["minimum_net_soh_drop"]:
        return f
    f["knee_eligible"] = True
    u = np.linspace(0, 1, k["resample_points"])
    source_u = np.r_[0, (times + 1 - 100) / span]
    source_y = np.r_[anchor, y[times]]
    yy = median_filter(np.interp(u, source_u, source_y), size=k["median_filter_points"], mode="nearest")
    linear = np.column_stack([np.ones(len(u)), u])
    bl = np.linalg.lstsq(linear, yy, rcond=None)[0]
    sse_linear = float(np.square(yy - linear @ bl).sum())
    best = None
    for hinge in k["hinge_candidates_normalized_future"]:
        if min(hinge, 1 - hinge) * span < k["minimum_segment_cycles"]:
            continue
        design = np.column_stack([linear, np.maximum(u - hinge, 0)])
        b = np.linalg.lstsq(design, yy, rcond=None)[0]
        sse = float(np.square(yy - design @ b).sum())
        if best is None or sse < best[0]:
            best = (sse, hinge, b)
    if best is None:
        return f
    sse, hinge, b = best
    early_loss, late_loss = float(-b[1]), float(-b[1] - b[2])
    acceleration = late_loss - early_loss
    ratio = late_loss / max(early_loss, k["minimum_early_fitted_loss_per_future_span"])
    improvement = 1 - sse / max(sse_linear, 1e-12)
    additional = acceleration * (1 - hinge)
    common = bool(early_loss >= -0.005 and acceleration >= k["minimum_acceleration_per_future_span"] and improvement >= k["minimum_hinge_sse_improvement_fraction"] and additional >= k["minimum_additional_post_hinge_loss"])
    f.update(knee_cycle=100 + hinge * span, knee_fraction_of_future=hinge, early_loss_per_future_span=early_loss, late_loss_per_future_span=late_loss, acceleration_per_future_span=acceleration, slope_ratio=ratio, hinge_sse_improvement=improvement, additional_post_hinge_loss=additional, future_knee=common and ratio >= k["primary_slope_ratio"], knee_ratio1p5=common and ratio >= 1.5, knee_ratio3=common and ratio >= 3.0)
    return f


def horizon_matrix(data, indices):
    horizons = np.asarray(CFG["neighborhood"]["horizons_after_cycle100"])
    pos = 99 + horizons  # actual cycles 100+h -> zero-based 99+h
    y = real_soh(data["soh_trajectory"][indices][:, pos])
    masks = data["trajectory_mask"][indices][:, pos].astype(bool) & np.isfinite(y) & (y > 0.01)
    a = real_soh(data["soh_input"][indices, 99])
    delta = y - a[:, None]
    delta[~masks] = np.nan
    return delta, masks


def neighborhood_features(data, train, val, fold):
    cfg = CFG["neighborhood"]
    allidx = np.r_[train, val]
    domains = data["canonical_dataset_id"][allidx].astype(str)
    soh = real_soh(data["soh_input"][allidx])
    raw = raw_signature(data, allidx)
    rawz = (raw - raw[:len(train)].mean(0)) / np.maximum(raw[:len(train)].std(0), 1e-6)
    sohz = (soh - soh[:len(train)].mean(0)) / np.maximum(soh[:len(train)].std(0), 1e-4)
    delta, _ = horizon_matrix(data, allidx)
    result = {int(idx): {} for idx in allidx}
    donor_rows, thresholds = [], []
    for stream in cfg["streams"]:
        for domain in sorted(set(domains)):
            trp = np.flatnonzero((domains == domain) & (np.arange(len(allidx)) < len(train)))
            vp = np.flatnonzero((domains == domain) & (np.arange(len(allidx)) >= len(train)))
            positions = np.r_[trp, vp]
            for p in positions:
                result[int(allidx[p])].update({stream + "_eligible": False, stream + "_high": False})
            if len(trp) < cfg["minimum_domain_train_count"]:
                thresholds.append({"fold": fold, "stream": stream, "dataset": domain, "status": "INSUFFICIENT_TRAIN_REFERENCES", "train_count": len(trp)})
                continue
            if stream == "SOH_only":
                dist = np.sqrt(np.mean((soh[positions, None] - soh[trp][None]) ** 2, axis=-1))
            else:
                dist = np.sqrt(0.5 * np.mean((rawz[positions, None] - rawz[trp][None]) ** 2, axis=-1) + 0.5 * np.mean((sohz[positions, None] - sohz[trp][None]) ** 2, axis=-1))
            dist[np.arange(len(trp)), np.arange(len(trp))] = np.inf
            order = np.argsort(dist, axis=1, kind="stable")[:, :cfg["neighbor_count"]]
            kth = np.take_along_axis(dist, order, axis=1)[:, -1]
            radius = float(np.quantile(kth[:len(trp)], cfg["similarity_radius_quantile_from_domain_train_loo"]))
            scores, usable, ref_deltas = [], [], []
            for j, p in enumerate(positions):
                neighbors = trp[order[j]]
                nd = delta[neighbors]
                ok_h = np.isfinite(nd).sum(0) >= cfg["minimum_references_per_horizon"]
                enough = int(ok_h.sum()) >= cfg["minimum_common_horizons"]
                score = float(np.sqrt(np.mean(np.nanstd(nd[:, ok_h], axis=0) ** 2)) * 100) if enough else float("nan")
                similar = kth[j] <= radius and np.max(np.abs(soh[neighbors, 99] - soh[p, 99])) <= cfg["state_anchor_difference_caliper"]
                if stream == "SOH_only":
                    similar = similar and kth[j] <= cfg["SOH_only_max_neighbor_prefix_rms_soh"]
                scores.append(score)
                usable.append(bool(similar and enough))
                ref_deltas.append((neighbors, ok_h))
            train_scores = [scores[j] for j in range(len(trp)) if usable[j] and np.isfinite(scores[j])]
            if len(train_scores) < 6:
                thresholds.append({"fold": fold, "stream": stream, "dataset": domain, "status": "INSUFFICIENT_SIMILAR_TRAIN_NEIGHBORHOODS", "train_count": len(trp), "similar_train_neighborhoods": len(train_scores), "radius": radius})
                continue
            high_threshold = float(np.quantile(train_scores, cfg["high_ambiguity_quantile_from_domain_train_loo"]))
            thresholds.append({"fold": fold, "stream": stream, "dataset": domain, "status": "OK", "train_count": len(trp), "similar_train_neighborhoods": len(train_scores), "radius": radius, "high_ambiguity_threshold_soh_pp": high_threshold})
            for j, p in enumerate(positions):
                idx = int(allidx[p])
                npos, ok_h = ref_deltas[j]
                nd = delta[npos]
                valid_delta = delta[p]
                common = ok_h & np.isfinite(valid_delta)
                actual_gap = float(np.sqrt(np.mean((valid_delta[common] - np.nanmean(nd[:, common], axis=0)) ** 2)) * 100) if common.any() else float("nan")
                result[idx].update({stream + "_eligible": usable[j], stream + "_high": usable[j] and scores[j] >= high_threshold, stream + "_ambiguity_pp": scores[j], stream + "_kth_distance": float(kth[j]), stream + "_radius": radius, stream + "_actual_future_gap_pp": actual_gap, stream + "_neighbor_indices": [int(allidx[q]) for q in npos], stream + "_common_horizons": int(common.sum())})
                if p >= len(train):
                    for q, np_ in enumerate(npos):
                        donor_idx = int(allidx[np_])
                        donor_rows.append({"fold": fold, "stream": stream, "dataset": domain, "battery_id": str(data["file_name"][idx]), "donor_battery_id": str(data["file_name"][donor_idx]), "donor_source_split": "train", "rank": q + 1, "distance": float(dist[j, order[j, q]]), "eligible": usable[j], "high_ambiguity": usable[j] and scores[j] >= high_threshold})
    return result, donor_rows, thresholds


def shape_features(data, train, val, fold):
    allidx = np.r_[train, val]
    delta, valid = horizon_matrix(data, allidx)
    complete = valid.all(1)
    trgood = complete & (np.arange(len(allidx)) < len(train))
    if trgood.sum() < 10:
        return {}, []
    a = delta[trgood].mean(0)
    _, s, vt = np.linalg.svd(delta[trgood] - a, full_matrices=False)
    target = delta + real_soh(data["soh_input"][allidx, 99])[:, None]
    out = {int(i): {"shape_eligible": bool(complete[j]), "shape_high": False} for j, i in enumerate(allidx)}
    summaries = []
    for rank in CFG["shape_oracle"]["ranks"]:
        pred_delta = ((delta[complete] - a) @ vt[:rank].T) @ vt[:rank] + a
        errors = 100 * np.mean(np.abs(pred_delta - delta[complete]) / target[complete], axis=1)
        ids = np.flatnonzero(complete)
        threshold = float(np.quantile(errors[ids < len(train)], 0.75))
        for j, e in zip(ids, errors):
            out[int(allidx[j])][f"rank{rank}_oracle_mape_percent"] = float(e)
            if rank == 2:
                out[int(allidx[j])]["shape_high"] = bool(e >= threshold)
        summaries.append({"fold": fold, "rank": rank, "horizons": str(CFG["shape_oracle"]["horizons"]), "complete_train_batteries": int(trgood.sum()), "complete_validation_batteries": int(complete[len(train):].sum()), "train_explained_variance": float(np.square(s[:rank]).sum() / np.square(s).sum()), "validation_oracle_mape_percent": mean(errors[ids >= len(train)]), "train_outlier_threshold_mape_percent": threshold})
    return out, summaries


def baseline_root(cell, fold, seed):
    if cell == "A1_clean_3seed":
        return original_root(fold, seed)
    if cell == "A0_absolute_3seed":
        return original_root(fold, seed).parents[2] / "A0_absolute" / fold / f"seed{seed}"
    return ROOT / "results/n4r_checkpoint_start/N4R-C1_H0_RESTART_FT" / fold / "seed2024"


def collect():
    rows, features, references, thresholds, oracles, provenance, base_summary = [], [], [], [], [], [], []
    for fold in CFG["folds"]:
        print(json.dumps({"stage": "F0_FEATURES", "fold": fold}), flush=True)
        data, train, val, split_path = t1.load_fold(fold)
        allidx = np.r_[train, val]
        datasets = data["canonical_dataset_id"].astype(str)
        if any(datasets[val] == fold) or any(datasets[train] == fold):
            raise RuntimeError("Held-out target reached a source index")
        nf, refs, th = neighborhood_features(data, train, val, fold)
        sf, oracle = shape_features(data, train, val, fold)
        references.extend(refs)
        thresholds.extend(th)
        oracles.extend(oracle)
        feature_map = {}
        for idx in allidx:
            idx = int(idx)
            y = real_soh(data["soh_trajectory"][idx])
            f = knee_features(y, data["trajectory_mask"][idx].astype(bool), real_soh(data["soh_input"][idx, 99]))
            f.update(nf.get(idx, {}))
            f.update(sf.get(idx, {}))
            f.update(fold=fold, dataset=datasets[idx], battery_id=str(data["file_name"][idx]), source_index=idx, source_split=str(data["split"][idx]), cutoff_cycles=100)
            feature_map[identity_key(f["dataset"], f["battery_id"])] = f
            features.append({k: v for k, v in f.items() if not k.endswith("neighbor_indices")})
        for cell in BASELINES:
            for seed in CFG["seeds"] if cell != "N4R_restart_1seed" else [2024]:
                root = baseline_root(cell, fold, seed)
                manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
                if manifest["status"] != "COMPLETE" or manifest["outer_test_accessed"]:
                    raise RuntimeError("Invalid baseline artifact")
                old_rows = read_csv(root / "validation_per_battery.csv")
                if {r["battery_id"] for r in old_rows} != set(data["file_name"][val].astype(str)):
                    raise RuntimeError("Source validation battery set mismatch")
                metric = json.loads((root / "validation_metrics.json").read_text(encoding="utf-8"))
                macro = mean(mean(float(r["mape_percent"]) for r in old_rows if r["dataset"] == d) for d in sorted({r["dataset"] for r in old_rows}))
                if abs(macro - metric["dataset_macro_mape_percent"]) > 1e-9:
                    raise RuntimeError("Baseline aggregate reproduction failed")
                base_summary.append({"baseline": cell, "fold": fold, "seed": seed, "dataset_macro_mape_percent": macro, "n": len(old_rows), "reproduction_difference_pp": macro - metric["dataset_macro_mape_percent"]})
                if cell == "A1_clean_3seed":
                    rr = OUT / "recovery/A1_true_anchor" / fold / f"seed{seed}"
                    gate = json.loads((rr / "RECOVERY_GATE.json").read_text(encoding="utf-8"))
                    pred_path = rr / "selected_predictions.npz"
                    if gate["status"] != "PASS" or t1.sha256_file(pred_path) != gate["prediction_sha256"] or gate["original_manifest_sha256"] != t1.sha256_file(root / "run_manifest.json"):
                        raise RuntimeError("Recovered prediction identity failed")
                    with np.load(pred_path, allow_pickle=False) as z:
                        pred = z["prediction_encoded"]
                        ids = z["battery_id"].astype(str)
                        ds = z["dataset"].astype(str)
                    idmap = {str(data["file_name"][i]): int(i) for i in val}
                    ordered = np.asarray([idmap[b] for b in ids])
                    checkrows = t1.n1.metric_rows(pred, data["soh_trajectory"][ordered].astype(np.float32), data["trajectory_mask"][ordered].astype(bool), list(ids), list(ds))
                    expected = {r["battery_id"]: float(r["mape_percent"]) for r in old_rows}
                    maximum = max(abs(r["mape_percent"] - expected[r["battery_id"]]) for r in checkrows)
                    if maximum > CFG["prediction_recovery"]["metric_tolerance_pp"]:
                        raise RuntimeError("Saved prediction metrics differ from original")
                    prediction_details = {}
                    for j, idx in enumerate(ordered):
                        f = feature_map[identity_key(ds[j], ids[j])]
                        yp = real_soh(pred[j])
                        yt = real_soh(data["soh_trajectory"][idx])
                        mask = data["trajectory_mask"][idx].astype(bool) & (yt > 0.01)
                        pf = knee_features(yp, mask, f["soh100"])
                        detail = {"predicted_future_knee": pf["future_knee"], "predicted_knee_cycle": pf.get("knee_cycle", float("nan")), "predicted_slope_ratio": pf.get("slope_ratio", float("nan"))}
                        for h in (50, 100, 200, 400, 800, 1600):
                            pos = 99 + h
                            detail[f"mape_at_actual_cycle{100+h}_percent"] = float(100 * abs(yp[pos] - yt[pos]) / yt[pos]) if pos < len(mask) and mask[pos] else float("nan")
                        if f["future_knee"]:
                            before = mask & (np.arange(len(mask)) + 1 < f["knee_cycle"])
                            after = mask & ~before
                            detail.update(pre_knee_mape_percent=mean(100 * np.abs(yp[before] - yt[before]) / yt[before]), post_knee_mape_percent=mean(100 * np.abs(yp[after] - yt[after]) / yt[after]), post_knee_signed_bias_soh_pp=mean(100 * (yp[after] - yt[after])), missed_true_future_knee=not pf["future_knee"], true_vs_pred_knee_timing_cycles=pf.get("knee_cycle", float("nan")) - f["knee_cycle"] if pf["future_knee"] else float("nan"))
                        prediction_details[str(ids[j])] = detail
                provenance.append({"baseline": cell, "fold": fold, "seed": seed, "artifact_root": str(root.relative_to(ROOT)), "manifest_sha256": t1.sha256_file(root / "run_manifest.json"), "per_battery_metrics_sha256": t1.sha256_file(root / "validation_per_battery.csv"), "split_sha256": t1.sha256_file(split_path), "selected_state_hash": manifest.get("selected_model_state_hash", manifest.get("core_hash_final")), "outer_test_evaluated": False})
                for r in old_rows:
                    f = feature_map[identity_key(r["dataset"], r["battery_id"])]
                    if f["source_split"] != "val" or int(r["valid_points"]) != f["future_valid_points"]:
                        raise RuntimeError("Metric/regime mask mismatch")
                    nr = {**f, **r, "baseline": cell, "seed": seed, "mape_percent": float(r["mape_percent"]), "mae_soh_pp": float(r["mae"]) * 100, "cluster_id": identity_key(r["dataset"], r["battery_id"])}
                    if cell == "A1_clean_3seed":
                        nr.update(prediction_details[r["battery_id"]])
                    for h in (50, 100, 200):
                        nr[f"legacy_tau{h}_mape_percent"] = float(r[f"tau{h}_mape_percent"])
                    rows.append(nr)
        del data, nf, sf, feature_map
        gc.collect()
    return rows, features, references, thresholds, oracles, provenance, base_summary


def contrasts(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["baseline"], r["fold"], r["seed"])].append(r)
    output, bydomain, matches = [], [], []
    min_count = CFG["contrasts"]["minimum_batteries_per_regime_per_domain_for_domain_contrast"]
    for (baseline, fold, seed), group in groups.items():
        for candidate, (elig, label) in CANDIDATES.items():
            selected = [r for r in group if r.get(elig, False)]
            high = [r for r in selected if r.get(label, False)]
            low = [r for r in selected if not r.get(label, False)]
            ds_rows = []
            for dataset in sorted({r["dataset"] for r in selected}):
                hi = [r for r in high if r["dataset"] == dataset]
                lo = [r for r in low if r["dataset"] == dataset]
                ok = len(hi) >= min_count and len(lo) >= min_count
                item = {"baseline": baseline, "fold": fold, "seed": seed, "candidate": candidate, "dataset": dataset, "n_exposed": len(hi), "n_control": len(lo), "comparable": ok, "exposed_mape_percent": mean(r["mape_percent"] for r in hi), "control_mape_percent": mean(r["mape_percent"] for r in lo), "exposed_mae_soh_pp": mean(r["mae_soh_pp"] for r in hi), "control_mae_soh_pp": mean(r["mae_soh_pp"] for r in lo)}
                item["excess_mape_pp"] = item["exposed_mape_percent"] - item["control_mape_percent"]
                bydomain.append(item)
                if ok:
                    ds_rows.append(item)
            pairs = []
            for case in high:
                pool = [r for r in low if r["dataset"] == case["dataset"] and abs(r["soh100"] - case["soh100"]) <= 0.02 and abs(math.log(r["future_valid_points"] / case["future_valid_points"])) <= math.log(1.5)]
                if not pool:
                    continue
                control = min(pool, key=lambda r: (((r["soh100"] - case["soh100"]) / 0.02) ** 2 + (math.log(r["future_valid_points"] / case["future_valid_points"]) / math.log(1.5)) ** 2, r["battery_id"]))
                pair = {"baseline": baseline, "fold": fold, "seed": seed, "candidate": candidate, "dataset": case["dataset"], "case_battery_id": case["battery_id"], "control_battery_id": control["battery_id"], "case_mape_percent": case["mape_percent"], "control_mape_percent": control["mape_percent"], "excess_mape_pp": case["mape_percent"] - control["mape_percent"], "case_soh100": case["soh100"], "control_soh100": control["soh100"], "case_future_points": case["future_valid_points"], "control_future_points": control["future_valid_points"], "mae_excess_soh_pp": case["mae_soh_pp"] - control["mae_soh_pp"]}
                pairs.append(pair)
                matches.append(pair)
            riskhi = mean(r["exposed_mape_percent"] for r in ds_rows)
            risklo = mean(r["control_mape_percent"] for r in ds_rows)
            output.append({"baseline": baseline, "fold": fold, "seed": seed, "candidate": candidate, "n_eligible": len(selected), "n_exposed": len(high), "n_control": len(low), "comparable_domains": len(ds_rows), "exposed_same_domain_macro_mape_percent": riskhi, "control_same_domain_macro_mape_percent": risklo, "excess_same_domain_macro_mape_pp": riskhi - risklo, "same_domain_macro_risk_ratio": riskhi / risklo if risklo > 0 else float("nan"), "mae_same_domain_macro_excess_soh_pp": mean(r["exposed_mae_soh_pp"] - r["control_mae_soh_pp"] for r in ds_rows), "n_matched_cases": len(pairs), "n_distinct_matched_controls": len({(r["dataset"], r["control_battery_id"]) for r in pairs}), "matched_excess_mape_pp": mean(r["excess_mape_pp"] for r in pairs) if len(pairs) >= CFG["contrasts"]["minimum_matched_cases_per_fold"] else float("nan"), "matched_mae_excess_soh_pp": mean(r["mae_excess_soh_pp"] for r in pairs) if len(pairs) >= 5 else float("nan")})
    return output, bydomain, matches


def cluster_adjustment(rows, candidate):
    eligible, label = CANDIDATES[candidate]
    # First average seeds within battery/fold. The same battery's appearances
    # across folds then share one bootstrap multiplicity and total base weight.
    grouped = defaultdict(list)
    for r in rows:
        if r["baseline"] == "A1_clean_3seed" and r.get(eligible, False):
            grouped[(r["cluster_id"], r["fold"])].append(r)
    rs = []
    for key, group in grouped.items():
        rs.append({**group[0], "mean_seed_mape": mean(r["mape_percent"] for r in group)})
    counts = Counter(r["cluster_id"] for r in rs)
    distinct = sorted(counts)
    exposed = {r["cluster_id"] for r in rs if r.get(label, False)}
    controls = {r["cluster_id"] for r in rs if not r.get(label, False)}
    result = {"candidate": candidate, "distinct_batteries": len(distinct), "distinct_exposed_batteries": len(exposed), "distinct_control_batteries": len(controls), "regression": "domain + fold fixed effects, SOH100 and log available future length; equal total weight per battery", "resampling_unit": "unique battery; seed means computed first and repeated folds share multiplicity", "bootstrap_repetitions": CFG["contrasts"]["bootstrap_repetitions"]}
    if len(exposed) < 5 or len(controls) < 5:
        return {**result, "status": "INSUFFICIENT_COVERAGE", "adjusted_excess_mape_pp": float("nan"), "ci95_low_pp": float("nan"), "ci95_high_pp": float("nan")}
    domains = sorted({r["dataset"] for r in rs})
    folds = sorted({r["fold"] for r in rs})
    x = np.asarray([[1, float(r.get(label, False)), r["soh100"] * 100, math.log(r["future_valid_points"]), *[float(r["dataset"] == d) for d in domains[1:]], *[float(r["fold"] == f) for f in folds[1:]]] for r in rs])
    y = np.asarray([r["mean_seed_mape"] for r in rs])
    basew = np.asarray([1 / counts[r["cluster_id"]] for r in rs])
    def coefficient(mult):
        sw = np.sqrt(basew * mult)
        keep = sw > 0
        design = x[keep] * sw[keep, None]
        if len(set(x[keep, 1])) < 2 or np.linalg.matrix_rank(design) != x.shape[1]:
            return float("nan")
        return float(np.linalg.lstsq(design, y[keep] * sw[keep], rcond=None)[0][1])
    estimate = coefficient(np.ones(len(rs)))
    rng = np.random.default_rng(CFG["contrasts"]["bootstrap_seed"])
    bydomain = {d: sorted({r["cluster_id"] for r in rs if r["dataset"] == d}) for d in domains}
    boot = []
    for _ in range(CFG["contrasts"]["bootstrap_repetitions"]):
        mult = Counter()
        for ids in bydomain.values():
            mult.update(rng.choice(ids, size=len(ids), replace=True).tolist())
        b = coefficient(np.asarray([mult[r["cluster_id"]] for r in rs]))
        if np.isfinite(b):
            boot.append(b)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {**result, "status": "OK", "adjusted_excess_mape_pp": estimate, "ci95_low_pp": float(low), "ci95_high_pp": float(high), "valid_bootstrap_repetitions": len(boot), "regression_design_rank": int(np.linalg.matrix_rank(x)), "regression_design_columns": x.shape[1], "causal_interpretation": False}


def summarize(rows, contrasts_, bydomain):
    summaries, gates, bootstrap = [], [], []
    for candidate in CANDIDATES:
        bc = cluster_adjustment(rows, candidate)
        bootstrap.append(bc)
        for cell in BASELINES:
            rs = [r for r in contrasts_ if r["baseline"] == cell and r["candidate"] == candidate]
            domains = {r["dataset"] for r in bydomain if r["baseline"] == cell and r["candidate"] == candidate and r["comparable"]}
            fold_values = {f: mean(r["excess_same_domain_macro_mape_pp"] for r in rs if r["fold"] == f) for f in CFG["folds"]}
            seed_values = {s: mean(r["excess_same_domain_macro_mape_pp"] for r in rs if r["seed"] == s) for s in (CFG["seeds"] if cell != "N4R_restart_1seed" else [2024])}
            matched_fold = {f: mean(r["matched_excess_mape_pp"] for r in rs if r["fold"] == f) for f in CFG["folds"]}
            comparable_cells = {(r["fold"], r["seed"], r["dataset"]) for r in bydomain if r["baseline"] == cell and r["candidate"] == candidate and r["comparable"]}
            elig, label = CANDIDATES[candidate]
            participating = [r for r in rows if r["baseline"] == cell and r.get(elig, False) and (r["fold"], r["seed"], r["dataset"]) in comparable_cells]
            effective_exposed = {r["cluster_id"] for r in participating if r.get(label, False)}
            effective_control = {r["cluster_id"] for r in participating if not r.get(label, False)}
            info = {"baseline": cell, "candidate": candidate, "comparable_distinct_domains": len(domains), "comparable_domains": ";".join(sorted(domains)), "valid_fold_seed_contrasts": int(sum(np.isfinite(r["excess_same_domain_macro_mape_pp"]) for r in rs)), "mean_exposed_same_domain_macro_mape_percent": mean(r["exposed_same_domain_macro_mape_percent"] for r in rs), "mean_control_same_domain_macro_mape_percent": mean(r["control_same_domain_macro_mape_percent"] for r in rs), "mean_excess_same_domain_macro_mape_pp": mean(r["excess_same_domain_macro_mape_pp"] for r in rs), "mean_same_domain_macro_risk_ratio": mean(r["same_domain_macro_risk_ratio"] for r in rs), "positive_fold_means": sum(v > 0 for v in fold_values.values()), "positive_seed_means": sum(v > 0 for v in seed_values.values()), "positive_matched_fold_means": sum(v > 0 for v in matched_fold.values()), "mean_matched_excess_mape_pp": mean(r["matched_excess_mape_pp"] for r in rs), "mean_mae_excess_soh_pp": mean(r["mae_same_domain_macro_excess_soh_pp"] for r in rs), **{f"fold_{f}_excess_pp": v for f, v in fold_values.items()}, **{f"seed_{s}_excess_pp": v for s, v in seed_values.items()}}
            info.update(distinct_exposed_in_comparable_domains=len(effective_exposed), distinct_controls_in_comparable_domains=len(effective_control), estimable_fold_means=int(sum(np.isfinite(v) for v in fold_values.values())), estimable_matched_fold_means=int(sum(np.isfinite(v) for v in matched_fold.values())))
            summaries.append(info)
        primary = next(r for r in summaries if r["baseline"] == BASELINES[0] and r["candidate"] == candidate)
        restart = next(r for r in summaries if r["baseline"] == BASELINES[2] and r["candidate"] == candidate)
        g = CFG["failure_gate"]
        checks = {
            "large_excess": primary["mean_excess_same_domain_macro_mape_pp"] >= g["large_mean_same_domain_excess_mape_pp"],
            "large_risk_ratio": primary["mean_same_domain_macro_risk_ratio"] >= g["large_mean_same_domain_risk_ratio"],
            "fold_stability": primary["positive_fold_means"] >= g["minimum_positive_primary_fold_means"],
            "seed_stability": primary["positive_seed_means"] >= g["minimum_positive_primary_seed_means"],
            "unique_battery_coverage": primary["distinct_exposed_in_comparable_domains"] >= g["minimum_distinct_exposed_batteries"],
            "domain_coverage": primary["comparable_distinct_domains"] >= g["minimum_comparable_distinct_domains"],
            "matched_fold_stability": primary["positive_matched_fold_means"] >= g["minimum_positive_matched_fold_means"],
            "adjusted_ci_positive": bc["ci95_low_pp"] > 0,
            "stronger_restart_positive": restart["mean_excess_same_domain_macro_mape_pp"] > 0 and restart["mean_matched_excess_mape_pp"] > 0,
            "structural_candidate_appropriate": candidate in ("future_knee", "RAW_SOH_ambiguity"),
        }
        gates.append({"candidate": candidate, "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "failed_checks": [k for k, v in checks.items() if not v], "coverage_evidence": {"all_distinct_exposed": bc["distinct_exposed_batteries"], "distinct_exposed_actually_in_same_domain_contrasts": primary["distinct_exposed_in_comparable_domains"], "estimable_primary_folds": primary["estimable_fold_means"], "estimable_matched_folds": primary["estimable_matched_fold_means"], "restart_matched_contrast_estimable": bool(np.isfinite(restart["mean_matched_excess_mape_pp"]))}, "primary_summary": primary, "stronger_optimization_sensitivity": restart, "cluster_adjustment": bc, "proposed_module_validated": False})
    return summaries, gates, bootstrap


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--no-plots", action="store_true")
    args = a.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t1.write_json(OUT / "F0_COMPLETION_AUDIT.json", {"status": "RUNNING", "experiment_completion": "INCOMPLETE", "lock_sha256": t1.sha256_file(LOCK)})
    result = collect()
    rows, features, references, thresholds, oracles, provenance, base_summary = result
    census = []
    unique_validation = {}
    for f in features:
        if f["source_split"] == "val":
            key = identity_key(f["dataset"], f["battery_id"])
            if key in unique_validation:
                old = unique_validation[key]
                for field in ("future_valid_points", "knee_eligible", "future_knee"):
                    if old[field] != f[field]:
                        raise RuntimeError("Outcome knee label changed across identical battery folds")
            unique_validation[key] = f
    for dataset in sorted({f["dataset"] for f in unique_validation.values()}):
        rs = [f for f in unique_validation.values() if f["dataset"] == dataset]
        high = [f for f in rs if f["knee_eligible"] and f["future_knee"]]
        low = [f for f in rs if f["knee_eligible"] and not f["future_knee"]]
        census.append({"dataset": dataset, "distinct_validation_batteries": len(rs), "distinct_knee": len(high), "distinct_nonknee_eligible": len(low), "distinct_ineligible": sum(not f["knee_eligible"] for f in rs), "knee_median_soh100": float(np.median([f["soh100"] for f in high])) if high else float("nan"), "control_median_soh100": float(np.median([f["soh100"] for f in low])) if low else float("nan"), "knee_median_future_points": float(np.median([f["future_valid_points"] for f in high])) if high else float("nan"), "control_median_future_points": float(np.median([f["future_valid_points"] for f in low])) if low else float("nan")})
    cs, ds, ms = contrasts(rows)
    summary, gates, bootstrap = summarize(rows, cs, ds)
    exports = {"battery_error_regimes.csv": [{k: v for k, v in r.items() if not k.endswith("neighbor_indices")} for r in rows], "source_train_validation_regimes.csv": features, "train_reference_neighbors.csv": references, "train_only_thresholds.csv": thresholds, "shape_oracle.csv": oracles, "baseline_reproduction.csv": base_summary, "artifact_provenance.csv": provenance, "contrasts_per_fold_seed.csv": cs, "contrasts_per_domain.csv": ds, "matched_battery_pairs.csv": ms, "failure_summary.csv": summary, "cluster_adjusted_contrasts.csv": bootstrap}
    exports["distinct_battery_knee_census.csv"] = census
    for name, value in exports.items():
        write_csv(OUT / name, value)
    t1.write_json(OUT / "FAILURE_GATES.json", {"status": "AT_LEAST_ONE_CANDIDATE_PASSED" if any(g["status"] == "PASS" for g in gates) else "NO_CANDIDATE_PASSED", "gates": gates, "lock_sha256": t1.sha256_file(LOCK)})
    if not args.no_plots:
        from plot_f0_failure_audit import make_plots
        make_plots(rows, summary, cs)
    from report_f0_failure_audit import write_report
    write_report(summary, gates, bootstrap, oracles, base_summary, rows, thresholds)
    audit = {"status": "PASS", "experiment_completion": "COMPLETE", "failure_gate_status": "AT_LEAST_ONE_CANDIDATE_PASSED" if any(g["status"] == "PASS" for g in gates) else "NO_CANDIDATE_PASSED", "baseline_fold_seed_rows": len(base_summary), "primary_selected_predictions_recovered": 12, "primary_rows": sum(r["baseline"] == BASELINES[0] for r in rows), "primary_distinct_batteries": len({r["cluster_id"] for r in rows if r["baseline"] == BASELINES[0]}), "source_train_and_validation_regime_rows": len(features), "threshold_selection_uses_prediction_error": False, "neighborhood_reference_split": "source-train", "outer_test_evaluated": False, "new_model_architecture_trained": False, "pretrained_or_restart_baseline_new_fits": False, "existing_baseline_replayed": True, "checkpoint_artifact_count": len(list(OUT.rglob("*.pt"))), "lock_sha256": t1.sha256_file(LOCK), "runner_sha256": t1.sha256_file(Path(__file__)), "supporting_code_sha256": {name: t1.sha256_file(ROOT / "scripts" / name) for name in ["recover_f0_selected_predictions.py", "plot_f0_failure_audit.py", "report_f0_failure_audit.py", "run_t1_target_coordinate_matched.py", "run_t1_multiseed_within_domain.py"]}, "active_model_source_sha256": t1.sha256_file(ROOT / "src/models/n1_history_query/model.py"), "output_sha256": {name: t1.sha256_file(OUT / name) for name in exports}, "report_sha256": t1.sha256_file(ROOT / "reports/F0_STRONG_BASELINE_FAILURE_MODE_REPORT.md"), "figure_sha256": {str(p.relative_to(OUT)): t1.sha256_file(p) for p in (OUT / "figures").glob("*")}}
    if audit["checkpoint_artifact_count"]:
        raise RuntimeError("Unexpected checkpoint retained")
    t1.write_json(OUT / "F0_COMPLETION_AUDIT.json", audit)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
