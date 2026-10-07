"""F1 locked, group-disjoint within-dataset linear knee probes.

Forecasting models are only replayed to an existing selected epoch and must
have exactly the original state hash. No new forecasting run, checkpoint,
future input feature, or probe selection on source validation is allowed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import torch
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_t1_target_coordinate_matched as t1
import run_f0_strong_baseline_failure_audit as f0
from recover_f0_selected_predictions import original_root, read_csv

LOCK = ROOT / "configs/F1_KNEE_PREFIX_PREDICTABILITY_LOCK.json"
CFG = json.loads(LOCK.read_text(encoding="utf-8"))
OUT = ROOT / "results/f1_knee_prefix_predictability"
FAMILIES = CFG["probe_families"]
MAPS = CFG["feature_maps"]
LAMBDAS = CFG["regularization_grid"]
CAPTURED = {}


def log(stage, **kw):
    print(json.dumps({"stage": stage, **kw}, ensure_ascii=False), flush=True)


def array_hash(x):
    x = np.ascontiguousarray(x)
    d = hashlib.sha256()
    d.update(str(x.dtype).encode())
    d.update(str(x.shape).encode())
    d.update(x.tobytes())
    return d.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_lock():
    checks = {
        "F0_lock_unchanged": t1.sha256_file(f0.LOCK) == CFG["f0_lock_sha256"],
        "F0_labels_unchanged": t1.sha256_file(f0.OUT / "source_train_validation_regimes.csv") == CFG["f0_regimes_sha256"],
        "F0_function_unchanged": hashlib.sha256(inspect.getsource(f0.knee_features).encode()).hexdigest() == CFG["f0_label_function_sha256"],
        "F0_definition_exact": f0.CFG["knee"] == CFG["knee_definition_exact_copy"],
        "ratio_fixed_2": f0.CFG["knee"]["primary_slope_ratio"] == 2.0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Frozen label contract failed: {checks}")
    return checks


def build_cohort():
    checks = verify_lock()
    data, tr, va, split_path = t1.load_fold(CFG["cohort"]["source_asset_fold"])
    allowed = set(map(int, np.r_[tr, va]))
    rows = [r for r in read_csv(f0.OUT / "source_train_validation_regimes.csv")
            if r["fold"] == "HUST" and r["dataset"] == "ISU_ILCC"]
    val_groups = {re.search(r"_G(\d+)C", r["battery_id"]).group(1)
                  for r in rows if r["source_split"] == "val" and r["knee_eligible"] == "True"}
    manifest, retained = [], []
    for r in rows:
        idx = int(r["source_index"])
        if idx not in allowed or str(data["split"][idx]) not in ("train", "val"):
            raise RuntimeError("Forbidden target row in F1 cohort")
        if str(data["file_name"][idx]) != r["battery_id"]:
            raise RuntimeError("F0 battery identity mismatch")
        # Future arrays are accessed only here, to reproduce the frozen label.
        label = f0.knee_features(f0.real_soh(data["soh_trajectory"][idx]),
                                 data["trajectory_mask"][idx].astype(bool),
                                 f0.real_soh(data["soh_input"][idx, 99]))
        if (str(label["knee_eligible"]) != r["knee_eligible"]
                or str(label["future_knee"]) != r["future_knee"]):
            raise RuntimeError("F0 label recomputation mismatch")
        group = re.search(r"_G(\d+)C", r["battery_id"]).group(1)
        eligible = label["knee_eligible"]
        excluded = r["source_split"] == "train" and group in val_groups
        use = bool(eligible and not excluded)
        item = {"battery_id": r["battery_id"], "dataset": "ISU_ILCC", "source_index": idx,
                "original_source_split": r["source_split"], "filename_G_group": group,
                "knee_eligible": eligible, "future_knee": int(label["future_knee"]),
                "primary_probe_used": use,
                "exclusion_reason": "F0_ineligible" if not eligible else "shared_validation_G" if excluded else "",
                "soh100": float(label["soh100"])}
        manifest.append(item)
        if use:
            retained.append(item)
    retained.sort(key=lambda r: (r["original_source_split"] != "train", r["source_index"]))
    indices = np.asarray([r["source_index"] for r in retained])
    y = np.asarray([r["future_knee"] for r in retained], dtype=int)
    nt = sum(r["original_source_split"] == "train" for r in retained)
    groups = np.asarray([r["filename_G_group"] for r in retained])
    if np.bincount(y[:nt], minlength=2).tolist() != CFG["cohort"]["known_group_disjoint_train_class_counts"]:
        raise RuntimeError("Locked train support mismatch")
    if np.bincount(y[nt:], minlength=2).tolist() != CFG["cohort"]["known_ISU_validation_class_counts"]:
        raise RuntimeError("Locked validation support mismatch")
    if set(groups[:nt]) & set(groups[nt:]):
        raise RuntimeError("Group contamination")
    if not data["cycle_attn_mask"][indices].all():
        raise RuntimeError("Unexpected prefix missingness: do not silently impute")
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1729)
                  .split(np.zeros((nt, 1)), y[:nt], groups[:nt]))
    partition_rows = []
    for j, (a, b) in enumerate(splits):
        if set(groups[a]) & set(groups[b]):
            raise RuntimeError("Inner group contamination")
        for p in b:
            partition_rows.append({"inner_fold": j, "battery_id": retained[p]["battery_id"],
                                   "filename_G_group": groups[p], "future_knee": int(y[p])})
    t1.write_csv(OUT / "cohort_all_ISU_source_rows.csv", manifest)
    t1.write_csv(OUT / "cohort_probe_rows.csv", retained)
    t1.write_csv(OUT / "inner_group_partitions.csv", partition_rows)
    t1.write_json(OUT / "COHORT_AUDIT.json", {"status": "PASS", "checks": checks,
        "lock_sha256": t1.sha256_file(LOCK), "train_count": nt, "validation_count": len(y)-nt,
        "train_class_counts": np.bincount(y[:nt], minlength=2).tolist(),
        "validation_class_counts": np.bincount(y[nt:], minlength=2).tolist(),
        "train_G_groups": len(set(groups[:nt])), "validation_G_groups": len(set(groups[nt:])),
        "removed_shared_G_eligible_train_count": sum(r["exclusion_reason"] == "shared_validation_G" for r in manifest),
        "source_split_sha256": t1.sha256_file(split_path), "outer_test_rows_indexed": False,
        "label_recomputation_exact": True, "future_fields_used_as_probe_inputs": False,
        "filename_G_semantics": "conservative dependence guard; physical interpretation not asserted"})
    return data, indices, retained, y, nt, splits


def metrics(y, score, family):
    prob = expit(score)
    return {"AUROC": float(roc_auc_score(y, score)),
            "AP": float(average_precision_score(y, score)),
            "balanced_accuracy": float(balanced_accuracy_score(y, score >= 0)),
            "Brier": float(brier_score_loss(y, prob)),
            "Brier_interpretation": "uncalibrated sigmoid score" if family == "RidgeClassifier" else "logistic probability"}


class LinearMaps:
    """Train-only exact linear span and its leading PCA32 subspace.

    Standardization and eigenspace are recomputed inside each inner split.
    Centered test vectors outside the training span contribute zero to any
    L2-regularized linear predictor, so this is not a feature approximation.
    """
    def __init__(self, x, state):
        self.x = x
        self.state = state
        self.cache = {}

    def transform(self, train, test, mapping, add_state=False):
        key = (tuple(train), tuple(test))
        if key not in self.cache:
            n, p = len(train), self.x.shape[1]
            gram = np.zeros((n, n), dtype=np.float64)
            cross = np.zeros((len(test), n), dtype=np.float64)
            for start in range(0, p, 4096):
                a = np.asarray(self.x[train, start:start+4096], dtype=np.float64)
                b = np.asarray(self.x[test, start:start+4096], dtype=np.float64)
                mean = a.mean(0)
                std = np.maximum(a.std(0), 1e-6)
                a = (a-mean)/std/np.sqrt(p)
                b = (b-mean)/std/np.sqrt(p)
                gram += a @ a.T
                cross += b @ a.T
            ev, u = np.linalg.eigh(gram)
            good = np.flatnonzero(ev > max(1e-12, float(ev.max())*1e-10))[::-1]
            ev, u = ev[good], u[:, good]
            if not len(ev):
                raise RuntimeError("No usable prefix variance")
            a = u*np.sqrt(ev)[None, :]
            b = (cross @ u)/np.sqrt(ev)[None, :]
            reconstructed = a @ a.T
            rel_error = float(np.linalg.norm(reconstructed-gram)/max(np.linalg.norm(gram), 1e-12))
            if rel_error > 1e-8:
                raise RuntimeError(f"Linear-span numerical audit failed: {rel_error}")
            self.cache[key] = (a, b, rel_error)
        a, b, error = self.cache[key]
        if mapping == "PCA32_LINEAR_SPAN":
            a, b = a[:, :32], b[:, :32]
        if add_state:
            s = np.asarray(self.state[train], dtype=float).reshape(-1, 1)
            v = np.asarray(self.state[test], dtype=float).reshape(-1, 1)
            mean, std = s.mean(0), np.maximum(s.std(0), 1e-6)
            a = np.column_stack([a, (s-mean)/std])/np.sqrt(2)
            b = np.column_stack([b, (v-mean)/std])/np.sqrt(2)
        return a, b, error


def fit_linear(a, y, b, family, strength):
    if family == "RidgeClassifier":
        model = RidgeClassifier(alpha=strength, class_weight="balanced", solver="cholesky")
    else:
        model = LogisticRegression(C=1/strength, class_weight="balanced", solver="lbfgs",
                                   max_iter=2000, tol=1e-8, random_state=1729)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(a, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError("Linear probe did not converge; do not accept unfinished fit")
    return model.decision_function(b).astype(float)


def probe_feature(name, x, cohort, y, nt, splits, context="STATIC", seed=0):
    state = np.asarray([r["soh100"] for r in cohort])
    maps = LinearMaps(x, state)
    specs = [(m, False) for m in MAPS]
    if name in ("RAW_native", "H0_pooled", "H0_tokens"):
        specs.append(("PCA32_LINEAR_SPAN", True))
    outputs = []
    for mapping, add_state in specs:
        for family in FAMILIES:
            key = f"{context}__seed{seed}__{name}__{mapping}__state{int(add_state)}__{family}"
            path = OUT / "probes" / f"{key}.json"
            if path.is_file():
                old = read_json(path)
                if old["lock_sha256"] == t1.sha256_file(LOCK) and old["feature_sha256"] == array_hash(x) and old["runner_sha256"] == t1.sha256_file(Path(__file__)):
                    outputs.append(old)
                    continue
            trials, oofs = [], {}
            for strength in LAMBDAS:
                oof = np.full(nt, np.nan)
                aucs = []
                for j, (train, val) in enumerate(splits):
                    a, b, error = maps.transform(train, val, mapping, add_state)
                    score = fit_linear(a, y[train], b, family, strength)
                    oof[val] = score
                    auc = float(roc_auc_score(y[val], score)) if len(set(y[val])) == 2 else None
                    if auc is not None:
                        aucs.append(auc)
                    trials.append({"lambda": strength, "inner_fold": j, "AUROC": auc,
                                   "AP": float(average_precision_score(y[val], score)),
                                   "train_count": len(train), "validation_count": len(val),
                                   "linear_dimensions": a.shape[1], "gram_reconstruction_relative_error": error})
                if not np.isfinite(oof).all() or not aucs:
                    raise RuntimeError("Invalid locked inner CV partition support")
                oofs[strength] = (float(np.mean(aucs)), oof)
            # Mean inner-fold AUC, strongest regularization when tied.
            best_mean = max(r[0] for r in oofs.values())
            selected = max(l for l in LAMBDAS if abs(oofs[l][0]-best_mean) <= 1e-12)
            a, b, error = maps.transform(np.arange(nt), np.arange(nt, len(y)), mapping, add_state)
            score = fit_linear(a, y[:nt], b, family, selected)
            result = {"key": key, "feature": name, "mapping": mapping, "explicit_SOH100": add_state,
                      "family": family, "encoder_context": context, "encoder_seed": seed,
                      "selected_lambda": selected, "selected_inner_mean_AUROC": best_mean,
                      "inner_OOF_AUROC": float(roc_auc_score(y[:nt], oofs[selected][1])),
                      "inner_OOF_AP": float(average_precision_score(y[:nt], oofs[selected][1])),
                      "validation_metrics": metrics(y[nt:], score, family),
                      "validation_battery_ids": [r["battery_id"] for r in cohort[nt:]],
                      "validation_labels": y[nt:].tolist(), "validation_scores": score.tolist(),
                      "validation_probabilities": expit(score).tolist(),
                      "train_battery_ids": [r["battery_id"] for r in cohort[:nt]],
                      "selected_inner_OOF_scores": oofs[selected][1].tolist(), "inner_CV_trials": trials,
                      "native_feature_dimensions": x.shape[1], "linear_dimensions": a.shape[1],
                      "gram_reconstruction_relative_error": error, "feature_sha256": array_hash(x),
                      "lock_sha256": t1.sha256_file(LOCK), "runner_sha256": t1.sha256_file(Path(__file__)),
                      "validation_used_in_selection": False, "status": "COMPLETE"}
            t1.write_json(path, result)
            log("F1_PROBE", key=key, AUROC=result["validation_metrics"]["AUROC"], selected_lambda=selected)
            outputs.append(result)
    return outputs


def recover_model(fold, seed, device):
    prior = original_root(fold, seed)
    manifest = read_json(prior / "run_manifest.json")
    if manifest["status"] != "COMPLETE" or manifest["outer_test_accessed"]:
        raise RuntimeError("Ineligible existing H0")
    original_evaluate = t1.evaluate_cell
    def wrapped(model, loader, dev, cell):
        result = original_evaluate(model, loader, dev, cell)
        CAPTURED["model"] = model  # No extra DataLoader iterator or RNG draw.
        return result
    dest = OUT / "recovery"
    t1.evaluate_cell = wrapped
    try:
        replay = t1.train_cell(fold, "A1_true_anchor", seed, device, dest,
                               epochs_override=int(manifest["best_epoch"]))
    finally:
        t1.evaluate_cell = original_evaluate
    model = CAPTURED.pop("model")
    run = dest / "A1_true_anchor" / fold / f"seed{seed}"
    oldrows = {r["battery_id"]: r for r in read_csv(prior / "validation_per_battery.csv")}
    newrows = read_csv(run / "validation_per_battery.csv")
    diff = max(abs(float(r["mape_percent"])-float(oldrows[r["battery_id"]]["mape_percent"])) for r in newrows)
    checks = {"initial_hash_exact": replay["initial_model_state_hash"] == manifest["initial_model_state_hash"],
              "selected_hash_exact": replay["selected_model_state_hash"] == manifest["selected_model_state_hash"],
              "selected_epoch_exact": replay["best_epoch"] == manifest["best_epoch"],
              "training_orders_exact": read_json(run / "training_order_hashes.json")["epochs"] == read_json(prior / "training_order_hashes.json")["epochs"][:manifest["best_epoch"]],
              "validation_identity_exact": set(oldrows) == {r["battery_id"] for r in newrows},
              "validation_MAPE_exact": diff <= 1e-8}
    gate = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "fold": fold, "seed": seed, "replayed_epochs": manifest["best_epoch"],
            "selected_state_sha256": replay["selected_model_state_hash"],
            "max_validation_MAPE_difference_pp": diff,
            "original_manifest_sha256": t1.sha256_file(prior / "run_manifest.json"),
            "original_run": str(prior.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_saved": False, "new_forecasting_selection": False}
    t1.write_json(run / "RECOVERY_GATE.json", gate)
    if gate["status"] != "PASS":
        raise RuntimeError(f"Original selected model identity failed: {gate}")
    model.eval()
    model.requires_grad_(False)
    log("F1_FROZEN_H0_EXACT", fold=fold, seed=seed, selected_hash=gate["selected_state_sha256"])
    return model, gate


def prefix_latents(model, fold, seed, cohort_data, indices, cohort, device, gate):
    own_data, own_train, _, _ = t1.load_fold(fold)
    stats = t1.n1.fit_stats(own_data, own_train)
    del own_data
    before = t1.tensor_state_hash(model)
    pooled, tokens = [], []
    with torch.no_grad():
        for chunk in np.array_split(indices, max(1, int(np.ceil(len(indices)/32)))):
            # Feature construction never reads trajectory, EOL, or label fields.
            curves = cohort_data["cycle_curve_data"][chunk].astype(np.float32)
            curves = (curves-stats["curve_mean"][None, None, :, None])/stats["curve_std"][None, None, :, None]
            physical = np.zeros((len(chunk), 100, 3), dtype=np.float32)
            physical[:, :, 0] = (cohort_data["soh_input"][chunk]-stats["physical_mean"][0])/stats["physical_std"][0]
            mask = torch.from_numpy(cohort_data["cycle_attn_mask"][chunk].astype(bool)).to(device)
            output = model(torch.from_numpy(curves).to(device), torch.from_numpy(physical).to(device), mask)
            weight = mask.to(output.history.dtype).unsqueeze(-1)
            p = (output.history*weight).sum(1)/weight.sum(1).clamp_min(1.)
            # Verify exact original direct decoder input, not a new readout.
            if not torch.equal(model.direct_head(p), output.trajectory_queries):
                raise RuntimeError("Pooled feature is not the original direct-head input")
            pooled.append(p.cpu().numpy())
            tokens.append((output.history*weight).cpu().numpy().reshape(len(chunk), -1))
    p, h = np.concatenate(pooled), np.concatenate(tokens)
    after = t1.tensor_state_hash(model)
    if before != after or after != gate["selected_state_sha256"]:
        raise RuntimeError("Frozen model state changed")
    dest = OUT / "features" / fold / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "frozen_pooled_features.npz", pooled=p,
                        battery_id=np.asarray([r["battery_id"] for r in cohort]),
                        source_split=np.asarray([r["original_source_split"] for r in cohort]))
    t1.write_json(dest / "FEATURE_AUDIT.json", {"status": "PASS", "fold": fold, "seed": seed,
        "selected_state_sha256": before, "state_before_after_exact": True,
        "input_fields": ["cycle_curve_data[:,:100]", "soh_input[:,:100]", "cycle_attn_mask[:,:100]"],
        "future_input_fields": [], "probe_cohort_source_fold": "HUST", "cohort_dataset": "ISU_ILCC",
        "encoder_exposed_to_ISU_future_training_or_selection_labels": fold != "ISU_ILCC",
        "pooled_shape": list(p.shape), "token_shape": list(h.shape),
        "pooled_feature_sha256": array_hash(p), "token_feature_sha256": array_hash(h),
        "pooled_artifact_sha256": t1.sha256_file(dest / "frozen_pooled_features.npz"),
        "full_tokens_saved": False, "raw_inputs_saved": False, "checkpoint_saved": False,
        "original_normalization_fold": fold, "normalization_stats_sha256": {k: array_hash(v) for k, v in stats.items()},
        "direct_head_input_identity_verified": True, "lock_sha256": t1.sha256_file(LOCK)})
    return p, h


def dataset_only_control():
    allrows = read_csv(f0.OUT / "source_train_validation_regimes.csv")
    predictions, summaries = [], []
    for fold in f0.CFG["folds"]:
        rows = [r for r in allrows if r["fold"] == fold and r["knee_eligible"] == "True"]
        domains = sorted({r["dataset"] for r in rows})
        prior = {}
        for domain in domains:
            train = [r for r in rows if r["dataset"] == domain and r["source_split"] == "train"]
            prior[domain] = (sum(r["future_knee"] == "True" for r in train)+1)/(len(train)+2)
        val = [r for r in rows if r["source_split"] == "val"]
        for r in val:
            predictions.append({"fold": fold, "dataset": r["dataset"], "battery_id": r["battery_id"],
                                "future_knee": int(r["future_knee"] == "True"),
                                "dataset_only_probability": prior[r["dataset"]]})
        for domain in ["POOLED"] + domains:
            used = val if domain == "POOLED" else [r for r in val if r["dataset"] == domain]
            yy = np.asarray([int(r["future_knee"] == "True") for r in used])
            score = np.asarray([prior[r["dataset"]] for r in used])
            summaries.append({"fold": fold, "dataset": domain, "count": len(used),
                "positive": int(yy.sum()), "negative": int(len(yy)-yy.sum()),
                "AUROC": float(roc_auc_score(yy, score)) if len(set(yy)) == 2 else None,
                "AP": float(average_precision_score(yy, score)) if len(set(yy)) == 2 else None,
                "status": "ESTIMABLE" if len(set(yy)) == 2 else "SINGLE_CLASS_OR_EMPTY"})
    t1.write_csv(OUT / "dataset_only_predictions.csv", predictions)
    t1.write_csv(OUT / "dataset_only_metrics.csv", summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "static", "latent"], default="all")
    parser.add_argument("--contexts", nargs="+", default=["ISU_ILCC", "HUST", "RWTH", "MATR"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    t1.write_json(OUT / "ENVIRONMENT.json", {"sklearn": sklearn.__version__, "numpy": np.__version__,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "runner_sha256": t1.sha256_file(Path(__file__)), "lock_sha256": t1.sha256_file(LOCK),
        "started_at": time.time(), "forecasting_architecture_changed": False})
    data, indices, cohort, y, nt, splits = build_cohort()
    dataset_only_control()
    state = f0.real_soh(data["soh_input"][indices])
    if args.phase in ("all", "static"):
        for name, x in [("SOH100", state[:, 99:100]), ("SOH_prefix", state),
                        ("RAW_native", data["cycle_curve_data"][indices, :, :3].astype(np.float32).reshape(len(indices), -1))]:
            probe_feature(name, x, cohort, y, nt, splits)
    if args.phase in ("all", "latent"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for fold in args.contexts:
            if fold not in [CFG["primary_context"]["encoder_fold"]]+CFG["in_source_contexts"]:
                raise RuntimeError("Unregistered encoder context")
            for seed in CFG["seeds"]:
                done = OUT / "features" / fold / f"seed{seed}" / "CONTEXT_COMPLETE.json"
                if done.is_file():
                    d = read_json(done)
                    if d["lock_sha256"] == t1.sha256_file(LOCK) and d["runner_sha256"] == t1.sha256_file(Path(__file__)) and all(t1.sha256_file(OUT / v["path"]) == v["sha256"] for v in d["probe_artifacts"]):
                        log("F1_CONTEXT_REUSE", fold=fold, seed=seed)
                        continue
                model, gate = recover_model(fold, seed, device)
                pooled, tokens = prefix_latents(model, fold, seed, data, indices, cohort, device, gate)
                del model
                torch.cuda.empty_cache()
                result = []
                for name, x in [("H0_pooled", pooled), ("H0_tokens", tokens)]:
                    result.extend(probe_feature(name, x, cohort, y, nt, splits, fold, seed))
                t1.write_json(done, {"status": "COMPLETE", "fold": fold, "seed": seed,
                    "lock_sha256": t1.sha256_file(LOCK), "runner_sha256": t1.sha256_file(Path(__file__)),
                    "probe_artifacts": [{"path": "probes/"+r["key"]+".json", "sha256": t1.sha256_file(OUT / "probes" / (r["key"]+".json"))} for r in result]})
                del pooled, tokens, result
                gc.collect()
    log("F1_REQUESTED_PHASE_COMPLETE", phase=args.phase)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
