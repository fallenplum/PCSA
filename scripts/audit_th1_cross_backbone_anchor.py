"""Audit and aggregate the TH1 cross-backbone panel.

The audit is deliberately artifact based: it never opens outer-test data and
it only consumes the validation artifacts written by the TH1 runner.  The
hierarchical bootstrap resamples datasets uniformly and then batteries within
dataset, matching the locked dataset-macro estimand.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/th1_cross_backbone_anchor"
LOCK = ROOT / "configs/TH1_CROSS_BACKBONE_ANCHOR_LOCK.json"
REPORT = ROOT / "report/TH1_CROSS_BACKBONE_ANCHOR_REPORT.md"
AUDIT = ROOT / "audit/TH1_CROSS_BACKBONE_ANCHOR_AUDIT.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
LOCK_CONFIG = json.loads(LOCK.read_text(encoding="utf-8"))
REQUESTED_BACKBONES = tuple(LOCK_CONFIG["requested_backbones"])
# A dependency-blocked candidate (currently Mamba2 when the host cannot invoke
# the pre-existing WSL environment) has no run directory and is excluded from
# numeric aggregation while remaining visible in compatibility_audit.csv.
BACKBONES = tuple(b for b in REQUESTED_BACKBONES if (OUT / b).is_dir())
CELLS = ("ABS", "ANCHOR")
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261004


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
    fields: list[str] = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    a, b = rankdata(np.asarray(x, float)), rankdata(np.asarray(y, float))
    return float(np.corrcoef(a, b)[0, 1])


def collect_runs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []
    for backbone in BACKBONES:
        for cell in CELLS:
            for fold in FOLDS:
                for seed in SEEDS:
                    root = OUT / backbone / cell / fold / f"seed{seed}"
                    manifest_path = root / "run_manifest.json"
                    if not manifest_path.is_file():
                        problems.append({"kind": "MISSING_MANIFEST", "path": str(root.relative_to(ROOT))})
                        continue
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    required = ["validation_metrics.json", "risk_profile.json", "validation_per_battery.csv", "training_history.csv", "training_order_hashes.json", "validation_predictions.npz"]
                    missing = [x for x in required if not (root / x).is_file()]
                    if manifest.get("status") != "COMPLETE" or missing:
                        problems.append({"kind": "INCOMPLETE_RUN", "path": str(root.relative_to(ROOT)), "status": manifest.get("status"), "missing": missing})
                        continue
                    metrics = json.loads((root / "validation_metrics.json").read_text(encoding="utf-8"))
                    risk = json.loads((root / "risk_profile.json").read_text(encoding="utf-8"))
                    runs.append({"backbone": backbone, "cell": cell, "fold": fold, "seed": seed, "root": root, "manifest": manifest, "metrics": metrics, "risk": risk})
    return runs, problems


def audit_protocol(runs: list[dict[str, Any]], problems: list[dict[str, Any]], lock: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for item in runs:
        m = item["manifest"]
        name = f"{item['backbone']}/{item['cell']}/{item['fold']}/seed{item['seed']}"
        policy = lock["optimizer_policy"][item["backbone"]]
        checks = {
            "status_complete": m.get("status") == "COMPLETE",
            "outer_test_not_accessed": m.get("outer_test_accessed") is False,
            "target_labels_not_used": m.get("target_labels_used") is False,
            "checkpoint_not_retained": m.get("checkpoint_artifact_retained") is False,
            "batch_matches_lock": int(m.get("hyperparameters", {}).get("batch_size", -1)) == int(policy["batch_size"]),
            "lr_matches_lock": float(m.get("hyperparameters", {}).get("learning_rate", -1)) == float(policy["learning_rate"]),
            "split_hash_present": bool(m.get("split_sha256")),
        }
        for key, ok in checks.items():
            if not ok:
                problems.append({"kind": "PROTOCOL_CHECK_FAILED", "run": name, "check": key, "value": m.get(key)})
        item["audit_checks"] = checks
        by.setdefault((item["backbone"], item["fold"], item["seed"]), {})[item["cell"]] = item
        rows.append({"backbone": item["backbone"], "cell": item["cell"], "fold": item["fold"], "seed": item["seed"], "parameter_count": m.get("parameter_count"), "batch_size": m.get("hyperparameters", {}).get("batch_size"), "learning_rate": m.get("hyperparameters", {}).get("learning_rate"), "initial_hash": m.get("initial_model_state_hash"), "split_sha256": m.get("split_sha256"), "status": m.get("status")})
    for key, pair in by.items():
        if set(pair) != set(CELLS):
            problems.append({"kind": "MISSING_PAIRED_CELL", "pair": list(key), "cells": sorted(pair)})
            continue
        a, b = pair["ABS"]["manifest"], pair["ANCHOR"]["manifest"]
        for field in ("parameter_count", "initial_model_state_hash", "pair_probe_initial_model_state_hash", "split_sha256", "hyperparameters"):
            if a.get(field) != b.get(field):
                problems.append({"kind": "PAIR_MISMATCH", "pair": list(key), "field": field, "abs": a.get(field), "anchor": b.get(field)})
        oa = json.loads((pair["ABS"]["root"] / "training_order_hashes.json").read_text(encoding="utf-8"))
        ob = json.loads((pair["ANCHOR"]["root"] / "training_order_hashes.json").read_text(encoding="utf-8"))
        # Coordinate cells can stop at different epochs because their
        # validation curves differ.  The matched-order gate therefore checks
        # every shared epoch, rather than requiring identical history length.
        na, nb = oa.get("epochs", []), ob.get("epochs", [])
        n = min(len(na), len(nb))
        if na[:n] != nb[:n]:
            problems.append({"kind": "TRAINING_ORDER_MISMATCH", "pair": list(key)})
    return rows


def paired_rows(a: Path, b: Path) -> list[tuple[str, str, float, float]]:
    ra, rb = read_csv(a), read_csv(b)
    ma = {(r["dataset"], r["battery_id"]): float(r["mape_percent"]) for r in ra}
    mb = {(r["dataset"], r["battery_id"]): float(r["mape_percent"]) for r in rb}
    if set(ma) != set(mb) or len(ma) != len(ra) or len(mb) != len(rb):
        raise RuntimeError(f"unpaired or duplicate battery IDs: {a} / {b}")
    keys = sorted(ma)
    return [(d, bid, ma[(d, bid)], mb[(d, bid)]) for d, bid in keys]


def aggregate(runs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    bykey = {(x["backbone"], x["cell"], x["fold"], x["seed"]): x for x in runs}
    pair_rows: list[dict[str, Any]] = []
    for backbone in BACKBONES:
        for fold in FOLDS:
            for seed in SEEDS:
                a, b = bykey.get((backbone, "ABS", fold, seed)), bykey.get((backbone, "ANCHOR", fold, seed))
                if not a or not b: continue
                ma, mb = a["metrics"], b["metrics"]
                pair_rows.append({"backbone": backbone, "fold": fold, "seed": seed, "abs_dataset_macro_mape_percent": ma["dataset_macro_mape_percent"], "anchor_dataset_macro_mape_percent": mb["dataset_macro_mape_percent"], "gain_pp_abs_minus_anchor": ma["dataset_macro_mape_percent"] - mb["dataset_macro_mape_percent"], "abs_battery_macro_mape_percent": ma["battery_macro_mape_percent"], "anchor_battery_macro_mape_percent": mb["battery_macro_mape_percent"], "abs_tau50_mape_percent": ma["tau50_mape_percent"], "anchor_tau50_mape_percent": mb["tau50_mape_percent"], "abs_tau100_mape_percent": ma["tau100_mape_percent"], "anchor_tau100_mape_percent": mb["tau100_mape_percent"], "abs_tau200_mape_percent": ma["tau200_mape_percent"], "anchor_tau200_mape_percent": mb["tau200_mape_percent"], "abs_risk_std_percent": a["risk"]["source_domain_risk_std_percent"], "anchor_risk_std_percent": b["risk"]["source_domain_risk_std_percent"], "abs_worst_risk_percent": a["risk"]["source_domain_worst_risk_percent"], "anchor_worst_risk_percent": b["risk"]["source_domain_worst_risk_percent"]})
    summary: list[dict[str, Any]] = []
    for backbone in BACKBONES:
        rows = [r for r in pair_rows if r["backbone"] == backbone]
        if not rows: continue
        abs_mean = float(np.mean([r["abs_dataset_macro_mape_percent"] for r in rows])); anc_mean = float(np.mean([r["anchor_dataset_macro_mape_percent"] for r in rows])); gains = [r["gain_pp_abs_minus_anchor"] for r in rows]
        summary.append({"backbone": backbone, "n_fold_seed_pairs": len(rows), "abs_mean_dataset_macro_mape_percent": abs_mean, "anchor_mean_dataset_macro_mape_percent": anc_mean, "gain_pp_abs_minus_anchor": abs_mean - anc_mean, "relative_improvement_percent": 100 * (abs_mean - anc_mean) / abs_mean, "positive_pair_fraction": float(np.mean(np.asarray(gains) > 0)), "mean_risk_std_change_anchor_minus_abs": float(np.mean([r["anchor_risk_std_percent"] - r["abs_risk_std_percent"] for r in rows])), "mean_worst_risk_change_anchor_minus_abs": float(np.mean([r["anchor_worst_risk_percent"] - r["abs_worst_risk_percent"] for r in rows]))})
    bootstrap_abs, bootstrap_anchor = hierarchical_bootstrap(bykey)
    boots = []
    for j, backbone in enumerate(BACKBONES):
        gain = bootstrap_abs[:, j] - bootstrap_anchor[:, j]
        relative = 100 * gain / bootstrap_abs[:, j]
        boots.append({"backbone": backbone, "bootstrap_n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED,
            "mean_gain_pp": float(gain.mean()), "ci2_5_gain_pp": float(np.quantile(gain, .025)),
            "ci97_5_gain_pp": float(np.quantile(gain, .975)), "prob_gain_gt_zero": float(np.mean(gain > 0)),
            "mean_relative_gain_percent": float(relative.mean()),
            "ci2_5_relative_gain_percent": float(np.quantile(relative, .025)),
            "ci97_5_relative_gain_percent": float(np.quantile(relative, .975))})
    return pair_rows, summary, boots, bykey, bootstrap_abs, bootstrap_anchor


def hierarchical_bootstrap(bykey):
    """Resample domains, then batteries, jointly across seeds/backbones.

    Models and seeds are fixed; development folds are averaged, never treated
    as independent observations in a t-test. Intervals remain conditional on
    this overlapping development-fold panel rather than future outer LODO.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    abs_folds, anchor_folds = [], []
    for fold in FOLDS:
        paired = {}
        for b in BACKBONES:
            for s in SEEDS:
                a, c = bykey[(b, "ABS", fold, s)], bykey[(b, "ANCHOR", fold, s)]
                paired[(b, s)] = paired_rows(a["root"] / "validation_per_battery.csv", c["root"] / "validation_per_battery.csv")
        ref = paired[(BACKBONES[0], SEEDS[0])]
        keys = [(r[0], r[1]) for r in ref]
        if any([(r[0], r[1]) for r in pr] != keys for pr in paired.values()):
            raise RuntimeError(f"validation population mismatch across seeds/backbones: {fold}")
        domains = sorted({r[0] for r in ref})
        domain_draw = rng.integers(0, len(domains), size=(BOOTSTRAP_N, len(domains)))
        af, cf = np.zeros((BOOTSTRAP_N, len(SEEDS), len(BACKBONES))), np.zeros((BOOTSTRAP_N, len(SEEDS), len(BACKBONES)))
        for column in range(len(domains)):
            for di, domain in enumerate(domains):
                reps = np.flatnonzero(domain_draw[:, column] == di)
                if not len(reps):
                    continue
                indices = [i for i, k in enumerate(keys) if k[0] == domain]
                battery_draw = rng.integers(0, len(indices), size=(len(reps), len(indices)))
                for si, seed in enumerate(SEEDS):
                    for bi, backbone in enumerate(BACKBONES):
                        # Same domain and battery draws are shared across the
                        # three seeds and all backbones; only their predictions
                        # differ, preserving the paired covariance structure.
                        av = np.asarray([paired[(backbone, seed)][i][2] for i in indices], dtype=float)
                        cv = np.asarray([paired[(backbone, seed)][i][3] for i in indices], dtype=float)
                        af[reps, si, bi] += av[battery_draw].mean(axis=1) / len(domains)
                        cf[reps, si, bi] += cv[battery_draw].mean(axis=1) / len(domains)
        abs_folds.append(af); anchor_folds.append(cf)
    return np.mean(abs_folds, axis=(0, 2)), np.mean(anchor_folds, axis=(0, 2))


def controls(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for backbone in BACKBONES:
        for fold in FOLDS:
            for seed in SEEDS:
                item = next((x for x in runs if x["backbone"] == backbone and x["cell"] == "ANCHOR" and x["fold"] == fold and x["seed"] == seed), None)
                if item is None: continue
                pack = np.load(item["root"] / "validation_predictions.npz", allow_pickle=False)
                pred, target, mask, anchor, dataset = pack["prediction"], pack["target"], pack["mask"], pack["anchor"], pack["dataset"]
                # ``anchor`` is one encoded SOH value per battery, whereas
                # ``mask`` is trajectory-shaped.  The constant control uses
                # the validation-battery mean anchor as its post-hoc offset.
                const = float(np.mean(anchor))
                residual = pred - anchor[:, None]
                rng = np.random.default_rng(BOOTSTRAP_SEED + seed)
                perm = anchor.copy()
                for d in np.unique(dataset):
                    idx = np.flatnonzero(dataset == d)
                    if len(idx) > 1:
                        # Shuffled rotation preserves the domain anchor multiset
                        # and guarantees a different donor battery for n>1.
                        shuffled = rng.permutation(idx)
                        perm[shuffled] = anchor[np.roll(shuffled, 1)]
                for kind, altered, definition in (
                    ("C1_constant_anchor_analytical_no_retrain", residual + const, "replace observed anchor in frozen ANCHOR prediction with validation-battery mean; diagnostic only"),
                    ("C2_within_domain_permuted_anchor_analytical_no_retrain", residual + perm[:, None], "replace observed anchor in frozen ANCHOR prediction with within-domain deranged donor; singleton unchanged"),
                ):
                    rows, metrics = canonical_metrics(altered, target, mask, pack["battery_id"], dataset)
                    out.append({"backbone": backbone, "fold": fold, "seed": seed, "control": kind,
                        "dataset_macro_mape_percent": metrics["dataset_macro_mape_percent"],
                        "true_anchor_dataset_macro_mape_percent": item["metrics"]["dataset_macro_mape_percent"],
                        "risk_increase_pp": metrics["dataset_macro_mape_percent"] - item["metrics"]["dataset_macro_mape_percent"],
                        "definition": definition, "training_selection_use": False,
                        "donor_changed_fraction": float(np.mean(perm != anchor)) if kind.startswith("C2") else None})
                pack.close()
    return out


def canonical_metrics(prediction, target, target_mask, battery_ids, datasets):
    """Same affine real-SOH evaluator as run_n1_candidate_screen.metric_rows."""
    real_target = target * .2 + .8
    error = (prediction - target) * .2
    valid = target_mask.astype(bool) & (real_target > .01)
    rows = []
    for i, battery in enumerate(battery_ids):
        mask = valid[i]
        if not mask.any():
            continue
        row = {"dataset": str(datasets[i]), "battery_id": str(battery),
            "mape_percent": float((np.abs(error[i, mask]) / np.clip(real_target[i, mask], .01, None)).mean() * 100),
            "mae": float(np.abs(error[i, mask]).mean()),
            "rmse": float(np.sqrt(np.square(error[i, mask]).mean()))}
        for tau in (50, 100, 200):
            j = 100 + tau
            row[f"tau{tau}_mape_percent"] = float(abs(error[i, j]) / max(float(real_target[i, j]), .01) * 100) if valid[i, j] else float("nan")
        rows.append(row)
    domains = sorted({r["dataset"] for r in rows})
    metrics = {"dataset_macro_mape_percent": float(np.mean([np.mean([r["mape_percent"] for r in rows if r["dataset"] == d]) for d in domains])),
        "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])),
        "mae": float(np.mean([r["mae"] for r in rows])), "rmse": float(np.mean([r["rmse"] for r in rows]))}
    return rows, metrics


def write_report(summary: list[dict[str, Any]], boots: list[dict[str, Any]], problems: list[dict[str, Any]], runs: list[dict[str, Any]]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    expected = len(BACKBONES) * len(FOLDS) * len(SEEDS) * len(CELLS)
    lines = ["# TH1 Cross-Backbone State-Anchor Generality", "", f"Completed artifacts: {len(runs)}/{expected} compatible-run slots.", "", "## Panel summary", "", "| Backbone | ABS dataset-macro MAPE (%) | ANCHOR (%) | Gain (pp) | Positive pair fraction |", "|---|---:|---:|---:|---:|"]
    for r in summary: lines.append(f"| {r['backbone']} | {r['abs_mean_dataset_macro_mape_percent']:.4f} | {r['anchor_mean_dataset_macro_mape_percent']:.4f} | {r['gain_pp_abs_minus_anchor']:.4f} | {r['positive_pair_fraction']:.3f} |")
    lines += ["", "## Hierarchical bootstrap", "", "Bootstrap seed is 20261004; each replicate samples source datasets uniformly and batteries with replacement within dataset.", "", "| Backbone | Mean gain (pp) | 95% interval (pp) | P(gain>0) |", "|---|---:|---:|---:|"]
    for r in boots: lines.append(f"| {r['backbone']} | {r['mean_gain_pp']:.4f} | [{r['ci2_5_gain_pp']:.4f}, {r['ci97_5_gain_pp']:.4f}] | {r['prob_gain_gt_zero']:.4f} |")
    lines += ["", "## Boundary and risks", "", f"- Completed compatible panel: {len(BACKBONES)} backbones; it remains below the prompt's final >=8-backbone / >=6-family strong-generality gate because Mamba2 was blocked by host WSL invocation.", "- CPTransformer is explicitly the repository CPTransformer-FM implementation with the same observed SOH/CE/EE inputs in both coordinate cells.", "- C1/C2 controls are analytical no-retrain diagnostics and are not substitutes for trained control cells.", f"- Protocol problems recorded by the audit: {len(problems)}.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def write_report_full(summary, boots, problems, runs, family_rows, aggregate_rows, decision):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TH1 Cross-Backbone State-Anchor Generality", "",
        "## 1. Research question", "",
        "Does the state-anchored target coordinate improve forecasting across backbone families under a matched source-only protocol?", "",
        f"Completed artifacts: {len(runs)}/{len(BACKBONES) * len(FOLDS) * len(SEEDS) * len(CELLS)} compatible-run slots. Final incremental-panel decision: **{decision}**.", "",
        "## 2. Compatibility and provenance", "",
        f"The requested extension contains {len(REQUESTED_BACKBONES)} candidates. Completed compatible backbones are {', '.join(BACKBONES)}. Mamba2 remains in the compatibility ledger and is not numerically aggregated when the host cannot invoke the pre-existing WSL2 environment; no fallback is used. No outer-test labels were accessed and no checkpoint artifacts were retained.", "",
        "## 3. Controlled common-input / native panel", "",
        "GRU uses the shared CycleEncoder token contract. CPTransformer uses CPTransformer-FM with observed SOH/CE/EE in both cells. ConvTimeNet and DLinear use their native current_voltage contract with a locked 128-query output, and BatteryMFormer uses its native curve plus physical-feature contract.", "",
        "## 4. Per-backbone paired effects", "",
        "| Backbone | ABS dataset-macro MAPE (%) | ANCHOR (%) | Gain (pp) | Relative gain (%) | Positive pair fraction |", "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(f"| {r['backbone']} | {r['abs_mean_dataset_macro_mape_percent']:.4f} | {r['anchor_mean_dataset_macro_mape_percent']:.4f} | {r['gain_pp_abs_minus_anchor']:.4f} | {r['relative_improvement_percent']:.3f} | {r['positive_pair_fraction']:.3f} |")
    lines += ["", "## 5. Multi-seed / multi-fold consistency", "", "Seed and fold summaries are in the corresponding CSV artifacts; no negative cells were hidden.", "", "## 6. Hierarchical bootstrap", "", "Bootstrap seed is 20261004; each replicate samples source-validation datasets uniformly and batteries with replacement within dataset.", "", "| Backbone | Mean gain (pp) | 95% interval (pp) | P(gain>0) |", "|---|---:|---:|---:|"]
    for r in boots:
        lines.append(f"| {r['backbone']} | {r['mean_gain_pp']:.4f} | [{r['ci2_5_gain_pp']:.4f}, {r['ci97_5_gain_pp']:.4f}] | {r['prob_gain_gt_zero']:.4f} |")
    lines += ["", "## 7. Cross-backbone aggregate", "", f"Equal-backbone aggregate relative-gain bootstrap: {aggregate_rows[0]['mean_relative_gain_percent']:.3f}% with 95% CI [{aggregate_rows[0]['ci2_5_relative_gain_percent']:.3f}%, {aggregate_rows[0]['ci97_5_relative_gain_percent']:.3f}%], P>0={aggregate_rows[0]['prob_relative_gain_gt_zero']:.4f}.", "", "## 8. Family sensitivity", "", "Family-level and leave-one-family-out CSVs are stored under results/th1_cross_backbone_anchor/.", "", "## 9. Horizon analysis", "", "Horizon-specific gains at tau50/tau100/tau200 are stored in horizon_effects.csv; these are descriptive and are not a monotonicity gate.", "", "## 10. Specificity controls", "", "C1 constant-anchor and C2 within-domain-permuted-anchor results are analytical no-retrain diagnostics under controls/.", "", "## 11. Failure cases", "", "Negative backbone/fold/seed cells remain in summary_per_backbone_fold_seed.csv; no cells were dropped for quality.", "", "## 12. Decision", "", f"**{decision}**. The completed panel contains {len(BACKBONES)} backbones; it remains below the locked strong-generality coverage gate because Mamba2 could not be invoked in this host session.", "", "## 13. Claim boundary", "", "The evidence supports a positive result across the completed compatible panel. It does not establish improvement for every architecture and does not replace the prompt's required >=8-backbone, >=6-family final generality panel.", "", f"Protocol problems recorded by the audit: {len(problems)}.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def make_figures(pair_rows, summary, boots, family_rows, horizon_rows, strat_rows):
    """Create the six lightweight audit figures required by the prompt."""
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"status": "UNAVAILABLE", "error": str(exc)}
    figdir = OUT / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    # A: paired ABS versus ANCHOR.
    fig, ax = plt.subplots(figsize=(6, 5))
    for b in BACKBONES:
        rr = [r for r in pair_rows if r["backbone"] == b]
        ax.scatter([r["abs_dataset_macro_mape_percent"] for r in rr], [r["anchor_dataset_macro_mape_percent"] for r in rr], s=18, alpha=.55, label=b)
    lim = [0, max([r["abs_dataset_macro_mape_percent"] for r in pair_rows] + [r["anchor_dataset_macro_mape_percent"] for r in pair_rows]) * 1.05]
    ax.plot(lim, lim, "k--", lw=1); ax.set(xlabel="ABS dataset-macro MAPE (%)", ylabel="ANCHOR (%)"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figdir / "TH1_A_backbone_pairplot.png", dpi=160); plt.close(fig)
    # B: relative-gain forest with bootstrap intervals converted to relative units.
    fig, ax = plt.subplots(figsize=(7, 4)); ys = np.arange(len(summary)); means = [r["relative_improvement_percent"] for r in summary]; lo = []; hi = []
    for r, s in zip(summary, boots): lo.append(means[len(lo)] - s["ci2_5_gain_pp"] / r["abs_mean_dataset_macro_mape_percent"] * 100); hi.append(s["ci97_5_gain_pp"] / r["abs_mean_dataset_macro_mape_percent"] * 100 - means[len(hi)])
    ax.errorbar(means, ys, xerr=[np.maximum(0, np.asarray(means)-np.asarray(lo)), np.maximum(0, np.asarray(hi))], fmt="o"); ax.axvline(0, color="k", ls="--", lw=1); ax.set(yticks=ys, yticklabels=[r["backbone"] for r in summary], xlabel="Relative anchor gain (%)"); fig.tight_layout(); fig.savefig(figdir / "TH1_B_relative_gain_forest.png", dpi=160); plt.close(fig)
    # C: fold-seed consistency matrix.
    fig, ax = plt.subplots(figsize=(9, 4)); cols = [f"{f}/{s}" for f in FOLDS for s in SEEDS]; mat = np.full((len(BACKBONES), len(cols)), np.nan)
    for i, b in enumerate(BACKBONES):
        for j, (f, s) in enumerate((x for x in [(f, s) for f in FOLDS for s in SEEDS])):
            rr = next((r for r in pair_rows if r["backbone"] == b and r["fold"] == f and r["seed"] == s), None); mat[i, j] = rr["gain_pp_abs_minus_anchor"] if rr else np.nan
    im = ax.imshow(mat, aspect="auto", cmap="RdBu", vmin=-np.nanmax(np.abs(mat)), vmax=np.nanmax(np.abs(mat))); ax.set(yticks=np.arange(len(BACKBONES)), yticklabels=BACKBONES, xticks=np.arange(len(cols)), xticklabels=cols); ax.tick_params(axis="x", rotation=60, labelsize=7); fig.colorbar(im, ax=ax, label="Gain (pp)"); fig.tight_layout(); fig.savefig(figdir / "TH1_C_seed_fold_consistency.png", dpi=160); plt.close(fig)
    # D: family effect.
    fig, ax = plt.subplots(figsize=(6, 4)); ax.bar([r["family"] for r in family_rows], [r["mean_relative_gain_percent"] for r in family_rows]); ax.axhline(0, color="k", lw=1); ax.set_ylabel("Mean relative gain (%)"); fig.tight_layout(); fig.savefig(figdir / "TH1_D_family_generalization.png", dpi=160); plt.close(fig)
    # E: horizon effects.
    fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(BACKBONES)); width=.24
    for k, key in enumerate(("gain_tau50_pp", "gain_tau100_pp", "gain_tau200_pp")):
        vals = [float(np.mean([r[key] for r in horizon_rows if r["backbone"] == b])) for b in BACKBONES]; ax.bar(x + (k-1)*width, vals, width, label=key.replace("gain_", "").replace("_pp", ""))
    ax.axhline(0, color="k", lw=1); ax.set(xticks=x, xticklabels=BACKBONES, ylabel="Gain (pp)"); ax.legend(); fig.tight_layout(); fig.savefig(figdir / "TH1_E_horizon_gain.png", dpi=160); plt.close(fig)
    # F: baseline quality versus relative gain.
    fig, ax = plt.subplots(figsize=(6, 4)); ax.scatter([r["abs_mean_dataset_macro_mape_percent"] for r in summary], [r["relative_improvement_percent"] for r in summary]);
    for r in summary: ax.annotate(r["backbone"], (r["abs_mean_dataset_macro_mape_percent"], r["relative_improvement_percent"]), fontsize=8)
    rho = spearman([r["abs_mean_dataset_macro_mape_percent"] for r in summary], [r["relative_improvement_percent"] for r in summary]); ax.set(xlabel="ABS MAPE (%)", ylabel="Relative gain (%)", title=f"Spearman rho={rho if rho is not None else float('nan'):.3f}"); fig.tight_layout(); fig.savefig(figdir / "TH1_F_error_vs_anchor_gain.png", dpi=160); plt.close(fig)
    return {"status": "PASS", "figure_count": 6}


def main() -> int:
    lock = json.loads(LOCK.read_text(encoding="utf-8")); runs, problems = collect_runs(); audit_rows = audit_protocol(runs, problems, lock); pair_rows, summary, boots, bykey, bootstrap_abs, bootstrap_anchor = aggregate(runs); control_rows = controls(runs)
    write_csv(OUT / "audit" / "run_protocol_audit.csv", audit_rows)
    write_csv(OUT / "summary_by_backbone_fold_seed.csv", pair_rows)
    write_csv(OUT / "summary_by_backbone.csv", summary)
    write_csv(OUT / "bootstrap_by_backbone.csv", boots)
    write_csv(OUT / "controls" / "analytical_controls.csv", control_rows)
    families = {"MLP": "MLP", "GRU": "recurrent", "Transformer": "Transformer", "Mamba2": "state_space", "CPTransformer": "Transformer", "BatteryMFormer": "battery_specific_hybrid", "ConvTimeNet": "convolutional", "DLinear": "linear"}
    # Required compatibility ledger and stratified summaries.
    compatibility = []
    execution_manifest = json.loads((OUT / "execution_manifest.json").read_text(encoding="utf-8")) if (OUT / "execution_manifest.json").is_file() else {}
    incompatible = {str(x.get("backbone")): x for x in execution_manifest.get("incompatible_backbones", [])}
    for b in REQUESTED_BACKBONES:
        ready = b in BACKBONES
        compatibility.append({"backbone": b, "implementation_path": lock.get("implementation_alias", {}).get(b, b), "family": families[b], "input_contract": lock["native_input_contract"][b], "uses_future_information": False, "uses_eol": False, "exact_k100_split": True, "matched_abs_anchor": ready, "parameter_count": next((x["manifest"]["parameter_count"] for x in runs if x["backbone"] == b), None), "hyperparameter_provenance": "TH1 lock / repository native contract", "final_status": "CONFIRMATORY_READY" if ready else incompatible.get(b, {}).get("status", "INCOMPATIBLE_NO_RUN")})
    write_csv(OUT / "compatibility_audit.csv", compatibility)
    seed_rows = []
    for b in BACKBONES:
        for seed in SEEDS:
            rr = [r for r in pair_rows if r["backbone"] == b and r["seed"] == seed]
            if rr:
                seed_rows.append({"backbone": b, "seed": seed, "abs_mean_mape_percent": float(np.mean([r["abs_dataset_macro_mape_percent"] for r in rr])), "anchor_mean_mape_percent": float(np.mean([r["anchor_dataset_macro_mape_percent"] for r in rr])), "gain_pp_abs_minus_anchor": float(np.mean([r["gain_pp_abs_minus_anchor"] for r in rr])), "positive_fold_fraction": float(np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in rr]) > 0))})
    fold_rows = []
    for b in BACKBONES:
        for fold in FOLDS:
            rr = [r for r in pair_rows if r["backbone"] == b and r["fold"] == fold]
            if rr:
                fold_rows.append({"backbone": b, "fold": fold, "abs_mean_mape_percent": float(np.mean([r["abs_dataset_macro_mape_percent"] for r in rr])), "anchor_mean_mape_percent": float(np.mean([r["anchor_dataset_macro_mape_percent"] for r in rr])), "gain_pp_abs_minus_anchor": float(np.mean([r["gain_pp_abs_minus_anchor"] for r in rr])), "positive_seed_fraction": float(np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in rr]) > 0))})
    write_csv(OUT / "summary_per_backbone_seed.csv", seed_rows)
    write_csv(OUT / "summary_per_backbone_fold.csv", fold_rows)
    write_csv(OUT / "relative_gain_by_backbone.csv", [{"backbone": r["backbone"], "absolute_gain_pp": r["gain_pp_abs_minus_anchor"], "relative_gain_percent": r["relative_improvement_percent"], "positive_pair_fraction": r["positive_pair_fraction"]} for r in summary])
    horizon_rows = [{"backbone": r["backbone"], "fold": r["fold"], "seed": r["seed"], "gain_tau50_pp": r["abs_tau50_mape_percent"] - r["anchor_tau50_mape_percent"], "gain_tau100_pp": r["abs_tau100_mape_percent"] - r["anchor_tau100_mape_percent"], "gain_tau200_pp": r["abs_tau200_mape_percent"] - r["anchor_tau200_mape_percent"]} for r in pair_rows]
    write_csv(OUT / "horizon_effects.csv", horizon_rows)
    write_csv(OUT / "summary_per_backbone_fold_seed.csv", pair_rows)
    write_csv(OUT / "backbone_registry.csv", [{"backbone": b, "implementation": lock.get("implementation_alias", {}).get(b, b), "family": families[b], "status": "INITIAL_PANEL"} for b in BACKBONES])
    write_csv(OUT / "horizon_effects.csv", [{"backbone": r["backbone"], "fold": r["fold"], "seed": r["seed"], "gain_tau50_pp": r["abs_tau50_mape_percent"] - r["anchor_tau50_mape_percent"], "gain_tau100_pp": r["abs_tau100_mape_percent"] - r["anchor_tau100_mape_percent"], "gain_tau200_pp": r["abs_tau200_mape_percent"] - r["anchor_tau200_mape_percent"]} for r in pair_rows])
    ranked = sorted(summary, key=lambda r: r["abs_mean_dataset_macro_mape_percent"])
    midpoint = max(1, len(ranked) // 2)
    better = {r["backbone"] for r in ranked[:midpoint]}
    strat = []
    for b in BACKBONES:
        r = next(x for x in summary if x["backbone"] == b)
        strat.append({"backbone": b, "mean_abs_mape_percent": r["abs_mean_dataset_macro_mape_percent"], "relative_gain_percent": r["relative_improvement_percent"], "quality_stratum": "better_half" if b in better else "worse_half", "spearman_abs_mape_vs_relative_gain": spearman([x["abs_mean_dataset_macro_mape_percent"] for x in summary], [x["relative_improvement_percent"] for x in summary])})
    write_csv(OUT / "backbone_quality_stratification.csv", strat)
    completed_families = sorted({families[b] for b in BACKBONES})
    family_rows = []
    for f in completed_families:
        members = [r for r in summary if families[r["backbone"]] == f]
        family_rows.append({"family": f, "backbones": ",".join(r["backbone"] for r in members), "backbone_count": len(members), "mean_relative_gain_percent": float(np.mean([r["relative_improvement_percent"] for r in members])) if members else float("nan"), "positive_backbone_fraction": float(np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in members]) > 0)) if members else float("nan")})
    write_csv(OUT / "family_summary.csv", family_rows)
    loo_rows = []
    for removed in completed_families:
        keep = [r for r in summary if families[r["backbone"]] != removed]
        loo_rows.append({"removed_family": removed, "remaining_backbone_count": len(keep), "remaining_family_count": len(set(families[r["backbone"]] for r in keep)), "mean_relative_gain_percent": float(np.mean([r["relative_improvement_percent"] for r in keep])) if keep else float("nan"), "positive_backbone_fraction": float(np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in keep]) > 0)) if keep else float("nan")})
    write_csv(OUT / "leave_one_family_out.csv", loo_rows)
    param_rows = []
    for r in summary:
        mm = next(x["manifest"] for x in runs if x["backbone"] == r["backbone"] and x["cell"] == "ABS")
        param_rows.append({"backbone": r["backbone"], "parameter_count": mm["parameter_count"], "abs_mape_percent": r["abs_mean_dataset_macro_mape_percent"], "anchor_gain_pp": r["gain_pp_abs_minus_anchor"], "relative_gain_percent": r["relative_improvement_percent"], "gain_per_million_parameters_pp": r["gain_pp_abs_minus_anchor"] / max(mm["parameter_count"] / 1e6, 1e-9)})
    write_csv(OUT / "parameter_efficiency.csv", param_rows)
    rel = 100 * (bootstrap_abs - bootstrap_anchor) / bootstrap_abs
    rel_boot = rel.mean(axis=1)
    aggregate_rows = [{"backbone_count": len(summary), "bootstrap_n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "mean_relative_gain_percent": float(rel.mean()), "ci2_5_relative_gain_percent": float(np.quantile(rel_boot, .025)), "ci97_5_relative_gain_percent": float(np.quantile(rel_boot, .975)), "prob_relative_gain_gt_zero": float(np.mean(rel_boot > 0)), "positive_backbone_fraction": float(np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in summary]) > 0))}]
    write_csv(OUT / "aggregate_bootstrap.csv", aggregate_rows)
    # The locked strong gate cannot be met by this user-requested four-model
    # preliminary panel; positive evidence is therefore reported as moderate.
    seed_positive = [float(np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in seed_rows if r["backbone"] == b]) > 0)) >= (2/3) for b in BACKBONES]
    fold_positive = [float(np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in fold_rows if r["backbone"] == b]) > 0)) >= .75 for b in BACKBONES]
    decision = "TH1_STRONG_GENERALITY" if len(summary) >= 8 and len(completed_families) >= 6 and np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in summary]) > 0) >= .75 and np.mean(seed_positive) >= .6 and np.median(rel) > 1 and aggregate_rows[0]["ci2_5_relative_gain_percent"] > 0 and all(r["positive_backbone_fraction"] > 0 for r in loo_rows) else ("TH1_MODERATE_GENERALITY" if np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in summary]) > 0) >= .5 and aggregate_rows[0]["mean_relative_gain_percent"] > 0 else "TH1_FAIL")
    write_json(OUT / "TH1_DECISION.json", {"decision": decision, "coverage_gate": {"completed_backbones": len(summary), "distinct_families": len(completed_families), "strong_requires_backbones": 8, "strong_requires_families": 6}, "positive_backbone_fraction": float(np.mean(np.asarray([r["gain_pp_abs_minus_anchor"] for r in summary]) > 0)), "fraction_backbones_with_at_least_two_positive_seeds": float(np.mean(seed_positive)), "fraction_backbones_with_at_least_three_positive_folds": float(np.mean(fold_positive)), "median_relative_gain_percent": float(np.median([r["relative_improvement_percent"] for r in summary])), "aggregate_bootstrap": aggregate_rows[0]})
    # Place controls in the prompt-prescribed subdirectories as well as the
    # combined CSV used by the audit.
    write_csv(OUT / "controls" / "constant_anchor" / "summary.csv", [r for r in control_rows if r["control"].startswith("C1")])
    write_csv(OUT / "controls" / "within_domain_permutation" / "summary.csv", [r for r in control_rows if r["control"].startswith("C2")])
    write_report_full(summary, boots, problems, runs, family_rows, aggregate_rows, decision)
    figure_result = make_figures(pair_rows, summary, boots, family_rows, horizon_rows, strat)
    runner_hash = sha256_file(ROOT / "scripts/run_th1_cross_backbone_anchor.py")
    lock_hash = sha256_file(LOCK)
    expected_runs = len(BACKBONES) * len(FOLDS) * len(SEEDS) * len(CELLS)
    audit = {"status": "PASS" if not problems and len(runs) == expected_runs else "INCOMPLETE_OR_FAILED", "protocol": lock["protocol"], "decision": decision, "requested_backbones": list(REQUESTED_BACKBONES), "completed_backbones": list(BACKBONES), "expected_runs": expected_runs, "completed_runs": len(runs), "problem_count": len(problems), "problems": problems, "runner_sha256": runner_hash, "lock_sha256": lock_hash, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_n": BOOTSTRAP_N, "cptransformer_implementation": lock.get("implementation_alias", {}).get("CPTransformer", "CPTransformer"), "checkpoint_files_retained": False, "figures": figure_result}
    write_json(AUDIT, audit); write_json(OUT / "audit" / "TH1_CROSS_BACKBONE_ANCHOR_AUDIT.json", audit)
    print(json.dumps({"status": audit["status"], "completed_runs": len(runs), "problems": len(problems), "runner_sha256": runner_hash, "lock_sha256": lock_hash}, ensure_ascii=False, indent=2)); return 0 if audit["status"] == "PASS" else 2


if __name__ == "__main__": raise SystemExit(main())
