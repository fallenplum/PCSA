"""Finalize and pair the completed N10 fits against exact H0D0 reuse."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/n10_variance_optimal_anchor"
LOCK = ROOT / "configs/N10_VARIANCE_OPTIMAL_ANCHOR_LOCK.json"
H0 = ROOT / "results/saed3r_h1d0_parammatch_multiseed/summary_per_cell_fold_seed.csv"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mean(x: list[float]) -> float:
    return float(np.mean(np.asarray(x, dtype=np.float64)))


def boot(x: list[float], seed: int = 20261008, n: int = 20000) -> list[float]:
    a = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    return [float(np.quantile(a[idx].mean(axis=1), 0.025)), float(np.quantile(a[idx].mean(axis=1), 0.975))]


def stat(x: list[float]) -> dict[str, object]:
    return {"n": len(x), "mean_gain_pp": mean(x), "std_gain_pp": float(np.std(x, ddof=1)), "positive_count": int(sum(v > 0 for v in x)), "bootstrap95_ci_pp": boot(x)}


def main() -> None:
    n10 = rows(OUT / "summary_per_fold_seed.csv")
    h0 = { (r["fold"], int(r["seed"])): r for r in rows(H0) if r.get("cell") == "H0D0" }
    expected = {(f, s) for f in FOLDS for s in SEEDS}
    if len(n10) != 12 or {(r["fold"], int(r["seed"])) for r in n10} != expected or any(r["status"] != "COMPLETE" for r in n10):
        raise SystemExit("N10 fit coverage/status gate failed")
    if set(h0) != expected:
        raise SystemExit("H0D0 control coverage gate failed")
    paired = []
    for r in n10:
        k = (r["fold"], int(r["seed"])); c = h0[k]
        if r["initial_model_state_hash"] != c["initial_model_state_hash"]:
            raise SystemExit(f"initial hash mismatch {k}")
        paired.append({"fold": k[0], "seed": k[1], "h0_mape_percent": float(c["dataset_macro_mape_percent"]), "l1_mape_percent": float(r["dataset_macro_mape_percent"]), "gain_pp": float(c["dataset_macro_mape_percent"]) - float(r["dataset_macro_mape_percent"]), "initial_hash_match": True})
    gains = [float(r["gain_pp"]) for r in paired]
    by_seed = {str(s): stat([float(r["gain_pp"]) for r in paired if int(r["seed"]) == s]) for s in SEEDS}
    by_fold = {f: stat([float(r["gain_pp"]) for r in paired if r["fold"] == f]) for f in FOLDS}
    payload = {
        "protocol": "N10_VARIANCE_OPTIMAL_ANCHOR_SCREEN",
        "lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        "n10_summary_sha256": hashlib.sha256((OUT / "summary_per_fold_seed.csv").read_bytes()).hexdigest(),
        "h0_control": str(H0.relative_to(ROOT)), "initial_state_hash_all_12_match": True,
        "paired_rows": paired, "mean_l1_mape_percent": mean([float(r["l1_mape_percent"]) for r in paired]),
        "mean_h0_mape_percent": mean([float(r["h0_mape_percent"]) for r in paired]),
        "paired_gain": stat(gains), "by_seed": by_seed, "by_fold": by_fold,
        "gate": {
            "mean_gain_at_least_0p03_pp": mean(gains) >= 0.03,
            "positive_pairs_at_least_9_of_12": sum(v > 0 for v in gains) >= 9,
            "all_seed_mean_gains_positive": all(v["mean_gain_pp"] > 0 for v in by_seed.values()),
            "all_fold_mean_gains_positive": all(v["mean_gain_pp"] > 0 for v in by_fold.values()),
        },
    }
    (OUT / "paired_analysis.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "N10_COMPLETION.json").write_text(json.dumps({"status": "COMPLETE", "protocol": payload["protocol"], "folds": list(FOLDS), "seeds": list(SEEDS), "parameter_count": [807652], "outer_test_accessed": False, "fit_count": 12, "initial_state_hash_all_12_match": True, "gate": payload["gate"], "lock_sha256": payload["lock_sha256"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "paired_gain": payload["paired_gain"], "gate": payload["gate"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
