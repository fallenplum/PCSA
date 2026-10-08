"""Sealed source-only loader, metrics, hashes, and completion verification."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m0_anchored_mamba2"
LOCK = ROOT / "configs/M0_ANCHORED_MAMBA2_LOCK.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SOURCE_FILES = ("src/models/m0_anchored_mamba2/model.py", "src/models/n1_history_query/model.py",
                "scripts/m0_common.py", "scripts/run_m0_anchored_mamba2.py",
                "scripts/audit_m0_anchored_mamba2.py", "scripts/prepare_m0_wsl_headers.py", "tests/test_m0_anchored_mamba2.py")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def module_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def code_hashes():
    return {path: sha(ROOT / path) for path in SOURCE_FILES}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def data_root():
    if os.environ.get("M0_DATA_ROOT"):
        return Path(os.environ["M0_DATA_ROOT"]).resolve()
    candidates = (ROOT / "data/paper_canonical_data_v1",
                  ROOT.parent / "battery-tsfm-bdtf-paper/data/paper_canonical_data_v1")
    for path in candidates:
        if (path / "corpus.npz").is_file(): return path
    raise RuntimeError("BLOCKED_CANONICAL_DATA_MISSING; set M0_DATA_ROOT")


def fit_stats(data, train):
    curves = data["cycle_curve_data"][train].astype(np.float32)
    physical = np.concatenate([data["soh_input"][train, ..., None], data["cycle_features"][train]], axis=-1).astype(np.float32)
    cm, cs = curves.mean(axis=(0, 1, 3)), curves.std(axis=(0, 1, 3))
    pm, ps = physical.mean(axis=(0, 1)), physical.std(axis=(0, 1))
    cs[cs < 1e-6] = 1; ps[ps < 1e-6] = 1
    return {"curve_mean": cm, "curve_std": cs, "physical_mean": pm, "physical_std": ps}


def load_fold(fold):
    if fold not in FOLDS: raise ValueError("sealed outer evaluation prohibited")
    root = data_root(); corpus = root / "corpus.npz"
    split_path = root / f"splits/li_lodo/{fold}.json"
    split = read_json(split_path)
    groups = {key: set(split[key]) for key in ("train", "val", "test")}
    if any(groups[a] & groups[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise RuntimeError("physical battery split overlap")
    with np.load(corpus, allow_pickle=False) as z:
        ids = z["battery_id"].astype(str)
        domains = z["canonical_dataset_id"].astype(str)
        chem = z["chemistry"].astype(str)
        li = set(ids[chem == "Li-ion"])
        if li != set.union(*groups.values()): raise RuntimeError("canonical split identity mismatch")
        indices = np.flatnonzero(np.isin(ids, list(groups["train"] | groups["val"])))
        if (domains[indices] == fold).any() or (chem[indices] != "Li-ion").any():
            raise RuntimeError("held-out target entered source indices")
        # NPZ decompression temporarily materializes a complete column. Only
        # these source indices survive; no test value is paired with its ID,
        # normalized, made into a Dataset, scored, plotted, or saved.
        keys = ("cycle_curve_data", "cycle_attn_mask", "soh_input", "cycle_features", "soh_trajectory", "trajectory_mask")
        data = {key: z[key][indices].copy() for key in keys}
        data["battery_id"] = ids[indices]; data["canonical_dataset_id"] = domains[indices]
    train = np.flatnonzero(np.isin(data["battery_id"], list(groups["train"])))
    val = np.flatnonzero(np.isin(data["battery_id"], list(groups["val"])))
    if not len(train) or not len(val): raise RuntimeError("empty source train/validation")
    if data["cycle_curve_data"].shape[1:] != (100, 4, 300): raise RuntimeError("curve shape contract mismatch")
    if not data["cycle_attn_mask"].astype(bool).all(): raise RuntimeError("canonical K100 inputs must be fully observed")
    data["trajectory_mask"] = data["trajectory_mask"].astype(bool)
    data["trajectory_mask"][:, :100] = False
    stats = fit_stats(data, train)
    lineage = {"fold": fold, "scope": "development_source_validation", "corpus_sha256": sha(corpus),
        "split_sha256": sha(split_path), "source_only_indices_sha256": array_hash(indices),
        "split_counts": {k: len(v) for k, v in groups.items()},
        "split_id_hashes": {k: ids_hash(v) for k, v in groups.items()},
        "source_domain_counts": {role: {d: int(np.sum(data["canonical_dataset_id"][idx] == d))
            for d in sorted(set(data["canonical_dataset_id"][idx]))} for role, idx in (("train", train), ("val", val))},
        "statistics": {k: v.tolist() for k, v in stats.items()},
        "statistics_sha256": {k: array_hash(v) for k, v in stats.items()},
        "statistics_fit": "source-train only", "outer_test_indexed": False, "eol_column_loaded": False,
        "npz_decompression": "whole columns temporarily decoded, source indices immediately copied, outer values never used",
        "raw_data_open_mode": "read-only", "persistent_fold_cache_written": False}
    return data, train, val, stats, lineage


class SourceDataset(Dataset):
    def __init__(self, data, indices, stats):
        self.data, self.indices, self.stats = data, np.asarray(indices), stats

    def __len__(self): return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item]); d, s = self.data, self.stats
        curves = d["cycle_curve_data"][i].astype(np.float32, copy=True)
        curves = (curves - s["curve_mean"][None, :, None]) / s["curve_std"][None, :, None]
        physical = np.concatenate([d["soh_input"][i, :, None], d["cycle_features"][i]], axis=-1).astype(np.float32)
        physical = (physical - s["physical_mean"]) / s["physical_std"]
        physical[:, 1:] = 0
        return {"curves": torch.from_numpy(curves), "physical": torch.from_numpy(physical),
            "cycle_mask": torch.from_numpy(d["cycle_attn_mask"][i].astype(bool)),
            "soh_prefix": torch.from_numpy(d["soh_input"][i].astype(np.float32)),
            "target": torch.from_numpy(d["soh_trajectory"][i].astype(np.float32)),
            "target_mask": torch.from_numpy(d["trajectory_mask"][i].astype(bool)),
            "source_index": i, "battery_id": str(d["battery_id"][i]), "dataset": str(d["canonical_dataset_id"][i])}


def batch_device(raw, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in raw.items()}


def metric_rows(pred, target, mask, ids, domains):
    rows = []
    for i, battery in enumerate(ids):
        actual = target[i].astype(np.float64) * 0.2 + 0.8
        error = (pred[i].astype(np.float64) - target[i]) * 0.2
        valid = mask[i].astype(bool) & (actual > 0.01); valid[:100] = False
        if not valid.any(): raise RuntimeError("source battery without valid future")
        ape = np.abs(error) / np.maximum(np.abs(actual), 0.01) * 100
        row = {"battery_id": str(battery), "dataset": str(domains[i]), "scope": "development_source_validation",
            "valid_points": int(valid.sum()), "mape_percent": float(ape[valid].mean()),
            "mae": float(np.abs(error[valid]).mean()), "rmse": float(np.sqrt(np.square(error[valid]).mean())),
            "signed_bias": float(error[valid].mean()), "relative_bias_percent": float((error[valid] / actual[valid]).mean() * 100)}
        for tau in (50, 100, 200):
            # Retain the historical T1 tau-index definition explicitly.
            j = 100 + tau
            row[f"tau{tau}_mape_percent"] = float(ape[j]) if valid[j] else None
        for name, lo, hi in (("h50", 100, 150), ("h100", 100, 200), ("h200", 100, 300),
                             ("h400", 100, 500), ("long", 500, 5000)):
            v = valid[lo:hi]; row[f"{name}_points"] = int(v.sum())
            row[f"{name}_mape_percent"] = float(ape[lo:hi][v].mean()) if v.any() else None
        rows.append(row)
    return rows


def summarize(rows):
    domain = {d: [r for r in rows if r["dataset"] == d] for d in sorted({r["dataset"] for r in rows})}
    risks = [float(np.mean([r["mape_percent"] for r in rs])) for rs in domain.values()]
    out = {"scope": "development_source_validation", "battery_count": len(rows), "dataset_count": len(domain),
        "dataset_macro_mape_percent": float(np.mean(risks)), "source_domain_risk_std_percent": float(np.std(risks)),
        "source_domain_risk_max_percent": max(risks), "per_domain_mape_percent": dict(zip(domain, risks))}
    for key in ("mae", "rmse", "signed_bias", "relative_bias_percent", "h50_mape_percent", "h100_mape_percent",
                "h200_mape_percent", "h400_mape_percent", "long_mape_percent"):
        means = [np.mean([r[key] for r in rs if r.get(key) is not None]) for rs in domain.values() if any(r.get(key) is not None for r in rs)]
        out[key] = float(np.mean(means)) if means else None
        out[key + "_battery_support"] = sum(r.get(key) is not None for r in rows)
    return out


def verify_complete(run: Path):
    marker = read_json(run / "COMPLETE.json")
    if marker.get("status") != "COMPLETE": raise RuntimeError("invalid completion status")
    for path, expected in marker["artifact_sha256"].items():
        if sha(run / path) != expected: raise RuntimeError(f"completion hash mismatch: {path}")
    manifest = read_json(run / "run_manifest.json")
    if manifest.get("checkpoint_artifacts_retained"):
        if sha(run / "selected_model.pt") != marker["selected_checkpoint_sha256"]:
            raise RuntimeError("selected checkpoint identity mismatch")
    if manifest["lock_sha256"] != sha(LOCK) or manifest["source_sha256"] != code_hashes():
        raise RuntimeError("completed fit belongs to a different protocol/source")
    if manifest["outer_test_accessed"] or manifest["status"] != "COMPLETE": raise RuntimeError("unsealed fit")
    metrics = read_json(run / "validation_metrics.json")
    with (run / "validation_per_battery.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len({r["battery_id"] for r in rows}) != len(rows): raise RuntimeError("duplicated validation battery")
    if ids_hash(r["battery_id"] for r in rows) != manifest["lineage"]["split_id_hashes"]["val"]:
        raise RuntimeError("validation physical IDs differ from sealed source split")
    if any(r["dataset"] == manifest["fold"] or r["scope"] != "development_source_validation" for r in rows):
        raise RuntimeError("held-out target entered validation artifact")
    risks = []
    for domain in sorted({r["dataset"] for r in rows}):
        risks.append(np.mean([float(r["mape_percent"]) for r in rows if r["dataset"] == domain]))
    if abs(float(np.mean(risks)) - metrics["dataset_macro_mape_percent"]) > 1e-9:
        raise RuntimeError("metric recomputation mismatch")
    return manifest, metrics
