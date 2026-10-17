"""SMHT source-only IO. Never reconstruct corpora or construct outer loaders."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
REPORT = ROOT/"report/smht"
PACKAGE = ROOT/"experiment_packages/smht_v0_1"
TASKS = [dict(outer_fold=a, inner_holdout=b) for a, b in
         [("HUST", "ISU_ILCC"), ("ISU_ILCC", "MATR"), ("RWTH", "Stanford_2"), ("MATR", "Tongji")]]
VARIANTS = ("F_QUERY", "F_DENSE", "H0", "H_FULL", "F_WIDE_DENSE")
SEEDS = (42, 2024)
PARENT_SHA = "01439623d7a1065cfbcce8bb04c6bf8fcff9fe63"
DESIGN_LOCK = ROOT/"configs/SMHT_DESIGN_LOCK.json"
EXECUTION_LOCK = ROOT/"configs/SMHT_EXECUTION_LOCK.json"
OUT = ROOT/"results/smht/S0"
STATE = ROOT/".cache/smht/S0"


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def array_sha(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def ids_sha(ids):
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Empty evidence table")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)


def state_sha(module):
    value = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value.update(name.encode()); value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def source_hashes():
    """All new scientific scripts/tests/configs plus local import dependencies."""
    paths = set((ROOT/"src/models/smht").glob("*.py"))
    paths.update((ROOT/"scripts").glob("*smht*.py"))
    paths.update((ROOT/"tests").glob("test_smht*.py"))
    paths.update(p for p in PACKAGE.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".md"))
    paths.update(ROOT/p for p in ("src/models/__init__.py", "src/models/n1_history_query/__init__.py",
                 "src/models/n1_history_query/model.py", "configs/N46_E02_EXECUTION_LOCK.json",
                 "configs/N46_EXECUTION_LOCK.json", "configs/SMHT_DESIGN_LOCK.json"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths) if p.is_file()}


def run_path(variant, task, sd):
    return OUT/variant/taskname(task)/f"seed{sd}"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_execution_registration():
    lock = read_json(EXECUTION_LOCK)
    if lock["source_sha256"] != source_hashes() or lock["design_sha256"] != sha(DESIGN_LOCK):
        raise ValueError("SMHT registered source/design identity changed")
    receipt = read_json(REPORT/"EXECUTION_REMOTE_RECEIPT.json")
    if receipt.get("remote_verified") is not True or receipt["execution_lock_sha256"] != sha(EXECUTION_LOCK):
        raise ValueError("SMHT execution lock has no verified remote preregistration")
    return lock


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def taskname(task):
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


class SourceTask:
    """Reuse N14's exact role rule with registered N46 IDs and scalers.

    NPZ decompresses a whole column temporarily. Only registered source rows
    survive; outer targets and EOL columns are never retained or evaluated.
    P0 opens future arrays only for source-train. Inner future access is an
    explicit separate operation guarded by all-model-selection completion.
    """
    def __init__(self, task):
        self.task = task
        choices = ([Path(os.environ["PCSA_N46_CORPUS_CACHE"])] if os.environ.get("PCSA_N46_CORPUS_CACHE") else [])
        choices += [ROOT/"cache/fold_corpora", ROOT.parent/"_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora"]
        base = next((p for p in choices if (p/f"{task['outer_fold']}.npz").is_file()), None)
        if base is None:
            raise FileNotFoundError("BLOCKED_EXISTING_FOLD_CACHE_MISSING_NO_REBUILD")
        self.path = base/f"{task['outer_fold']}.npz"
        contract = read_json(ROOT/"configs/N46_E02_EXECUTION_LOCK.json")["source_contracts"][taskname(task)]
        if sha(self.path) != contract["corpus_sha256"]:
            raise ValueError("Registered N46 corpus identity changed")
        self.contract = contract
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in contract["source_train_statistics"].items()}
        with np.load(self.path, allow_pickle=False) as pack:
            split_all = pack["split"].astype(str)
            self.keep = np.flatnonzero(np.isin(split_all, ["train", "val"]))
            self.ids = pack["file_name"][self.keep].astype(str)
            self.domains = pack["canonical_dataset_id"][self.keep].astype(str)
            split = split_all[self.keep]
            if np.any(split == "test") or np.any(self.domains == task["outer_fold"]):
                raise ValueError("Outer domain survived source pruning")
            unseen = self.domains == task["inner_holdout"]
            self.indices = {"train": np.flatnonzero((split == "train") & ~unseen),
                            "val": np.flatnonzero((split == "val") & ~unseen), "inner": np.flatnonzero(unseen)}
            self.prefix = pack["soh_input"][self.keep].astype(np.float32)
            self.observed = pack["cycle_attn_mask"][self.keep].astype(bool) & np.isfinite(self.prefix)
            if self.prefix.shape[1] != 100 or not self.observed.all():
                raise ValueError("Incomplete K100 observations; no sample removal allowed")
            for role, ix in self.indices.items():
                if not len(ix) or sorted(self.ids[ix]) != contract["roles"][role]["ids"]:
                    raise ValueError(f"Registered N14/N46 ID mismatch: {role}")
            groups = [set(self.ids[ix]) for ix in self.indices.values()]
            if any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
                raise ValueError("Physical battery role overlap")
            train_global = self.keep[self.indices["train"]]
            # Recompute the original statistics with its original FP32 order.
            curves = pack["cycle_curve_data"][train_global].astype(np.float32)
            features = pack["cycle_features"][self.keep].astype(np.float32)
            physical = np.concatenate([self.prefix[..., None], features], axis=-1).astype(np.float32)
            train_physical = physical[self.indices["train"]]
            actual = {"curve_mean": curves.mean(axis=(0, 1, 3)), "curve_std": curves.std(axis=(0, 1, 3)),
                      "physical_mean": train_physical.mean(axis=(0, 1)), "physical_std": train_physical.std(axis=(0, 1))}
            for key in ("curve_std", "physical_std"):
                actual[key][actual[key] < 1e-6] = 1.
            if not all(np.array_equal(actual[k], self.stats[k]) for k in actual):
                raise ValueError("Original N46 source scaler mismatch")
        self.standardized = ((self.prefix-self.stats["physical_mean"][0])/self.stats["physical_std"][0]).astype(np.float32)
        self.labels_read_for_roles = []

    def role(self, role, include_future=True, all_source_selections_complete=False):
        if role not in self.indices:
            raise ValueError("No outer/test role is supported")
        if role == "inner" and include_future and not all_source_selections_complete:
            raise ValueError("Inner labels sealed until all S0 model selections complete")
        ix = self.indices[role]
        result = {"standardized_soh": torch.from_numpy(self.standardized[ix].copy()),
                  "encoded_prefix": torch.from_numpy(self.prefix[ix].copy()),
                  "observed": torch.from_numpy(self.observed[ix].copy()),
                  "source_index": torch.from_numpy(ix.copy()),
                  "ids": self.ids[ix].tolist(), "domains": self.domains[ix].tolist()}
        if include_future:
            with np.load(self.path, allow_pickle=False) as pack:
                global_ix = self.keep[ix]
                result["target"] = torch.from_numpy(pack["soh_trajectory"][global_ix, 100:5000].astype(np.float32))
                result["mask"] = torch.from_numpy(pack["trajectory_mask"][global_ix, 100:5000].astype(bool))
            self.labels_read_for_roles.append(role)
        return result

    def audit(self):
        return {"task": self.task, "corpus_path": str(self.path), "corpus_sha256": sha(self.path),
                "roles": {r: {"count": len(ix), "id_sha256": ids_sha(self.ids[ix])} for r, ix in self.indices.items()},
                "source_scaler_exactly_matches_N46": True,
                "source_statistics": {k: v.tolist() for k, v in self.stats.items()},
                "all_K100_visible": bool(self.observed.all()), "outer_rows_retained": 0,
                "inner_labels_read": "inner" in self.labels_read_for_roles,
                "future_label_roles_retained": self.labels_read_for_roles,
                "EOL_column_loaded": False,
                "npz_note": "Complete columns temporarily decoded; source rows immediately copied. No claim that the OS never reads outer bytes."}


def metric_rows(dense, target, mask, ids, domains):
    # Match N46 FP32 arithmetic and unchanged real-SOH > .01 eval rule.
    pred = dense.detach().cpu().numpy().astype(np.float32)
    y = target.detach().cpu().numpy().astype(np.float32)
    valid_mask = mask.detach().cpu().numpy().astype(bool)
    actual = y*.2+.8; error = (pred-y)*.2; rows = []
    for i, bid in enumerate(ids):
        for name, a, b in (("full", 0, 4900), ("101_200", 0, 100), ("201_500", 100, 400),
                           ("501_1000", 400, 900), ("1001_plus", 900, 4900)):
            vv = valid_mask[i, a:b] & (actual[i, a:b] > .01)
            e = error[i, a:b][vv]; yy = actual[i, a:b][vv]
            rows.append({"battery_id": bid, "dataset": domains[i], "segment": name, "valid_points": int(vv.sum()),
                         "mape_percent": float(np.mean(np.abs(e)/yy)*100) if len(e) else None,
                         "mae": float(np.mean(np.abs(e))) if len(e) else None,
                         "rmse": float(np.sqrt(np.mean(e*e))) if len(e) else None,
                         "signed_bias_soh": float(np.mean(e)) if len(e) else None})
    return rows


def summarize(rows, segment="full"):
    rows = [r for r in rows if r["segment"] == segment and r["valid_points"] > 0]
    domains = sorted({r["dataset"] for r in rows})
    if not rows:
        return {"dataset_macro_mape_percent": None, "battery_count": 0, "valid_points": 0}
    return {"dataset_macro_mape_percent": float(np.mean([np.mean([r["mape_percent"] for r in rows if r["dataset"] == d]) for d in domains])),
            "battery_count": len(rows), "dataset_count": len(domains), "valid_points": sum(r["valid_points"] for r in rows)}
