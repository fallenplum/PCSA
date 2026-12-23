"""Build a Train_578-only view and reproduce the V3.1b folds."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from scripts.phase_electrossm_lite import run_electrossm_lite as lite
from scripts.phase_q1.qemamba_models import _fit_robust_stats_masked

BASE = Path(os.environ.get("V5_DATA", "/data1/chen_home/phase6_ce_mamba"))
OUT = Path(os.environ.get("V5_OUT", "/data1/chen_home/phase6_v5b_3abf27c"))
SOURCE = "3abf27c498d915f23182c2d151b2a33c0530772c"
ORDER = "56de1292da05029f2c7b6a36ca66324f92fb2cd3dc06a947438e6c211eeca0f1"
SEEDS = (7, 42, 123, 2024, 3407)
PREFIX = (10, 25, 50, 100)
ARMS = ("A0", "Local", "G7")
CHECKS = (10, 30, 60)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(obj, path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_folds(train, names):
    groups = train["aging_condition_id"].numpy().astype(np.int64)
    domains = np.asarray(train["dataset"])
    assert len(np.unique(groups)) == 271 and len(set(domains)) == 10
    fold = np.full(len(names), -1, dtype=int)
    for k, (fit, held) in enumerate(GroupKFold(5).split(names, groups=groups)):
        assert not set(groups[fit]) & set(groups[held])
        assert (fold[held] == -1).all()
        fold[held] = k
    assert np.bincount(fold).tolist() == [116, 116, 116, 115, 115]
    historical = set()
    path = BASE / "reports/phase_v31_review/cell_oof.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                i = int(row["cell_index"])
                assert 0 <= i < len(names) and domains[i] == row["domain"]
                assert int(row["group"]) == groups[i] and int(row["fold"]) == fold[i]
                historical.add(i)
    rows = [dict(index=i, name_sha256=hashlib.sha256(name.encode()).hexdigest(),
                 domain=domains[i], group=groups[i], fold=fold[i], prior_match=i in historical)
            for i, name in enumerate(names)]
    write_rows(OUT / "assignment.csv", rows)
    print("folds matched", len(historical), "reconstructed only", len(names)-len(historical), flush=True)
    return fold, groups, domains


def fit_stats(wave, fit):
    points = wave["step_id"][fit] < 3
    x = wave["x9"][fit][points]
    dt = wave["dt_sec"][fit][points].astype(float)
    # Compute each column separately to bound peak RAM.
    cols = [x[:, j].astype(float) for j in range(9)]
    cols.append(np.log1p(np.maximum(dt, 0) / 10))
    stats = [_fit_robust_stats_masked(c[:, None]) for c in cols]
    med, scale = np.array(stats).squeeze(-1).T
    bp = wave["bypass"][fit][wave["cyc_valid"][fit]].astype(float)
    bmed, bscale = _fit_robust_stats_masked(bp)
    return {key: torch.as_tensor(a, dtype=torch.float32) for key, a in
            dict(x10_med=med, x10_scale=scale, bypass_med=bmed, bypass_scale=bscale).items()}


def main():
    assert tuple(lite.PREFIX_GRID) == PREFIX and lite.EPOCHS == 60 and lite.BATCH_SIZE == 32
    OUT.mkdir(exist_ok=True, parents=True)
    cache = BASE / "cache"
    bundle = torch.load(BASE / "phase6_bundle_notest.pt", weights_only=False, map_location="cpu")
    meta = torch.load(cache / "phase3x_raw_meta_ir.pt", weights_only=False, map_location="cpu")
    for obj in (bundle, meta):
        assert obj.get("test_accessed") is False and "test" not in obj
    train, raw = bundle["train"], bundle["raw_r3_tr"]
    names = list(train["file_name"])
    assert len(names) == len(set(names)) == 578 and lite.compute_ordered_id_sha256(names) == ORDER
    assert names == list(meta["train"]["file_name"])
    fold, groups, domains = verify_folds(train, names)
    with np.load(cache / "d3_causal_temp_notest.npz", allow_pickle=False) as temp:
        assert not temp["test_accessed"].item() and names == list(temp["train_files"].astype(str))
        ext = lite.extract_z_and_echem_for_split(train, meta["train"], temp["train_temp"], raw)
    macro = lite.assemble_macro_features(ext, raw)
    anchor = np.stack([raw[s]["a_S"] for s in PREFIX], axis=1).astype(float)
    labels = {k: train[k] for k in ("soh_target", "soh_label_valid", "eol_cycle_number")}
    del train, raw, bundle, meta, ext
    with np.load(cache / "intramamba_cache_notest.npz", allow_pickle=False) as data:
        assert not data["test_accessed"].item() and data["train_ordered_id_sha256"].item() == ORDER
        wave = {k: data["train_" + k] for k in
                ("x9", "step_id", "dt_sec", "cyc_valid", "u_init_valid", "bypass")}
    assert wave["x9"].shape == (578, 100, 192, 9)
    for key in ("cyc_valid", "u_init_valid"):
        wave[key] = wave[key].astype(bool)
    assert wave["u_init_valid"].all()
    save(dict(wave={k: torch.from_numpy(v) for k,v in wave.items()}, labels=labels,
              anchor=anchor, domains=domains, fold=fold, groups=groups), OUT / "train.pt")
    summary = []
    for k in range(5):
        fit, held = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        stats = fit_stats(wave, fit)
        tr, ev = lite.fit_apply_macro_standardizer(macro[fit], macro[held])
        assert all(torch.isfinite(v).all() for v in [tr, ev, *stats.values()])
        save(dict(fit=fit, held=held, stats=stats, tr=tr, ev=ev), OUT / f"fold{k}.pt")
        steps = math.ceil(len(fit)*4/32)
        summary.append(dict(fold=k, train_cells=len(fit), held_cells=len(held),
                            train_groups=len(set(groups[fit])), held_groups=len(set(groups[held])),
                            group_overlap=0, pairs=4*len(fit), steps_per_epoch=steps, total_steps=60*steps,
                            warmup=round(.05*60*steps), **{d:int(sum(domains[held]==d)) for d in sorted(set(domains))}))
        print("ready", k, steps, flush=True)
    write_rows(OUT / "folds.csv", summary)
    files = ["train.pt", "assignment.csv", "folds.csv"] + [f"fold{k}.pt" for k in range(5)]
    receipt = dict(base=SOURCE, order=ORDER, files={f:digest(OUT/f) for f in files},
                   seeds=SEEDS, arms=ARMS, prefixes=PREFIX, checkpoints=CHECKS, epochs=60,
                   bootstrap=10000, bootstrap_seed=2026, train_only=True)
    (OUT/"prepared.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
