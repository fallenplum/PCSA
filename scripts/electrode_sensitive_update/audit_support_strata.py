"""Describe target risks by legal electrode-write support after joint scoring."""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from ..shared_degradation_state_v1.data import array_sha, read, sha, write
from ..voltage_state_mamba_followup.score import table
from .prepare import BINDING, FEATURES, PRIVATE, PUBLIC, REPORT
from .score import FOLDS, METRICS, require


def main():
    scoring_path = PUBLIC/"SCORING_RECEIPT.json"
    scoring = read(scoring_path)
    observations = read(REPORT/"TARGET_OBSERVATION_CACHES.json")
    require(scoring["status"]=="COMPLETE" and observations["status"]=="COMPLETE"
            and scoring["source_seal_sha256"]==observations["source_seal_sha256"],
            "Complete authorized scoring chain required")
    binding = read(BINDING)
    support = {}
    for fold in FOLDS:
        names = binding["folds"][fold]["target_ids"]
        path = FEATURES/fold/"test"/"full"/"features.npz"
        receipt = observations["folds"][fold]
        require(sha(path)==receipt["archive_sha256"] and sha(BINDING)==receipt["identity"]["physical_binding_sha256"]
                and array_sha(np.asarray(names).astype(str))==receipt["identity"]["ordered_cells_sha256"],
                "Target support feature identity changed")
        with np.load(path,allow_pickle=False) as data:
            counts = data["electrode_valid"][:,20:].sum(1)
        support[fold] = dict(zip(names,counts))
    groups = defaultdict(list)
    old = PRIVATE/"summary"/"SEED_AVERAGED_CELL_METRICS.csv"
    require(sha(old)==scoring["private_files"][old.name]["sha256"], "Private score identity changed")
    with old.open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle):
            if row["window"] not in ("full","near","tail"):
                continue
            n = int(support[row["fold"]][row["battery_id"]])
            stratum = "with_writes" if n else "no_writes"
            groups[row["arm"],row["fold"],row["window"],stratum].append((row,n))
    rows = []
    for (arm,fold,window,stratum), values in sorted(groups.items()):
        rows.append(dict(arm=arm,fold=fold,window=window,stratum=stratum,cells=len(values),
                         points=sum(int(row["points"]) for row,n in values),
                         median_eligible_writes=float(np.median([n for row,n in values])),
                         **{metric:float(np.mean([float(row[metric]) for row,n in values])) for metric in METRICS}))
    path = PUBLIC/"TARGET_WRITE_SUPPORT_STRATA.csv"
    table(path,rows)
    write(REPORT/"TARGET_WRITE_SUPPORT_STRATA_RECEIPT.json",
          dict(status="COMPLETE", scoring_sha256=sha(scoring_path), result_sha256=sha(path), rows=len(rows),
               windows=["full","near","tail"], intervention=False, optimizer_updates=0,
               caveat="Support uses the same observation cache in all arms; a trained model can differ even when no cell-specific electrode feature is written."))


if __name__=="__main__":
    main()
