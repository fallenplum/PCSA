"""Verify neutral behavior of all selected adapters on actual source VIQ."""
from __future__ import annotations

import numpy as np
import subprocess
import sys
import torch

from ..shared_degradation_state_v1.data import ROOT, read, sha, write
from ..voltage_state_mamba import train as pilot
from ..voltage_state_mamba_flex_ablation.run import authenticate_parent
from ..voltage_state_mamba_followup import run as followup
from .model import FrozenElectrodeAdapter
from .run import FITS, GRID, LOCK, REPORT, SCALAR, SEAL, certified_parent
from .training import feature_views, require_frozen


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device = torch.device("cuda")
    before = [sha(path) for path in (LOCK,SEAL,GRID)]
    subprocess.run([sys.executable,"-B","-m","scripts.electrode_feasible_update.predict_verified","--source-only"],
                   cwd=ROOT,check=True)
    if before!=[sha(path) for path in (LOCK,SEAL,GRID)]:
        raise ValueError("Source authorization inputs changed across processes")
    lock,seal = read(LOCK),read(SEAL)
    build,external = pilot.dependencies()
    parent,auth = authenticate_parent(external)
    grid = read(GRID)
    receipts = []
    for fold in pilot.FOLDS:
        roles = {role:pilot.load_role(fold,role,include_physical=(role=="val")) for role in ("train","val")}
        val = roles["val"]
        geometry,_ = pilot.cache_geometry(val,device,"full")
        n = len(val["ids"])
        # Zero local electrode support leaves all ordinary VIQ inputs untouched.
        geometry.update(electrode_state=torch.zeros((n,100,3)),
            electrode_gain=torch.zeros((n,100,3,3)),electrode_gain_root=torch.zeros((n,100,3,3)),
            electrode_valid=torch.zeros((n,100),dtype=torch.bool))
        for seed in pilot.SEEDS:
            base,_original,checkpoint = certified_parent(fold,seed,roles,build,parent,auth)
            _,local,_ = followup.local_views(fold,seed,roles,parent["source_token_caches"][f"{fold}/{seed}"])
            old_path = followup.FITS/f"{fold}__FlexibleQuery__{seed}"/"source_predictions.npz"
            with np.load(old_path,allow_pickle=False) as f:
                if not np.array_equal(f["ids"],val["ids"]):
                    raise ValueError("Parent source forecast battery order changed")
                baseline_q,baseline_a = f["queries"],f["anchor"]
            for u in (unit for unit in lock["units"] if unit["fold"]==fold and unit["seed"]==seed):
                name,arm = u["name"],u["arm"]
                directory = FITS/name
                fit = read(directory/"fit.json")
                model = FrozenElectrodeAdapter(_original,arm,seed,
                    scalar_strength=grid["choices"][name]["strength"] if arm==SCALAR else None).to(device)
                path = directory/"selected.pt"
                if sha(path)!=seal["selected"][name]["checkpoint_sha256"] or checkpoint!=fit["parent_checkpoint_sha256"]:
                    raise ValueError("Selected source model identity changed")
                model.load_state_dict(torch.load(path,map_location=device,weights_only=True)["model"])
                require_frozen(model,fit["frozen_parent_sha256"])
                with feature_views():
                    q,a = pilot.predict(model,local,geometry,device)
                if not np.array_equal(q,baseline_q) or not np.array_equal(a,baseline_a):
                    raise ValueError("A trained frozen adapter drifted under zero write support")
                receipts.append(dict(unit=name, cells=n, query_max_abs=0., anchor_max_abs=0.,
                                     best_update=fit["best_update"], parent_checkpoint_sha256=checkpoint))
                del model
            del base,_original,local
        del roles,geometry
    write(REPORT/"SOURCE_ZERO_WRITE_REPLAY.json",dict(status="PASS", source_seal_sha256=sha(SEAL),
          intervention="zero electrode inputs and write support only; actual source-validation raw VIQ unchanged",
          exact_prediction=True, real_target_array_reads=0, optimizer_updates=0, units=receipts))


if __name__=="__main__":
    main()
