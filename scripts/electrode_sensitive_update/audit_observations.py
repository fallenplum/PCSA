"""Compare effective state observations on clean and masked source validation."""
from __future__ import annotations

import numpy as np

from ..shared_degradation_state_v1.data import read, sha, write
from .prepare import FEATURES, REPORT
from .electrode import KEYS


def load(fold, mode, registered):
    key = f"{fold}/val/{mode}"
    path = FEATURES/key/"features.npz"
    if sha(path)!=registered[key]["archive_sha256"]:
        raise ValueError("Source observation cache changed")
    with np.load(path,allow_pickle=False) as archive:
        return {name:archive[name][:,20:] for name in KEYS}


def median(values):
    return float(np.median(values)) if len(values) else None


def main():
    receipt_path = REPORT/"SOURCE_OBSERVATION_CACHES.json"
    receipt = read(receipt_path)
    if receipt["status"]!="COMPLETE":
        raise ValueError("All fixed source-validation caches are needed")
    rows = []
    for fold in ("ISU_ILCC", "MATR"):
        clean = load(fold,"full",receipt["source_roles"])
        masked = load(fold,"evaluation_blocks",receipt["source_roles"])
        clean_ok, masked_ok = clean["electrode_valid"], masked["electrode_valid"]
        both = clean_ok & masked_ok
        base = clean["electrode_state"][both].astype(np.float64)
        F = clean["electrode_gain"][both].astype(np.float64)
        G = masked["electrode_gain"][both].astype(np.float64)
        vals_f, vecs_f = np.linalg.eigh(F)
        vals_g, vecs_g = np.linalg.eigh(G)
        # Direction agrees up to a sign. Nearly degenerate spectra have
        # no unique leading eigenvector and are left out of this diagnostic.
        separated = ((vals_f[:,2]-vals_f[:,1] > 1e-3) & (vals_g[:,2]-vals_g[:,1] > 1e-3))
        angle = np.abs((vecs_f[separated,:,2]*vecs_g[separated,:,2]).sum(-1))
        diff = masked["electrode_state"][both]-base
        rows.append(dict(fold=fold, cells=len(clean_ok), records_with_both=int(both.sum()),
            valid_clean=int(clean_ok.sum()), valid_masked=int(masked_ok.sum()),
            validity_disagreements=int((clean_ok^masked_ok).sum()),
            coordinate_mask_shift_10pct_log_median=np.median(np.abs(diff),axis=0).tolist(),
            state_norm_shift_median=median(np.linalg.norm(diff,axis=-1)),
            clean_state_norm_median=median(np.linalg.norm(base,axis=-1)),
            gain_absolute_frobenius_shift_median=median(np.linalg.norm(F-G,axis=(-2,-1))),
            strongest_direction_supported=int(separated.sum()),
            strongest_direction_abs_cosine_median=median(angle)))
    result = dict(status="COMPLETE", data_role="source_validation", record_window=[21,100],
                  source_caches_sha256=sha(receipt_path), target_array_reads=0, optimizer_updates=0,
                  interpretation="Paired perturbation of permitted early voltage visibility, not an independent electrode truth comparison.",
                  comparisons=rows)
    write(REPORT/"SOURCE_OBSERVATION_STABILITY.json",result)


if __name__=="__main__":
    main()
