"""Locate availability losses between measured VIQ and accepted electrode writes."""
from __future__ import annotations

import numpy as np

from ..shared_degradation_state_v1.data import array_sha, load_physical, read, sha, write
from .electrode import visible_segments
from .prepare import BINDING, FEATURES, PUBLIC, REPORT
from .score import FOLDS, require


def main():
    score_path = PUBLIC/"SCORING_RECEIPT.json"
    score = read(score_path)
    target = read(REPORT/"TARGET_OBSERVATION_CACHES.json")
    require(score["status"]=="COMPLETE" and target["status"]=="COMPLETE"
            and score["source_seal_sha256"]==target["source_seal_sha256"], "Source selections must be sealed")
    binding, binding_sha = read(BINDING), sha(BINDING)
    rows = []
    for fold in FOLDS:
        cells = binding["folds"][fold]["target_ids"]
        receipt = target["folds"][fold]
        path = FEATURES/fold/"test"/"full"/"features.npz"
        stored = receipt["identity"]
        require(array_sha(np.asarray(cells).astype(str))==stored["ordered_cells_sha256"]
                and stored["physical_binding_sha256"]==binding_sha
                and sha(path)==receipt["archive_sha256"], "Input or feature-cache identity differs")
        with np.load(path,allow_pickle=False) as f:
            fitted = f["electrode_valid"]
        geometry_all, adequate = [], []
        for name in cells:
            v,m = load_physical(name,binding["cells"][name])
            _, visible, _, _, available = visible_segments(v[None],m[None],None)
            geometry_all.append(visible.any((2,3))[0])
            adequate.append(bool(available[0]))
        geometry, adequate = np.asarray(geometry_all), np.asarray(adequate)
        reference = fitted[:,:20].sum(1)>=3
        post_reference = fitted[:,20:].any(1)
        require(not (fitted & ~geometry).any() and not (reference & ~adequate).any()
                and not (post_reference & ~reference).any(), "Unexpected availability ordering")
        rows.append(dict(fold=fold, cells=len(cells), early_geometry_available=int(adequate.sum()),
            geometry_early_and_post=int((adequate & geometry[:,20:].any(1)).sum()),
            accepted_reference=int(reference.sum()), accepted_post_reference_writes=int(post_reference.sum()),
            lost_before_candidate_fit=int((~adequate).sum()),
            lost_at_candidate_fit_or_reference=int((adequate & ~reference).sum()),
            reference_with_no_later_write=int((reference & ~post_reference).sum()),
            candidate_cells_per_OCP=receipt["counts"]["reference_family_counts"],
            legal_after_reference_records=int(fitted[:,20:].sum())))
    write(REPORT/"TARGET_ELECTRODE_COVERAGE.json",dict(status="COMPLETE", scoring_sha256=sha(score_path),
        information="K100 physical VIQ, original mask, and already sealed feature support only",
        target_SOH_arrays_opened=0, new_state_fits=0, optimizer_updates=0, folds=rows,
        caveat="Failure after geometry includes OCP support, numerical fitting and reference selection. This replay cannot isolate their separate effects."))


if __name__=="__main__":
    main()
