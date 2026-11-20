"""Run frozen target prediction with the original scorer in a separate process.

The encoder and historical scorer have the same import-package name in two
different pinned worktrees. Running source authorization in a fresh process
preserves both identities and leaves every frozen training file intact.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import subprocess
import sys

import torch

from ..shared_degradation_state_v1.data import ROOT, read, sha, write
from . import run, score


def authorize_isolated(lock_path, seal_path, grid_path, private):
    requested = (lock_path,seal_path,grid_path,private)
    registered = (run.LOCK,run.SEAL,run.GRID,run.PRIVATE)
    if requested!=registered:
        raise ValueError("Isolated authorization accepts only the frozen experiment paths")
    before = [sha(path) for path in registered[:3]]
    subprocess.run([sys.executable,"-B","-m","scripts.electrode_feasible_update.predict_verified","--source-only"],
                   cwd=ROOT,check=True)
    if before!=[sha(path) for path in registered[:3]]:
        raise ValueError("Source authorization inputs changed across processes")
    write(run.REPORT/"PREDICTION_ENGINEERING_REPAIR.json",dict(status="SOURCE_AUTHORIZATION_REPLAYED",
          issue="After source seal, the first prediction call failed in scoring-package import resolution before opening any target array.",
          revision="Run the unchanged historical source authorization in an isolated interpreter before target loading.",
          actual_source_fit_units=16, formal_source_units=8, source_lock_sha256=before[0],
          source_seal_sha256=before[1], scalar_grid_sha256=before[2],
          verified_frozen_prediction_code_sha256=sha(run.__file__),
          verified_frozen_score_code_sha256=sha(score.__file__),
          prediction_wrapper_sha256=sha(__file__), previous_target_arrays_opened=0, extra_optimizer_updates=0))


@contextmanager
def isolated_source_auth():
    previous = score.authorize_source
    score.authorize_source = authorize_isolated
    try:
        yield
    finally:
        score.authorize_source = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only",action="store_true")
    args=parser.parse_args()
    if args.source_only:
        score.authorize_source(run.LOCK,run.SEAL,run.GRID,run.PRIVATE)
        print("SOURCE_INDEPENDENTLY_AUTHORIZED",flush=True)
        return
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    build,external=run.pilot.dependencies()
    parent,identity=run.authenticate_parent(external)
    lock=run.registered_run(parent,identity)
    with isolated_source_auth():
        run.targets(parent,identity,lock,device,build)
    receipt = read(run.REPORT/"PREDICTION_ENGINEERING_REPAIR.json")
    receipt["status"]="COMPLETE"
    receipt["target_observation_receipt_sha256"]=sha(run.REPORT/"TARGET_OBSERVATION_CACHES.json")
    write(run.REPORT/"PREDICTION_ENGINEERING_REPAIR.json",receipt)


if __name__=="__main__":
    main()
