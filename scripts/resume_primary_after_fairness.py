from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import psutil

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, read_json, write_json


FAIRNESS_STATUS = ROOT / "results/CPTRANSFORMER_PCSA_COMPARISON_STATUS.json"
RESUME_STATUS = ROOT / "results/PRIMARY_RESUME_AFTER_FAIRNESS_STATUS.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-pid", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    write_json(
        RESUME_STATUS,
        {
            "status": "WAITING_FOR_FAIRNESS",
            "watcher_pid": os.getpid(),
            "fairness_pid": args.wait_for_pid,
        },
    )
    while psutil.pid_exists(args.wait_for_pid):
        time.sleep(max(30, args.poll_seconds))
    fairness = read_json(FAIRNESS_STATUS)
    if (
        fairness.get("status") != "COMPLETE"
        or fairness.get("pending") != 0
        or fairness.get("paper_multiseed_complete") is not True
    ):
        write_json(
            RESUME_STATUS,
            {
                "status": "PRIMARY_NOT_RESUMED",
                "reason": "formal_multiseed_fairness_matrix_not_complete",
                "fairness_status": fairness,
            },
        )
        return 2
    stdout_path = ROOT / "logs/selected_baselines_resumed_after_fairness_stdout.log"
    stderr_path = ROOT / "logs/selected_baselines_resumed_after_fairness_stderr.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["WANDB_MODE"] = "disabled"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        process = subprocess.Popen(
            [
                sys.executable,
                "scripts/run_selected_baselines_local.py",
                "--resume",
                "--gpus",
                str(args.gpu),
            ],
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=stderr,
            creationflags=creationflags,
        )
    write_json(
        RESUME_STATUS,
        {
            "status": "PRIMARY_RESUMED_AFTER_FAIRNESS",
            "primary_pid": process.pid,
            "fairness_status": fairness.get("status"),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
