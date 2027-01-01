#!/usr/bin/env python3
"""CLI entrypoint for PCSA W1-W3 Within-Condition Degradation & Dynamic Waveform Increment Audit."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "cmd",
        choices=["selftest", "local_features", "preflight", "features", "w1", "w2", "w3", "aggregate", "verify"],
    )
    ap.add_argument("--assignment", default=str(REPO_ROOT / "reports" / "phase_v5b" / "assignment.csv"))
    ap.add_argument("--raw-cache-root", default=str(REPO_ROOT.parent / "_cache_phase_response_audit_c3131fd"))
    ap.add_argument("--work-cache-dir", default=str(REPO_ROOT.parent / "_cache_phase_wave_increment_bfd7e4a"))
    ap.add_argument("--local-bundle", default=None)
    ap.add_argument("--wave-blocks", default=None)
    ap.add_argument("--report-dir", default=str(REPO_ROOT / "reports" / "phase_wave_increment"))
    ap.add_argument("--v5-out", default=os.environ.get("V5_OUT", "/data1/chen_home/phase6_v5b_3abf27c"))
    ap.add_argument("--v5-data", default=os.environ.get("V5_DATA", "/data1/chen_home/phase6_ce_mamba"))
    ap.add_argument("--cr-final-out", default=os.environ.get("CR_FINAL_OUT", "/data1/chen_home/phase_cr_final_220fa39"))
    args = ap.parse_args()

    rd = Path(args.report_dir)
    rd.mkdir(parents=True, exist_ok=True)
    work_c = Path(args.work_cache_dir)
    local_b = Path(args.local_bundle) if args.local_bundle else (work_c / "local_c50_w3_bundle.npz")
    wave_b = Path(args.wave_blocks) if args.wave_blocks else (work_c / "w2_wave_blocks_c50.npz")

    if args.cmd == "selftest":
        from scripts.phase_wave_increment.tests import run_all_tests

        print(json.dumps(run_all_tests(), indent=2, ensure_ascii=False))
    elif args.cmd == "local_features":
        from scripts.phase_wave_increment.local_raw_features import build_local_c50_w3_bundle

        res = build_local_c50_w3_bundle(Path(args.raw_cache_root), Path(args.assignment), local_b)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "preflight":
        from scripts.phase_wave_increment.eval_pipeline import run_preflight

        res = run_preflight(Path(args.v5_out), Path(args.v5_data), Path(args.cr_final_out), local_b, Path(args.assignment), rd)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "features":
        from scripts.phase_wave_increment.eval_pipeline import build_combined_features

        res = build_combined_features(Path(args.v5_out), local_b, work_c)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "w1":
        from scripts.phase_wave_increment.eval_pipeline import run_w1

        res = run_w1(Path(args.v5_out), local_b, rd)
        print(json.dumps(res["primary_cal_summary"], indent=2, ensure_ascii=False))
    elif args.cmd == "w2":
        from scripts.phase_wave_increment.eval_pipeline import run_w2

        res = run_w2(Path(args.v5_out), local_b, wave_b, work_c, rd)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "w3":
        from scripts.phase_wave_increment.eval_pipeline import run_w3

        res = run_w3(Path(args.v5_out), local_b, wave_b, work_c, rd)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "aggregate":
        from scripts.phase_wave_increment.eval_pipeline import run_aggregate

        res = run_aggregate(Path(args.v5_out), local_b, work_c, rd)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "verify":
        from scripts.phase_wave_increment.eval_pipeline import verify_offline
        from scripts.phase_wave_increment.tests import run_all_tests

        syn = run_all_tests()
        ver = verify_offline(rd)
        print(json.dumps({"synthetic": syn, "offline_recompute": ver}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
