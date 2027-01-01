#!/usr/bin/env python3
"""Unified resumable CLI for PCSA W4-W6 Waveform Information Decomposition & Audit."""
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
        choices=["selftest", "local_w3", "preflight", "rescore", "corrected", "controls", "aggregate", "verify"],
    )
    ap.add_argument("--assignment", default=str(REPO_ROOT / "reports" / "phase_v5b" / "assignment.csv"))
    ap.add_argument("--raw-cache-root", default=os.environ.get("RAW_CACHE_ROOT", str(REPO_ROOT.parent / "_cache_phase_response_audit_c3131fd")))
    ap.add_argument("--old-local-bundle", default=os.environ.get("OLD_LOCAL_BUNDLE", str(REPO_ROOT.parent / "_cache_phase_wave_increment_bfd7e4a" / "local_c50_w3_bundle.npz")))
    ap.add_argument("--local-fixed-bundle", default=os.environ.get("LOCAL_FIXED_BUNDLE", str(REPO_ROOT.parent / "_cache_phase_wave_info_e58ce9b" / "local_c50_w3_fixed_bundle.npz")))
    ap.add_argument("--work-cache-dir", default=os.environ.get("WORK_CACHE_DIR", str(REPO_ROOT.parent / "_cache_phase_wave_info_e58ce9b")))
    ap.add_argument("--old-cache-dir", default=os.environ.get("OLD_CACHE_DIR", ""))
    ap.add_argument("--v5-out", default=os.environ.get("V5_OUT", ""))
    ap.add_argument("--report-dir", default=str(REPO_ROOT / "reports" / "phase_wave_info"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rd = Path(args.report_dir)
    wc = Path(args.work_cache_dir)
    if args.cmd == "selftest":
        from scripts.phase_wave_info.tests import run_all_tests
        print(json.dumps(run_all_tests(), indent=2, ensure_ascii=False))
    elif args.cmd == "local_w3":
        from scripts.phase_wave_info.w3_raw_fixed import build_local_c50_w3_fixed_bundle
        res = build_local_c50_w3_fixed_bundle(
            Path(args.raw_cache_root), Path(args.assignment),
            Path(args.old_local_bundle), Path(args.local_fixed_bundle),
            max_workers=args.workers,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "w3_exclusions_by_stage"}, indent=2, ensure_ascii=False))
    elif args.cmd == "preflight":
        from scripts.phase_wave_info.w5_w6_pipeline import run_preflight
        res = run_preflight(Path(args.v5_out), Path(args.old_cache_dir), Path(args.local_fixed_bundle), Path(args.assignment), wc, rd)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "rescore":
        from scripts.phase_wave_info.w5_w6_pipeline import run_rescore_stage
        res = run_rescore_stage(Path(args.v5_out), Path(args.old_cache_dir), Path(args.local_fixed_bundle), wc)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "corrected":
        from scripts.phase_wave_info.w5_w6_pipeline import run_corrected_stage
        res = run_corrected_stage(Path(args.v5_out), Path(args.old_cache_dir), Path(args.local_fixed_bundle), wc, max_workers=args.workers)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "controls":
        from scripts.phase_wave_info.w5_w6_pipeline import run_controls_stage
        res = run_controls_stage(Path(args.v5_out), Path(args.old_cache_dir), Path(args.local_fixed_bundle), wc, max_workers=args.workers)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "aggregate":
        from scripts.phase_wave_info.w5_w6_pipeline import run_aggregate_stage
        res = run_aggregate_stage(Path(args.v5_out), Path(args.old_cache_dir), Path(args.local_fixed_bundle), wc, rd)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "verify":
        from scripts.phase_wave_info.tests import run_all_tests
        from scripts.phase_wave_info.verify_offline import verify_report_dir
        syn = run_all_tests()
        ver = verify_report_dir(rd, scripts_dir=Path(__file__).resolve().parent)
        print(json.dumps({"synthetic": syn, "offline_verify": ver}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
