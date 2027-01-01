"""CLI entry point for PCSA W7-W10 (env-var defaults; zero private hardcoded paths)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import unittest
from pathlib import Path

from scripts.phase_wave_axes.raw_axes_extract import extract_all_train578_blind
from scripts.phase_wave_axes.verify_offline import verify_offline
from scripts.phase_wave_axes.w7_w10_pipeline import run_preflight, run_summarize, run_w10, run_w7, run_w8_w9


def _env_path(var: str, required: bool = False) -> Path | None:
    val = os.environ.get(var, "").strip()
    if val:
        return Path(val)
    if required:
        raise SystemExit(f"Missing required path argument or env var {var}")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="PCSA W7-W10 Train_578 curve-axis audit CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    p_ex = sub.add_parser("extract")
    p_ex.add_argument("--raw-cache-root", type=Path, default=_env_path("PCSA_RAW_CACHE_ROOT"))
    p_ex.add_argument("--assignment", type=Path, default=Path("reports/phase_v5b/assignment.csv"))
    p_ex.add_argument("--out-cache-dir", type=Path, default=_env_path("PCSA_AXES_CACHE_DIR"))
    p_ex.add_argument("--workers", type=int, default=8)

    for nm in ("preflight", "w7", "w8_w9", "w10", "summarize"):
        sp = sub.add_parser(nm)
        sp.add_argument("--repo-root", type=Path, default=Path("."))
        sp.add_argument("--v5-out", type=Path, default=_env_path("PCSA_V5_OUT"))
        sp.add_argument("--old-cache-dir", type=Path, default=_env_path("PCSA_OLD_CACHE_DIR"))
        sp.add_argument("--w6-cache-dir", type=Path, default=_env_path("PCSA_W6_CACHE_DIR"))
        sp.add_argument("--local-fixed-bundle", type=Path, default=_env_path("PCSA_LOCAL_FIXED_BUNDLE"))
        sp.add_argument("--axes-bundle", type=Path, default=_env_path("PCSA_AXES_BUNDLE"))
        sp.add_argument("--axes-cov-csv", type=Path, default=_env_path("PCSA_AXES_COV_CSV"))
        sp.add_argument("--work-cache-dir", type=Path, default=_env_path("PCSA_AXES_WORK_DIR"))
        sp.add_argument("--report-dir", type=Path, default=Path("reports/phase_wave_axes"))
        sp.add_argument("--workers", type=int, default=16)

    p_v = sub.add_parser("verify_offline")
    p_v.add_argument("--repo-root", type=Path, default=Path("."))

    args = ap.parse_args()
    if args.cmd == "selftest":
        suite = unittest.defaultTestLoader.loadTestsFromName("scripts.phase_wave_axes.tests")
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)

    if args.cmd == "extract":
        assert args.raw_cache_root is not None and args.out_cache_dir is not None
        out = extract_all_train578_blind(args.raw_cache_root, args.assignment, args.out_cache_dir, max_workers=args.workers)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if args.cmd == "verify_offline":
        out = verify_offline(args.repo_root.resolve())
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if args.cmd == "preflight":
        out = run_preflight(
            args.repo_root.resolve(), args.v5_out, args.old_cache_dir,
            args.w6_cache_dir, args.local_fixed_bundle, args.axes_bundle, args.work_cache_dir,
        )
    elif args.cmd == "w7":
        out = run_w7(
            args.v5_out, args.old_cache_dir, args.w6_cache_dir,
            args.local_fixed_bundle, args.axes_bundle, args.work_cache_dir, args.workers,
        )
    elif args.cmd == "w8_w9":
        out = run_w8_w9(
            args.v5_out, args.local_fixed_bundle, args.axes_bundle, args.work_cache_dir, args.workers,
        )
    elif args.cmd == "w10":
        out = run_w10(
            args.v5_out, args.old_cache_dir, args.w6_cache_dir,
            args.local_fixed_bundle, args.axes_bundle, args.work_cache_dir, args.workers,
        )
    elif args.cmd == "summarize":
        out = run_summarize(
            args.repo_root.resolve(), args.v5_out, args.local_fixed_bundle,
            args.axes_bundle, args.axes_cov_csv, args.work_cache_dir, args.report_dir,
        )
    else:
        raise ValueError(f"Unknown command: {args.cmd}")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
