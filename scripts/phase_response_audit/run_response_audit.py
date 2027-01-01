#!/usr/bin/env python3
"""CLI entrypoint for ElectroSSM Physical Response Mechanism Audit (E1-E4, Train_578 only).

Subcommands:
    selftest    : Offline synthetic unit tests (ZERO GPU, ZERO raw data).
    build_cache : Parallel one-pass lossless Train_578 c=1..100 raw extraction -> off-repo cache.
    e1_full     : E1 protocol vs proxy, extended plateaus, event coverage, windows, quality & reconciliation.
    e2          : E2 time-scale identifiability, synthetic recovery, out-of-event local dV & gate decision.
    e3_e4_feats : Purely causal (c<=S) E3/E4 feature bundle extraction -> off-repo cache (zero labels).
    e3_e4_eval  : Server-side E3/E4 PCG probes, RBF KRR (inner GroupCV), EDF, fusion, bootstrap & SVGs.
    verify      : Offline independent recomputation from anonymous CSV + manifest SHA256 audit.
"""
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
    ap.add_argument("cmd", choices=["selftest", "build_cache", "e1_full", "e2", "e3_e4_feats", "e3_e4_eval", "verify"])
    ap.add_argument("--raw-root", default=os.environ.get("V10_RAW_ROOT", r"D:\develop\patchtst\BatteryLife\dataset"))
    ap.add_argument("--assignment", default=str(REPO_ROOT / "reports" / "phase_v5b" / "assignment.csv"))
    ap.add_argument("--manifest", default=str(REPO_ROOT / "reports" / "birole_pr_mamba_phase0r_audit" / "split_manifest.csv"))
    ap.add_argument("--cache-root", default=str(REPO_ROOT.parent / "_cache_phase_response_audit_c3131fd"))
    ap.add_argument("--report-dir", default=str(REPO_ROOT / "reports" / "phase_response_audit"))
    ap.add_argument("--v5-out", default=os.environ.get("V5_OUT", "/data1/chen_home/phase6_v5b_3abf27c"))
    ap.add_argument("--v5-data", default=os.environ.get("V5_DATA", "/data1/chen_home/phase6_ce_mamba"))
    ap.add_argument("--cr-out", default=os.environ.get("CR_OUT", "/data1/chen_home/phase_cr_probe_8f8ec17"))
    ap.add_argument("--cr-final-out", default=os.environ.get("CR_FINAL_OUT", "/data1/chen_home/phase_cr_final_220fa39"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--unit-cache-dir", default=None)
    ap.add_argument("--only-fold", type=int, default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    rd = Path(args.report_dir)
    rd.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    assign_p = Path(args.assignment)

    if args.cmd == "selftest":
        from scripts.phase_response_audit.tests import run_all_tests

        print(json.dumps(run_all_tests(), indent=2, ensure_ascii=False))
    elif args.cmd == "build_cache":
        from scripts.phase_response_audit.raw_cache import build_raw_cache

        res = build_raw_cache(Path(args.raw_root), assign_p, Path(args.manifest), cache_root, max_workers=args.workers)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "e1_full":
        from scripts.phase_response_audit.e1_audit import run_e1_full_audit

        res = run_e1_full_audit(cache_root, assign_p, rd)
        print(json.dumps(res["prior_coverage_reconciliation"], indent=2, ensure_ascii=False))
    elif args.cmd == "e2":
        from scripts.phase_response_audit.e2_identifiability import run_e2_audit

        prereg = json.loads((rd / "preregistration.json").read_text(encoding="utf-8"))
        res = run_e2_audit(cache_root, assign_p, prereg, rd)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "e3_e4_feats":
        from scripts.phase_response_audit.e3_e4_features import build_e3_e4_feature_bundle

        res = build_e3_e4_feature_bundle(cache_root, assign_p, rd / "e2_decision.json", cache_root / "e3_e4_features_train578.npz")
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "e3_e4_eval":
        from scripts.phase_response_audit.e3_e4_eval import run_e3_e4_eval

        res = run_e3_e4_eval(
            v5_out=Path(args.v5_out), v5_data=Path(args.v5_data),
            cr_out=Path(args.cr_out), cr_final_out=Path(args.cr_final_out),
            bundle_npz=cache_root / "e3_e4_features_train578.npz",
            report_dir=rd,
            unit_cache_dir=Path(args.unit_cache_dir) if args.unit_cache_dir else None,
            only_fold=args.only_fold,
            only_seed=args.only_seed,
            aggregate_only=bool(args.aggregate_only),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "verify":
        from scripts.phase_response_audit.e3_e4_eval import verify_offline
        from scripts.phase_response_audit.tests import run_all_tests

        syn = run_all_tests()
        ver = verify_offline(rd, assign_p)
        print(json.dumps({"synthetic": syn, "offline_recompute": ver}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
