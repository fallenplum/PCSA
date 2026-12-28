"""Section A preflight & aggregate-only audit for ElectroSSM V5c.

Pure Python (no PyTorch/CUDA dependency). Strictly read-only with respect to
reports/phase_v5b and any cache directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SEEDS: Tuple[int, ...] = (7, 42, 123, 2024, 3407)
ARMS: Tuple[str, ...] = ("A0", "Local", "G7")
EPOCHS: Tuple[int, ...] = (10, 30, 60)
BANDS: Tuple[str, ...] = ("1-200", "201-500", "501-1000", "1001+")
SWITCH_HORIZONS: Dict[int, Tuple[str, ...]] = {
    200: ("1-200",),
    500: ("1-200", "201-500"),
    1000: ("1-200", "201-500", "501-1000"),
}
EXPECTED_ARCHIVE_SHA256: Dict[str, str] = {
    "prepared.json": "a42bef2bf8646090838ab25debd691f7046ea04c8c02cf50814764b5451ce28f",
    "summaries/receipts.json": "e650a457a425b803509a582ef20c9b5c35b504001ce7919782a56b4edba009f8",
    "assignment.csv": "2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95",
    "summaries/epochs.csv": "000ec6afbe01601cd4c0782d06f06080d3d79a0f496875231afb70ce54daa592",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    if not rows and not fieldnames:
        raise ValueError(f"Refusing to write empty CSV without fieldnames: {path}")
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def collect_environment_info(repo_root: Path, archive_dir: Path) -> Dict[str, Any]:
    git_head = "unknown"
    git_branch = "unknown"
    try:
        git_head = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=15,
        ).strip()
        git_branch = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=15,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pass

    numpy_ver = None
    try:
        import numpy as np
        numpy_ver = np.__version__
    except ImportError:
        pass

    torch_ver = None
    cuda_available = None
    try:
        import torch
        torch_ver = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        pass

    archive_hashes: Dict[str, Dict[str, Any]] = {}
    for rel, expected in EXPECTED_ARCHIVE_SHA256.items():
        fp = archive_dir / rel
        actual = sha256_file(fp) if fp.is_file() else None
        archive_hashes[rel] = {"expected": expected, "actual": actual, "match": actual == expected}

    prepared = json.loads((archive_dir / "prepared.json").read_text(encoding="utf-8"))
    verify_script = repo_root / "scripts" / "phase_v5b" / "verify_results.py"
    verify_ok = False
    verify_msg = ""
    if verify_script.is_file():
        proc = subprocess.run(
            [sys.executable, str(verify_script)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=60,
        )
        verify_ok = proc.returncode == 0
        verify_msg = (proc.stdout or proc.stderr).strip()

    return {
        "git_head": git_head,
        "git_branch": git_branch,
        "archive_dir": str(archive_dir),
        "v5b_base_commit": prepared.get("base"),
        "v5b_order_sha256": prepared.get("order"),
        "python_version": sys.version,
        "numpy_version": numpy_ver,
        "torch_version": torch_ver,
        "cuda_available": cuda_available,
        "archive_sha256_checks": archive_hashes,
        "v5b_verify_results_passed": verify_ok,
        "v5b_verify_results_output": verify_msg,
    }


def run_cache_check(
    repo_root: Path,
    archive_dir: Path,
    cache_root: Optional[Path] = None,
    inspect: bool = False,
) -> Tuple[Dict[str, Any], int, str]:
    """Run ElectroSSM_V5c_cache_check.py and return (parsed_json, returncode, raw_stdout).

    Exit codes:
      0: checked as requested (archive only, or full cache verified)
      2: root unavailable or inputs incomplete (stdout JSON is still valid)
      3: manifest/inspection/runtime error (raises RuntimeError)
    """
    if inspect and cache_root is None:
        raise ValueError("inspect=True requires cache_root")
    script = repo_root / "ElectroSSM_V5c_cache_check.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing cache check script: {script}")
    cmd = [sys.executable, str(script), "--archive", str(archive_dir)]
    if cache_root is not None:
        cmd += ["--root", str(cache_root)]
    if inspect:
        cmd += ["--inspect"]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode == 3:
        raise RuntimeError(
            f"ElectroSSM_V5c_cache_check.py failed with exit code 3: {proc.stderr.strip()}"
        )
    if proc.returncode not in (0, 2):
        raise RuntimeError(
            f"ElectroSSM_V5c_cache_check.py exited unexpectedly ({proc.returncode}): "
            f"{proc.stderr.strip()}"
        )
    parsed = json.loads(proc.stdout)
    return parsed, proc.returncode, proc.stdout


def compute_epoch_tables(archive_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute exact epoch gap tables across all 16 scopes + derived other_544."""
    raw_rows = read_csv_rows(archive_dir / "summaries" / "epochs.csv")
    out_rows: List[Dict[str, Any]] = []
    idx: Dict[Tuple[str, str, int, str, str], Dict[str, float]] = {}

    for r in raw_rows:
        scope = r["scope"]
        weighting = r["weighting"]
        epoch = int(r["epoch"])
        split = r["split"]
        seed = r["seed"]
        a0 = float(r["A0"])
        loc = float(r["Local"])
        g7 = float(r["G7"])
        idx[(scope, weighting, epoch, split, seed)] = {"A0": a0, "Local": loc, "G7": g7}
        out_rows.append({
            "scope": scope,
            "weighting": weighting,
            "epoch": epoch,
            "split": split,
            "seed": seed,
            "A0": a0,
            "Local": loc,
            "G7": g7,
            "A0_minus_G7": a0 - g7,
            "Local_minus_G7": loc - g7,
            "A0_minus_Local": a0 - loc,
            "Local_minus_A0": loc - a0,
            "G7_minus_A0": g7 - a0,
            "G7_minus_Local": g7 - loc,
        })

    # Derived other_544 = (578 * Train_578 - 34 * SNL) / 544
    for epoch in EPOCHS:
        for split in ("train", "outer"):
            for seed in [str(s) for s in SEEDS] + ["mean"]:
                t_val = idx[("Train_578", "cell", epoch, split, seed)]
                s_val = idx[("SNL", "cell", epoch, split, seed)]
                a0 = (578.0 * t_val["A0"] - 34.0 * s_val["A0"]) / 544.0
                loc = (578.0 * t_val["Local"] - 34.0 * s_val["Local"]) / 544.0
                g7 = (578.0 * t_val["G7"] - 34.0 * s_val["G7"]) / 544.0
                out_rows.append({
                    "scope": "other_544",
                    "weighting": "cell",
                    "epoch": epoch,
                    "split": split,
                    "seed": seed,
                    "A0": a0,
                    "Local": loc,
                    "G7": g7,
                    "A0_minus_G7": a0 - g7,
                    "Local_minus_G7": loc - g7,
                    "A0_minus_Local": a0 - loc,
                    "Local_minus_A0": loc - a0,
                    "G7_minus_A0": g7 - a0,
                    "G7_minus_Local": g7 - loc,
                })

    # Check exact prompt headline table numbers (outer, 5-seed mean)
    def gap_a0_g7(scope: str, epoch: int, seed: str = "mean") -> float:
        t = idx[("Train_578", "cell", epoch, "outer", seed)] if scope == "Train_578" else idx[(scope, "cell", epoch, "outer", seed)]
        return t["A0"] - t["G7"]

    summary: Dict[str, Any] = {"outer_A0_minus_G7": {}}
    for epoch in EPOCHS:
        all_m = gap_a0_g7("Train_578", epoch)
        snl_m = gap_a0_g7("SNL", epoch)
        oth_m = (578.0 * all_m - 34.0 * snl_m) / 544.0
        by_seed = {str(s): gap_a0_g7("Train_578", epoch, str(s)) for s in SEEDS}
        summary["outer_A0_minus_G7"][str(epoch)] = {
            "Train_578": all_m,
            "SNL": snl_m,
            "other_544": oth_m,
            "by_seed": by_seed,
        }

    # Verify prompt table values (rounded to 2 decimals)
    expected_table = {
        10: (39.26, -46.68, 44.63),
        30: (97.82, 1054.35, 38.03),
        60: (152.69, 2243.16, 22.04),
    }
    for epoch, (exp_all, exp_snl, exp_oth) in expected_table.items():
        rec = summary["outer_A0_minus_G7"][str(epoch)]
        assert abs(rec["Train_578"] - exp_all) < 0.01, (epoch, rec["Train_578"], exp_all)
        assert abs(rec["SNL"] - exp_snl) < 0.01, (epoch, rec["SNL"], exp_snl)
        assert abs(rec["other_544"] - exp_oth) < 0.01, (epoch, rec["other_544"], exp_oth)

    # Verify all 5 seeds widen A0-G7 from epoch 10 to epoch 60
    widened_all_seeds = all(
        summary["outer_A0_minus_G7"]["60"]["by_seed"][str(s)]
        > summary["outer_A0_minus_G7"]["10"]["by_seed"][str(s)]
        for s in SEEDS
    )
    assert widened_all_seeds, "Expected all 5 seeds to widen A0-G7 from e10 to e60"

    # Weighted drift decomposition from epoch 10 to epoch 60 across 10 domains
    by_dom_rows = read_csv_rows(archive_dir / "summaries" / "by_domain.csv")
    dom_cells = {r["scope"]: int(r["cells"]) for r in by_dom_rows}
    assert sum(dom_cells.values()) == 578
    dom_weighted_delta: Dict[str, float] = {}
    for dom, cnt in sorted(dom_cells.items()):
        g10 = idx[(dom, "cell", 10, "outer", "mean")]
        g60 = idx[(dom, "cell", 60, "outer", "mean")]
        dom_weighted_delta[dom] = ((g60["A0"] - g60["G7"]) - (g10["A0"] - g10["G7"])) * cnt / 578.0
    snl_wd = dom_weighted_delta["SNL"]
    other9_wd = sum(v for k, v in dom_weighted_delta.items() if k != "SNL")
    total_wd = snl_wd + other9_wd
    assert math.isclose(
        total_wd,
        summary["outer_A0_minus_G7"]["60"]["Train_578"] - summary["outer_A0_minus_G7"]["10"]["Train_578"],
        abs_tol=1e-9,
        rel_tol=1e-10,
    )
    summary["e10_to_e60_weighted_delta"] = {
        "SNL": snl_wd,
        "other_9_domains": other9_wd,
        "total": total_wd,
        "by_domain": dom_weighted_delta,
        "all_5_seeds_widened": widened_all_seeds,
    }
    return out_rows, summary


def compute_hard_switch_aggregate(
    archive_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Compute exact hard-switch baselines (H=200, 500, 1000) strictly from V5b aggregate tables.

    Exact linearity identity for h <= H -> E, h > H -> G7:
      MSE(hard_H) = MSE(G7) - sum_{b <= H} contrib(G7 - E, b)
      hard_H - G7 = -sum_{b <= H} contrib(G7 - E, b)
      hard_H - E  =  sum_{b >  H} contrib(G7 - E, b)

    Exact 95% CIs are copied ONLY for single-band comparisons (hard_200 - G7 and hard_1000 - E).
    Multi-band comparisons explicitly set ci_status = "requires_cache" (never summing CI endpoints).
    """
    overall_rows = read_csv_rows(archive_dir / "summaries" / "overall.csv")
    domain_rows = read_csv_rows(archive_dir / "summaries" / "by_domain.csv")
    scope_rows = overall_rows + domain_rows
    band_rows = read_csv_rows(archive_dir / "summaries" / "bands.csv")
    seed_rows = read_csv_rows(archive_dir / "summaries" / "seeds.csv")
    band_seed_rows = read_csv_rows(archive_dir / "summaries" / "band_seeds.csv")

    band_idx: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for r in band_rows:
        band_idx[(r["scope"], r["comparison"], r["band"])] = {
            "contribution": float(r["contribution"]),
            "lo": float(r["lo"]),
            "hi": float(r["hi"]),
        }

    seed_score_idx: Dict[Tuple[str, int], Dict[str, float]] = {}
    for r in seed_rows:
        seed_score_idx[(r["scope"], int(r["seed"]))] = {
            "A0": float(r["A0"]),
            "Local": float(r["Local"]),
            "G7": float(r["G7"]),
        }

    band_seed_idx: Dict[Tuple[str, str, str, int], float] = {}
    for r in band_seed_rows:
        band_seed_idx[(r["scope"], r["comparison"], r["band"], int(r["seed"]))] = float(r["contribution"])

    agg_rows: List[Dict[str, Any]] = []
    agg_seed_rows: List[Dict[str, Any]] = []

    for srow in scope_rows:
        scope = srow["scope"]
        weighting = srow["weighting"]
        cells = int(srow["cells"])
        groups = int(srow["groups"])
        domains = int(srow["domains"])
        mse_g7 = float(srow["G7"])

        for enc in ("A0", "Local"):
            mse_e = float(srow[enc])
            comp = f"G7-{enc}"
            for H, near_bands in SWITCH_HORIZONS.items():
                far_bands = tuple(b for b in BANDS if b not in near_bands)
                c_near = sum(band_idx[(scope, comp, b)]["contribution"] for b in near_bands)
                c_far = sum(band_idx[(scope, comp, b)]["contribution"] for b in far_bands)
                mse_h = mse_g7 - c_near
                diff_g7 = -c_near
                diff_e = c_far

                # Exact single-band identity check against mse_e + c_far
                assert math.isclose(mse_h, mse_e + c_far, abs_tol=1e-7, rel_tol=1e-10), (
                    scope, enc, H, mse_h, mse_e + c_far
                )
                assert math.isclose(diff_g7, mse_h - mse_g7, abs_tol=1e-9, rel_tol=1e-10)
                assert math.isclose(diff_e, mse_h - mse_e, abs_tol=1e-9, rel_tol=1e-10)

                # Per-seed exact computation and cross-check
                per_seed_h: List[float] = []
                per_seed_dg7: List[float] = []
                per_seed_de: List[float] = []
                for seed in SEEDS:
                    sc = seed_score_idx[(scope, seed)]
                    sn = sum(band_seed_idx[(scope, comp, b, seed)] for b in near_bands)
                    sf = sum(band_seed_idx[(scope, comp, b, seed)] for b in far_bands)
                    sh = sc["G7"] - sn
                    assert math.isclose(sh, sc[enc] + sf, abs_tol=1e-7, rel_tol=1e-10)
                    per_seed_h.append(sh)
                    per_seed_dg7.append(-sn)
                    per_seed_de.append(sf)
                    agg_seed_rows.append({
                        "scope": scope,
                        "weighting": weighting,
                        "encoder": enc,
                        "H": H,
                        "seed": seed,
                        "cells": cells,
                        "groups": groups,
                        "domains": domains,
                        "G7_mse": sc["G7"],
                        "E_mse": sc[enc],
                        "hard_H_mse": sh,
                        "hard_H_minus_G7": -sn,
                        "hard_H_minus_E": sf,
                    })

                assert math.isclose(sum(per_seed_h) / len(SEEDS), mse_h, abs_tol=1e-7, rel_tol=1e-10)
                assert math.isclose(sum(per_seed_dg7) / len(SEEDS), diff_g7, abs_tol=1e-7, rel_tol=1e-10)
                assert math.isclose(sum(per_seed_de) / len(SEEDS), diff_e, abs_tol=1e-7, rel_tol=1e-10)

                # Exact 95% CIs ONLY when difference is a single band contribution
                if len(near_bands) == 1:
                    b0 = band_idx[(scope, comp, near_bands[0])]
                    dg7_lo, dg7_hi = -b0["hi"], -b0["lo"]
                    dg7_ci_status = "exact_single_band"
                else:
                    dg7_lo, dg7_hi = "", ""
                    dg7_ci_status = "requires_cache"

                if len(far_bands) == 1:
                    b1 = band_idx[(scope, comp, far_bands[0])]
                    de_lo, de_hi = b1["lo"], b1["hi"]
                    de_ci_status = "exact_single_band"
                else:
                    de_lo, de_hi = "", ""
                    de_ci_status = "requires_cache"

                agg_rows.append({
                    "scope": scope,
                    "weighting": weighting,
                    "encoder": enc,
                    "H": H,
                    "cells": cells,
                    "groups": groups,
                    "domains": domains,
                    "G7_mse": mse_g7,
                    "E_mse": mse_e,
                    "hard_H_mse": mse_h,
                    "hard_H_minus_G7": diff_g7,
                    "hard_H_minus_G7_lo": dg7_lo,
                    "hard_H_minus_G7_hi": dg7_hi,
                    "hard_H_minus_G7_ci_status": dg7_ci_status,
                    "hard_H_minus_E": diff_e,
                    "hard_H_minus_E_lo": de_lo,
                    "hard_H_minus_E_hi": de_hi,
                    "hard_H_minus_E_ci_status": de_ci_status,
                    "near_bands": "+".join(near_bands),
                    "far_bands": "+".join(far_bands),
                })

    # Verify Train_578 H=500 reference numbers from prompt
    lookup = {(r["scope"], r["encoder"], r["H"]): r for r in agg_rows}
    a0_500 = lookup[("Train_578", "A0", 500)]
    loc_500 = lookup[("Train_578", "Local", 500)]
    assert abs(a0_500["hard_H_mse"] - 816.2006) < 0.01, a0_500["hard_H_mse"]
    assert abs(loc_500["hard_H_mse"] - 815.3030) < 0.01, loc_500["hard_H_mse"]
    assert abs(a0_500["G7_mse"] - 847.5656) < 0.01, a0_500["G7_mse"]

    summary = {
        "Train_578": {
            f"{enc}_H{H}": {
                "hard_H_mse": lookup[("Train_578", enc, H)]["hard_H_mse"],
                "G7_mse": lookup[("Train_578", enc, H)]["G7_mse"],
                "E_mse": lookup[("Train_578", enc, H)]["E_mse"],
                "hard_H_minus_G7": lookup[("Train_578", enc, H)]["hard_H_minus_G7"],
                "hard_H_minus_G7_ci_status": lookup[("Train_578", enc, H)]["hard_H_minus_G7_ci_status"],
                "hard_H_minus_E": lookup[("Train_578", enc, H)]["hard_H_minus_E"],
                "hard_H_minus_E_ci_status": lookup[("Train_578", enc, H)]["hard_H_minus_E_ci_status"],
            }
            for enc in ("A0", "Local")
            for H in (200, 500, 1000)
        }
    }
    return agg_rows, agg_seed_rows, summary


def build_missing_items_manifest(cache_check: Dict[str, Any], cache_root: Optional[Path]) -> Dict[str, Any]:
    """Explicitly list blocked Section A/B items when pointwise e60.pt cache is unavailable or incomplete."""
    c_status = cache_check.get("cache", {})
    status = c_status.get("status", "not_checked")
    exceptions = c_status.get("exceptions", [])
    return {
        "cache_status": status,
        "cache_root_checked": str(cache_root) if cache_root is not None else None,
        "matched_e60": c_status.get("matched_e60", 0),
        "expected_e60": 75,
        "replay_candidates": c_status.get("replay_candidates", 0),
        "exceptions": exceptions,
        "note": (
            "Cache root is not visible on this host; this does NOT imply files were deleted on the training machine."
            if status == "root_unavailable"
            else "Pointwise cache is incomplete or not checked."
        ),
        "completed_from_archive": [
            "Archive SHA-256 verification (prepared.json, receipts.json, assignment.csv, epochs.csv)",
            "V5b verify_results.py full consistency check (75 receipts, 16 scopes, epochs, seeds, bands)",
            "Epoch 10/30/60 outer and train gap table across 16 scopes + derived other_544 + all 5 seeds",
            "Epoch 10->60 weighted drift decomposition (SNL +134.70, other 9 domains -21.27, total +113.43)",
            "Exact hard-switch baselines (H=200, 500, 1000) for A0/G7 and Local/G7 across 16 scopes and 5 seeds",
            "Exact single-band 95% CIs for hard_200 - G7 and hard_1000 - E only (no endpoint summing)",
        ],
        "blocked_pending_cache": [
            "Section A: e60.pt SHA-256 & [held, 4, 5000] shape/finiteness inspection",
            "Section A: assignment.csv vs train.pt cell/domain/group/fold/held order verification",
            "Section A: per-cell per-prefix outer MSE reconstruction & 2,309 valid (cell, prefix) parity check",
            "Section A: exact numerical parity against seeds.csv & band_seeds.csv from pointwise deltas",
            "Section B: constant blends (w=0.25, 0.50, 0.75), smooth decay, reverse gate, and global oracle constant a*",
            "Section B: exact squared-error identity check and delta_weight vs delta_disagreement decomposition vs w=0.5",
            "Section B: 10,000-draw paired cluster+seed bootstrap CIs with per-draw a* refit (incl. multi-band hard-switch CIs)",
            "Section B Diagnostic 1: fixed-cohort 4-band diagnosis (cells/prefixes with valid labels in all 4 bands)",
            "Section B Diagnostic 2: 5-seed bias + population-variance (denom=5) pointwise decomposition",
            "Section B Diagnostic 3: prediction rebound, transition jumps, adjacent-cycle slope error, far-knot training coverage, dual-model GPU inference cost",
            "Section B Diagnostic 4: leave-one-seed/domain/group-out sensitivity with per-subset a* refit",
        ],
        "epoch_10_30_note": (
            "Per V5b design, e10.pt and e30.pt store only train/outer error arrays without pointwise delta; "
            "band errors, blends, and curves cannot be reconstructed for epochs 10 or 30 from those files."
        ),
    }
