"""Standalone offline verifier for reports/phase_wave_axes/ (zero server/raw data required)."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from scripts.phase_wave_axes.stats_and_svg import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    compute_family_from_group_records,
    evaluate_decision,
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _load_csv(p: Path) -> List[Dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _check_gzip_mtime_zero(p: Path) -> bool:
    raw = p.read_bytes()
    if len(raw) < 10 or raw[:2] != b"\x1f\x8b":
        return False
    mtime = int.from_bytes(raw[4:8], "little")
    return mtime == 0


def hygiene_scan(roots: Sequence[Path]) -> List[str]:
    """Scan code and report directories using neutral structural patterns."""
    patterns = [
        ("win_drive_user", re.compile(r"[A-Za-z]:[\\/]+(?:Users|develop|Anaconda)", re.I)),
        ("unix_home_mount", re.compile(r"/(?:data|home)\d*/[A-Za-z0-9_]+_home", re.I)),
        ("ipv4_literal", re.compile(r"\b(?:2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:2[0-4]\d|1\d\d|[1-9]?\d)){3}\b")),
        ("raw_group_assign", re.compile(r"aging_condition_id\s*=\s*\d+")),
        ("secret_assign", re.compile(r"(?:pass(?:word|wd)?|api_key|secret_key|access_token)\s*[:=]\s*['\"][^'\"]+['\"]", re.I)),
    ]
    bad_exts = {".pkl", ".npz", ".pt", ".pth", ".pyc", ".zip"}
    hits: List[str] = []
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix.lower() in bad_exts:
                hits.append(f"BAD_EXT:{p.name}")
                continue
            if p.suffix.lower() == ".gz":
                if not _check_gzip_mtime_zero(p):
                    hits.append(f"GZIP_MTIME_NONZERO:{p.name}")
                continue
            raw = p.read_bytes()
            if b"\r" in raw:
                hits.append(f"NON_LF_BYTES:{p.name}")
            txt = raw.decode("utf-8", errors="ignore")
            for tag, pat in patterns:
                if pat.search(txt):
                    hits.append(f"PATTERN_{tag}:{p.name}")
            # Reject mapping files
            if "mapping" in p.name.lower() or "id_map" in p.name.lower():
                hits.append(f"MAPPING_FILE:{p.name}")
    return hits


def verify_offline(repo_root: Path) -> Dict[str, Any]:
    report_dir = repo_root / "reports" / "phase_wave_axes"
    scripts_dir = repo_root / "scripts" / "phase_wave_axes"
    contrasts_obj = json.loads((scripts_dir / "contrasts.json").read_text(encoding="utf-8"))
    shared_c = contrasts_obj["shared_contrasts"]

    # 1. Manifest integrity
    man = json.loads((report_dir / "manifest.json").read_text(encoding="utf-8"))
    if "manifest.json" in man.get("files", {}):
        raise AssertionError("manifest.json must not list itself")
    for fn, exp_sha in man["files"].items():
        fp = report_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing manifest file: {fn}")
        got_sha = _sha256(fp)
        if got_sha != exp_sha:
            raise AssertionError(f"SHA256 mismatch on {fn}: {got_sha} != {exp_sha}")

    # 2. Hygiene & forbidden-split flags
    hits = hygiene_scan([scripts_dir, report_dir])
    if hits:
        raise AssertionError(f"Hygiene scan failed: {hits}")

    checks = json.loads((report_dir / "checks.json").read_text(encoding="utf-8"))
    if checks.get("val_accessed") is not False or checks.get("test_accessed") is not False:
        raise AssertionError("checks.json must certify val_accessed=false and test_accessed=false")

    # 3. Load anon_group_sufficient_stats.csv.gz
    gz_path = report_dir / "anon_group_sufficient_stats.csv.gz"
    records: Dict[Tuple[str, str], Dict[str, Dict[str, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    with gzip.open(gz_path, "rt", encoding="utf-8", newline="") as gf:
        for r in csv.DictReader(gf):
            key = (r["task"], r["subset"])
            d_mean = float(r["dir_all_mean"]) if r["dir_all_mean"] != "" else None
            records[key][r["arm"]][r["anon_group"]] = {
                "domain": r["domain"],
                "fold": int(r["fold"]),
                "n_units": float(r["n_units"]),
                "n_pairs": int(r["n_pairs"]),
                "loss_sum": float(r["loss_sum"]),
                "loss_mean": float(r["loss_mean"]),
                "dir_all_mean": d_mean,
                "n_fallback": int(r["n_fallback"]),
            }

    # 4. Recompute main_results.csv metrics
    main_rows = _load_csv(report_dir / "main_results.csv")
    max_main_err = 0.0
    for mr in main_rows:
        tk, sub, arm = mr["task"], mr["subset"], mr["arm"]
        if (tk, sub) not in records or arm not in records[(tk, sub)]:
            continue
        gd = records[(tk, sub)][arm]
        if tk == "P":
            mse = float(np.mean([v["loss_mean"] for v in gd.values()]))
        else:
            mse = float(sum(v["loss_sum"] for v in gd.values()) / sum(v["n_units"] for v in gd.values()))
        err = abs(mse - float(mr["primary_mse_x1e6"]))
        max_main_err = max(max_main_err, err)
        if err > 1e-6:
            raise AssertionError(f"main_results mismatch ({tk},{sub},{arm}): {mse} vs {mr['primary_mse_x1e6']}")

    # 5. Recompute primary 7-contrast families & Bonferroni CIs
    prim_csv = _load_csv(report_dir / "primary_contrasts.csv")
    prim_by_key = {(r["task"], int(r["contrast_id"])): r for r in prim_csv}
    max_ci_err = 0.0
    recomp: Dict[str, List[Dict[str, Any]]] = {}
    for tk, sub in (("P", "Near"), ("T", "All_578")):
        rows, info = compute_family_from_group_records(
            records.get((tk, sub), {}), shared_c, task=tk, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED,
        )
        recomp[tk] = rows
        for r in rows:
            ref = prim_by_key.get((tk, int(r["contrast_id"])))
            if ref is None:
                raise AssertionError(f"Missing contrast in primary_contrasts.csv: {(tk, r['contrast_id'])}")
            for col in ("base_mse_x1e6", "cand_mse_x1e6", "gain_mse_x1e6", "ci95_lo", "ci95_hi", "bonf_lo", "bonf_hi"):
                ev = float(ref[col])
                gv = float(r[col])
                if math.isfinite(ev) and math.isfinite(gv):
                    diff = abs(ev - gv)
                    max_ci_err = max(max_ci_err, diff)
                    if diff > 1e-6:
                        raise AssertionError(f"CI mismatch ({tk}, c{r['contrast_id']}, {col}): {gv} vs {ev}")

    # 6. Verify decision.json matches recomputed gates
    dec_disk = json.loads((report_dir / "decision.json").read_text(encoding="utf-8"))
    dec_re = evaluate_decision(
        recomp["P"],
        recomp["T"],
        dec_disk["P"]["coverage"],
        dec_disk["T"]["coverage"],
        t_fold0_exact_flip=bool(dec_disk["T"].get("t_fold0_exact_flip", False)),
        t_fold0_exact_checked=bool(dec_disk["T"].get("t_fold0_exact_checked", False)),
    )
    if dec_re["overall_verdict"] != dec_disk["overall_verdict"]:
        raise AssertionError(f"overall_verdict mismatch: {dec_re['overall_verdict']} vs {dec_disk['overall_verdict']}")
    for tk in ("P", "T"):
        if dec_re[tk]["status"] != dec_disk[tk]["status"] or dec_re[tk]["shape_increment_pass"] != dec_disk[tk]["shape_increment_pass"]:
            raise AssertionError(f"{tk} decision mismatch: {dec_re[tk]} vs {dec_disk[tk]}")

    # 7. Verify T 4-band additivity
    band_csv = report_dir / "domain_fold_band_breakdown.csv"
    band_err = 0.0
    if band_csv.is_file():
        b_rows = _load_csv(band_csv)
        sums: Dict[Tuple[str, str], float] = defaultdict(float)
        tots: Dict[Tuple[str, str], float] = {}
        for r in b_rows:
            if r.get("kind") == "T_band_gain":
                k = (r["arm_pair"], r["scope"])
                sums[k] += float(r["contrib_gain_mse_x1e6"])
                tots[k] = float(r["total_gain_mse_x1e6"])
        for k, s in sums.items():
            e = abs(s - tots[k])
            band_err = max(band_err, e)
            if e > 1e-6:
                raise AssertionError(f"T 4-band sum mismatch on {k}: {s} vs {tots[k]}")

    # 8. Verify historical replay consistency against repo artifacts
    hist_csv = _load_csv(report_dir / "historical_replay.csv")
    e3_grid = repo_root / "reports" / "phase_response_audit" / "anon_e3_e4_grid.csv.gz"
    hist_err = 0.0
    if e3_grid.is_file():
        vals_krr: List[float] = []
        with gzip.open(e3_grid, "rt", encoding="utf-8", newline="") as gf:
            for r in csv.DictReader(gf):
                if r["arm"] == "KRR_M0" and r["weight"] == "w100":
                    vals_krr.append(float(r["mse_x1e6"]))
        krr_mean = float(np.mean(vals_krr))
        for hr in hist_csv:
            if hr["task"] == "T" and hr["metric"] == "KRR_M0_cell_eq":
                hist_err = max(hist_err, abs(float(hr["recomputed"]) - krr_mean))
                if hist_err > 1e-5:
                    raise AssertionError(f"Historical KRR_M0 replay mismatch: {hr['recomputed']} vs {krr_mean}")

    return {
        "status": "PASS",
        "n_manifest_files": len(man["files"]),
        "max_main_err": max_main_err,
        "max_ci_err": max_ci_err,
        "max_band_sum_err": band_err,
        "hist_krr_err": hist_err,
        "decision_match": True,
        "hygiene_hits": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    args = ap.parse_args()
    res = verify_offline(args.repo_root.resolve())
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
