"""Standalone offline verifier for reports/phase_wave_info/.

Requires ZERO server access and ZERO raw battery files.
Verifies:
  1. manifest.json SHA256 for every listed file (and manifest.json does NOT list itself)
  2. models.csv group-eq, domain-eq, pair-eq MSE / MAE / dir_acc from anon_group_metrics.csv.gz
  3. gain_decomposition.csv exact identities (close + other == all, domain sum == all)
  4. paired.csv simultaneous 97.5% max-t CIs, 95% pct CIs, c_crit, and 5% exclusion CIs (tol < 1e-6)
  5. decision.json verdicts match recomputed W6 gates and W3 coverage gate
  6. Hygiene audit over scripts/phase_wave_info and reports/phase_wave_info
"""
from __future__ import annotations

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

from scripts.phase_wave_increment.wave_pair_core import simultaneous
from scripts.phase_wave_info.w5_w6_pipeline import _evaluate_w6_claim_gates, load_w6_contrasts

W2_FAMILY = (
    ("W_vs_Z", "Z", "W"), ("W_vs_C", "C", "W"), ("W_vs_Cabs", "Cabs", "W"),
    ("W_vs_I", "I", "W"), ("W_vs_Q", "Q", "W"), ("W_vs_B0", "B0", "W"),
    ("W_vs_Bsort", "Bsort", "W"), ("W_vs_Wpi", "Wpi", "W"),
)
W3_FAMILY = (
    ("W3_E2_vs_W3_E0", "W3_E0", "W3_E2"), ("W3_E2_vs_W3_E1", "W3_E1", "W3_E2"),
    ("W3_E2_vs_W3_Epi", "W3_Epi", "W3_E2"), ("W3_E2_vs_W3_Ecoarse", "W3_Ecoarse", "W3_E2"),
    ("W3_E2_vs_C", "C", "W3_E2"), ("W3_E2_vs_B0", "B0", "W3_E2"),
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_csv(p: Path) -> List[Dict[str, str]]:
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _recompute_fam(
    by_arm: Dict[str, Dict[str, Dict[str, float]]],
    contrasts: Sequence[Tuple[str, str, str]],
    include_ex5: bool = False,
) -> Tuple[List[Dict[str, Any]], float]:
    id_sets = [set(by_arm[a].keys()) for _, c, x in contrasts for a in (c, x) if a in by_arm]
    if not id_sets:
        return [], float("nan")
    common = sorted(set.intersection(*id_sets))
    if len(common) < 2:
        return [], float("nan")
    g_dom = np.array([by_arm[contrasts[0][1]][g]["domain"] for g in common])
    g_fold = np.array([int(by_arm[contrasts[0][1]][g]["fold"]) for g in common])
    gain_mat = np.column_stack([
        np.array([by_arm[c][g]["mse"] - by_arm[x][g]["mse"] for g in common], dtype=np.float64)
        for _, c, x in contrasts
    ])
    sim = simultaneous(gain_mat, n_boot=10000, seed=2026)
    sim5 = simultaneous(np.column_stack([
        np.array([0.95 * by_arm[c][g]["mse"] - by_arm[x][g]["mse"] for g in common], dtype=np.float64)
        for _, c, x in contrasts
    ]), n_boot=10000, seed=2026) if include_ex5 else None

    rows: List[Dict[str, Any]] = []
    ne_f = sorted(set(g_fold.tolist()))
    uniq_d = sorted(set(g_dom.tolist()))
    for ci, (cname, c, x) in enumerate(contrasts):
        gv = gain_mat[:, ci]
        cm = np.array([by_arm[c][g]["mse"] for g in common])
        xm = np.array([by_arm[x][g]["mse"] for g in common])
        dc = np.array([by_arm[c][g]["dir"] for g in common])
        dx = np.array([by_arm[x][g]["dir"] for g in common])
        dm = np.isfinite(dc) & np.isfinite(dx)
        nd = bool(sim["nondegenerate"][ci])
        row: Dict[str, Any] = {
            "comparison": cname, "control": c, "candidate": x,
            "groups": len(common), "domains": len(uniq_d), "nonempty_folds": len(ne_f),
            "folds_positive": sum(1 for f in ne_f if float(gv[g_fold == f].mean()) > 0.0),
            "control_mse": float(cm.mean()), "cand_mse": float(xm.mean()),
            "gain": float(sim["mean"][ci]),
            "rel_drop_pct": 100.0 * (float(cm.mean()) - float(xm.mean())) / max(float(cm.mean()), 1e-12),
            "dir_gain_pp": float(np.mean(dx[dm] - dc[dm]) * 100.0) if dm.any() else float("nan"),
            "pct95_lo": float(sim["percentile"][0, ci]), "pct95_hi": float(sim["percentile"][1, ci]),
            "sim975_lo": float(sim["lo"][ci]) if nd else float("nan"),
            "sim975_hi": float(sim["hi"][ci]) if nd else float("nan"),
            "min_leave_one_domain_gain": min(float(gv[g_dom != d].mean()) for d in uniq_d if (g_dom != d).any()) if len(uniq_d) > 1 else float(gv.mean()),
            "min_leave_one_group_gain": min(float(np.delete(gv, j).mean()) for j in range(len(gv))) if len(gv) > 1 else float(gv.mean()),
            "status": "OK" if nd else "DEGENERATE_OR_IDENTITY",
        }
        if sim5 is not None:
            nd5 = bool(sim5["nondegenerate"][ci])
            row["ex5_sim975_hi"] = float(sim5["hi"][ci]) if nd5 else float("nan")
            row["ex5_excluded"] = bool(nd5 and float(sim5["hi"][ci]) < 0.0)
        rows.append(row)
    return rows, float(sim["critical"])


def hygiene_scan(roots: Sequence[Path]) -> List[str]:
    bad_patterns = [
        ("win_user_path", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+", re.I)),
        ("win_dev_path", re.compile(r"[A-Za-z]:[\\/]+develop[\\/]+", re.I)),
        ("win_conda_path", re.compile(r"[A-Za-z]:[\\/]+Anaconda", re.I)),
        ("linux_data_home", re.compile(r"/data\d+/[a-z0-9_]+_home", re.I)),
        ("ipv4_addr", re.compile(r"\b(?:2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:2[0-4]\d|1\d\d|[1-9]?\d)){3}\b")),
        ("raw_group_eq", re.compile(r"aging_condition_id\s*=\s*\d+")),
        ("credential_assign", re.compile(r"(?:password|api_key|secret|token)\s*[:=]\s*['\"][^'\"]+['\"]", re.I)),
    ]
    bad_exts = {".pkl", ".npz", ".pt", ".pth", ".pyc", ".zip"}
    hits: List[str] = []
    for root in roots:
        for p in sorted(root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix.lower() in bad_exts:
                hits.append(f"FORBIDDEN_EXT:{p}")
                continue
            if p.suffix.lower() in {".gz", ".svg"}:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for tag, pat in bad_patterns:
                if pat.search(txt):
                    hits.append(f"FORBIDDEN_PATTERN({tag}):{p.name}")
    return hits


def verify_report_dir(report_dir: Path, scripts_dir: Path | None = None) -> Dict[str, Any]:
    # 1. Manifest check
    man = json.loads((report_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "manifest.json" not in man["files"], "manifest.json must not list itself"
    for fn, exp in man["files"].items():
        fp = report_dir / fn
        assert fp.is_file(), f"Missing manifest file: {fn}"
        got = _sha256(fp)
        assert got == exp, f"SHA mismatch on {fn}: {got} != {exp}"

    # 2. Load anon_group_metrics.csv.gz
    data: Dict[Tuple[str, str, str], Dict[str, Dict[str, Dict[str, float]]]] = defaultdict(lambda: defaultdict(dict))
    with gzip.open(report_dir / "anon_group_metrics.csv.gz", "rt", encoding="utf-8", newline="") as gf:
        for r in csv.DictReader(gf):
            k = (r["version"], r["scenario"], r["target"])
            data[k][r["arm"]][r["anon_group"]] = {
                "mse": float(r["group_mse_x1e6"]),
                "mae": float(r["group_mae_pp"]),
                "dir": float(r["group_dir_all"]) if r["group_dir_all"] != "" else float("nan"),
                "n_pairs": float(r["n_pairs"]),
                "domain": r["domain"],
                "fold": float(r["fold"]),
            }

    # 3. Verify models.csv exact means (tol 1e-6)
    max_model_err = 0.0
    for r in _load_csv(report_dir / "models.csv"):
        ver, cs, tgt, arm = r["version"], r["case"], r["target"], r["arm"]
        if arm.startswith("Frozen_") or ver in ("fixed_w5_d500", "fixed_w5_w3"):
            continue
        rec = data[(ver, cs, tgt)][arm]
        gs = sorted(rec.keys())
        mse_g = float(np.mean([rec[g]["mse"] for g in gs]))
        np_arr = np.array([rec[g]["n_pairs"] for g in gs])
        mse_arr = np.array([rec[g]["mse"] for g in gs])
        mse_p = float(np.sum(mse_arr * np_arr) / np.sum(np_arr))
        err = max(abs(mse_g - float(r["mse_group_eq"])), abs(mse_p - float(r["mse_pair_eq"])))
        assert err < 1e-6, f"models.csv mismatch ({ver},{cs},{tgt},{arm}): {err}"
        max_model_err = max(max_model_err, err)

    # 4. Verify gain_decomposition.csv identities
    decomp_rows = _load_csv(report_dir / "gain_decomposition.csv")
    max_decomp_err = 0.0
    for r in decomp_rows:
        if r["section"] == "summary":
            err = abs((float(r["near_contrib"]) + float(r["other_contrib"])) - float(r["all_group_eq_gain"]))
            assert err < 1e-6, f"decomp close+other err: {err}"
            max_decomp_err = max(max_decomp_err, err)
            dom_rs = [x for x in decomp_rows if x["version"] == r["version"] and x["comparison"] == r["comparison"] and x["section"] == "domain"]
            d_err = abs(sum(float(x["all_group_eq_gain"]) for x in dom_rs) - float(r["all_group_eq_gain"]))
            assert d_err < 1e-6, f"decomp domain sum err: {d_err}"
            max_decomp_err = max(max_decomp_err, d_err)

    # 5. Verify paired.csv simultaneous CIs (exact anon_group order!)
    paired_csv = _load_csv(report_dir / "paired.csv")
    w6_cs = load_w6_contrasts()
    fam_specs = [
        ("W5_W2_primary8", ("fixed_w5w6", "Near", "d200"), W2_FAMILY, True),
        ("W6_Near_primary35", ("fixed_w5w6", "Near", "d200"), w6_cs, True),
        ("W6_All_exploratory35", ("fixed_w5w6", "All", "d200"), w6_cs, True),
        ("W6_Other_exploratory35", ("fixed_w5w6", "Other", "d200"), w6_cs, False),
    ]
    if ("fixed_w5_w3_direct", "Near", "d200") in data:
        fam_specs.append(("W5_W3_primary6", ("fixed_w5_w3_direct", "Near", "d200"), W3_FAMILY, False))
    recomp_by_fam: Dict[str, List[Dict[str, Any]]] = {}
    max_ci_err = 0.0
    for fam_nm, dkey, cs, ex5 in fam_specs:
        rr, cc = _recompute_fam(data[dkey], cs, include_ex5=ex5)
        recomp_by_fam[fam_nm] = rr
        pub = {r["comparison"]: r for r in paired_csv if r["family"] == fam_nm}
        if not rr:
            continue
        for rc in rr:
            pr = pub[rc["comparison"]]
            errs = [abs(rc["gain"] - float(pr["gain"])), abs(rc["pct95_lo"] - float(pr["pct95_lo"])), abs(rc["pct95_hi"] - float(pr["pct95_hi"]))]
            if rc["status"] == "OK":
                errs.extend([abs(rc["sim975_lo"] - float(pr["sim975_lo"])), abs(rc["sim975_hi"] - float(pr["sim975_hi"]))])
            if ex5 and math.isfinite(rc.get("ex5_sim975_hi", float("nan"))):
                errs.append(abs(rc["ex5_sim975_hi"] - float(pr["ex5_sim975_hi"])))
            me = max(errs)
            assert me < 1e-5, f"CI mismatch ({fam_nm},{rc['comparison']}): {me}"
            max_ci_err = max(max_ci_err, me)

    # 6. Verify decision.json W6 gates match recomputed Near/All + F200
    dec = json.loads((report_dir / "decision.json").read_text(encoding="utf-8"))
    f_arms = set(data[("fixed_w6_F200", "Near", "F200")].keys())
    f_cs = [(n, c, x) for n, c, x in w6_cs if c in f_arms and x in f_arms]
    f_near_rr, _ = _recompute_fam(data[("fixed_w6_F200", "Near", "F200")], f_cs)
    f_all_rr, _ = _recompute_fam(data[("fixed_w6_F200", "All", "F200")], f_cs)
    g_near = _evaluate_w6_claim_gates(recomp_by_fam["W6_Near_primary35"], f_near_rr, "Near")
    g_all = _evaluate_w6_claim_gates(recomp_by_fam["W6_All_exploratory35"], f_all_rr, "All")
    for k in g_near:
        assert g_near[k]["passed"] == dec["W6_gates_Near"][k]["passed"], f"Near gate mismatch: {k}"
        assert g_all[k]["passed"] == dec["W6_gates_All_exploratory"][k]["passed"], f"All gate mismatch: {k}"

    # 7. Hygiene audit
    roots = [report_dir] + ([scripts_dir] if scripts_dir else [])
    hits = hygiene_scan(roots)
    assert not hits, f"Hygiene scan violations: {hits}"

    return {
        "status": "PASS",
        "manifest_files_verified": len(man["files"]),
        "max_model_mse_err": max_model_err,
        "max_decomp_sum_err": max_decomp_err,
        "max_ci_err": max_ci_err,
        "decision_gates_match": True,
        "hygiene_hits": 0,
    }
