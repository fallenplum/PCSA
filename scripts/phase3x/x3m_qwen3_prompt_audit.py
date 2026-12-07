"""Phase 3-X3M Step 1: Qwen3 Prompt Source, Leakage, Dataset Proxy & Consistency Audit (CPU).

Strict guardrails:
  - Sealed test set: ONLY touches the 578 train + 183 val eligible cells (`test_accessed = False`).
  - Audits BatteryMFormer `*_protocol_prompt.py` sources, `Qwen3_total.pkl` (1024-d),
    and learned Phase 3-0 `meta_emb` (64-d) for future leakage, dataset identity proxy strength,
    and capacity/protocol inconsistencies (special deep dive on RWTH).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import LOCAL_V10_ROOT, MANIFEST_PATH, QWEN3_PATH

PROMPT_DIR = REPO_ROOT.parent / "third_party" / "BatteryMFormer" / "Prompts"
OUT_DIR = REPO_ROOT / "reports" / "phase3x"

DATASET_TO_PROMPT_FILE: Dict[str, str] = {
    "CALCE": "CALCE_protocol_prompt.py",
    "HUST": "HUST_protocol_prompt.py",
    "ISU_ILCC": "ISU_ILCC_protocol_prompt.py",
    "MATR": "MATR_protocol_prompt.py",
    "MICH": "MICH_protocol_prompt.py",
    "RWTH": "RWTH_protocol_prompt.py",
    "SNL": "SNL_protocol_prompt.py",
    "Stanford_2": "Stanford_protocol_prompt.py",
    "Tongji": "Tongji_protocol_prompt.py",
    "UL_PUR": "UL_PUR_protocol_prompt.py",
}

FUTURE_KW_PAT = re.compile(
    r"(eol|rul|soh|lifetime|cycle life|remaining|fade|degrad|knee|failure|end of life|total cycles|after \d+ cycles|spent|80%)",
    re.I,
)


def _check_80_pct_contexts(txt: str) -> Tuple[int, int]:
    """Return (total_80pct_hits, non_soc_80pct_hits) to verify 80% never refers to EOL SOH."""
    lines_80 = [line.strip() for line in txt.splitlines() if "80%" in line]
    non_soc = [
        line for line in lines_80
        if ("SOC" not in line and "state-of-charge" not in line.lower())
    ]
    return len(lines_80), len(non_soc)


def run_qwen3_prompt_audit(
    p2b_cpu: Dict[str, Any],
    raw_meta: Dict[str, Any],
    feats_by_seed: Dict[int, Dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    """Audit Qwen3 prompt text files, uniqueness, dataset-ID predictability, and RWTH/PKL mismatches."""
    assert p2b_cpu["test_accessed"] is False

    with MANIFEST_PATH.open("r", newline="", encoding="utf-8") as f:
        man_rows = [
            r for r in csv.DictReader(f)
            if r["eligible_for_phase1"] == "True" and r["split"] in ("train", "val")
        ]
    by_fn = {r["file_name"]: r for r in man_rows}

    with QWEN3_PATH.open("rb") as f:
        qwen_dict = pickle.load(f)

    # Assemble aligned train (578) & val (183) raw Qwen3 vectors + metadata
    tr_fns = list(p2b_cpu["train"]["file_name"])
    va_fns = list(p2b_cpu["val"]["file_name"])
    tr_ds = list(p2b_cpu["train"]["dataset"])
    va_ds = list(p2b_cpu["val"]["dataset"])
    assert all(fn in qwen_dict for fn in tr_fns + va_fns)

    Q_tr = np.stack([np.asarray(qwen_dict[fn], dtype=np.float64).ravel() for fn in tr_fns], axis=0)
    Q_va = np.stack([np.asarray(qwen_dict[fn], dtype=np.float64).ravel() for fn in va_fns], axis=0)
    sm_tr = p2b_cpu["train"]["static_meta"].numpy().astype(np.float64)
    sm_va = p2b_cpu["val"]["static_meta"].numpy().astype(np.float64)

    # 1. Per-dataset prompt text audit + vector uniqueness + PKL/prefix consistency
    audit_rows: List[Dict[str, Any]] = []
    prompt_cap_re = re.compile(r"nominal capacity(?: of this battery)? is\s*([0-9.]+)\s*Ah", re.I)
    prompt_temp_re = re.compile(r"ambient temperature of this battery is\s*([0-9.]+)\s*degrees Celsius", re.I)

    rwth_pkl_stats: Dict[str, Any] = {}
    for ds, pfname in sorted(DATASET_TO_PROMPT_FILE.items()):
        pfile = PROMPT_DIR / pfname
        txt = pfile.read_text(encoding="utf-8", errors="ignore")
        kw_hits = sorted(set(m.group(0).lower() for m in FUTURE_KW_PAT.finditer(txt)))
        n80, n80_nonsoc = _check_80_pct_contexts(txt)
        caps = sorted(set(prompt_cap_re.findall(txt)))
        temps = sorted(set(prompt_temp_re.findall(txt)))

        ds_rows = [r for r in man_rows if r["dataset"] == ds]
        n_tr = sum(1 for r in ds_rows if r["split"] == "train")
        n_va = sum(1 for r in ds_rows if r["split"] == "val")
        n_ag = len(set(r["aging_condition_id"] for r in ds_rows))
        uniq_q = len(set(np.asarray(qwen_dict[r["file_name"]], dtype=np.float32).tobytes() for r in ds_rows))

        # Check PKL nominal capacity, SOC_interval, V limits across cells in dataset
        pkl_caps = set()
        pkl_vlims = set()
        pkl_socs = set()
        for r in ds_rows:
            fn = r["file_name"]
            sp = r["split"]
            rm_sd = raw_meta[sp]
            idx = rm_sd["file_name"].index(fn)
            pkl_caps.add(round(float(rm_sd["nom_q_ah"][idx]), 3))
            pkl_vlims.add((round(float(rm_sd["vmin_v"][idx]), 2), round(float(rm_sd["vmax_v"][idx]), 2)))
            pkl_socs.add(round(float(rm_sd["dod"][idx]), 3))

        # Identify explicit dataset-fingerprinting clues and discrepancies
        discrepancy_note = "Consistent static fields"
        if ds == "RWTH":
            discrepancy_note = (
                "SEVERE: Prompt claims 3 Ah, 2 C CC-only (3.5-3.9V), carbon; "
                "PKL has Q_nom=1.85 Ah (+62% bias), SOC=[0.2,0.8] (DoD=0.6 vs doc=1.0), "
                "+/-4.0A (~2.16C on 1.85Ah), CV stages present"
            )
            # Deep inspect all 48 RWTH PKLs (all in train, 0 in val/test)
            i_abs_meds, qd_maxes, cv_flags, docs, dods = [], [], [], [], []
            for r in ds_rows:
                with (LOCAL_V10_ROOT / r["pkl_rel_path"]).open("rb") as pf:
                    bd = pickle.load(pf)
                docs.append(float(bd.get("depth_of_charge") or 0.0))
                dods.append(float(bd.get("depth_of_discharge") or 0.0))
                has_cv = any(seg.get("voltage_in_V") is not None for seg in (bd.get("charge_protocol") or []))
                cv_flags.append(has_cv)
                for cyc in bd["cycle_data"][:10]:
                    ia = np.abs(np.asarray(cyc["current_in_A"], dtype=np.float64))
                    qd = np.asarray(cyc["discharge_capacity_in_Ah"], dtype=np.float64)
                    i_abs_meds.append(float(np.max(ia)))
                    qd_maxes.append(float(np.max(qd)))
            rwth_pkl_stats = {
                "n_cells": len(ds_rows),
                "prompt_q_nom_ah": 3.0,
                "pkl_q_nom_ah": 1.85,
                "pkl_soc_interval": "[0.2, 0.8]",
                "pkl_q_label_ah": 1.11,
                "pkl_depth_of_charge_vals": sorted(set(docs)),
                "pkl_depth_of_discharge_vals": sorted(set(dods)),
                "pkl_protocol_has_cv_pct": 100.0 * sum(cv_flags) / len(cv_flags),
                "early_max_abs_current_A_med": float(np.median(i_abs_meds)),
                "early_qd_max_Ah_med": float(np.median(qd_maxes)),
            }
        elif ds == "MATR":
            discrepancy_note = "Minor Vmax mismatch: Prompt says 'until reaching 3.6 V' vs PKL max_voltage=3.5 V"
        elif ds == "HUST":
            discrepancy_note = "Typo & header marker: 'until reaching 3.6 C' (V typo); singular 'Battery specification:'"
        elif ds == "CALCE":
            discrepancy_note = "Protocol comment bug: CX2_34/36-38 prompt uses 1 C despite comment stating true rate is 0.5 C"
        elif ds == "Tongji":
            discrepancy_note = "Temp label bug: Tongji2_CY25-05_1 prompt writes '45 degrees Celsius' despite 25C tag"
        elif ds == "ISU_ILCC":
            discrepancy_note = "High-precision PKL copy: exact 2-decimal SOC_interval (e.g. 72.03%) + unique manufacturer string"

        audit_rows.append({
            "dataset": ds,
            "prompt_file": pfname,
            "n_train": n_tr,
            "n_val": n_va,
            "n_aging_cond": n_ag,
            "n_unique_qwen3_vecs": uniq_q,
            "future_kw_hits": "|".join(kw_hits) if kw_hits else "NONE",
            "n_80pct_hits": n80,
            "n_non_soc_80pct": n80_nonsoc,
            "prompt_qnom_ah": "|".join(caps),
            "pkl_qnom_ah": "|".join(str(x) for x in sorted(pkl_caps)),
            "prompt_temp_c": "|".join(temps),
            "pkl_dod_vals": "|".join(str(x) for x in sorted(pkl_socs)),
            "discrepancy_or_fingerprint_note": discrepancy_note,
        })

    # 2. Quantify Dataset Identity Proxy & log(EOL) Variance Explained (Train -> Val)
    y_eol_tr = np.log(np.maximum(p2b_cpu["train"]["eol_cycle_number"].numpy().astype(np.float64), 1.0))
    y_eol_va = np.log(np.maximum(p2b_cpu["val"]["eol_cycle_number"].numpy().astype(np.float64), 1.0))

    proxy_metrics: List[Dict[str, Any]] = []

    def _eval_proxy(name: str, X_tr: np.ndarray, X_va: np.ndarray) -> None:
        sc = StandardScaler()
        Xt = sc.fit_transform(X_tr)
        Xv = sc.transform(X_va)
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf.fit(Xt, tr_ds)
        pred_ds = clf.predict(Xv)
        # Train-only class subset macro-F1 over val classes present in train (all 7 val datasets are in train)
        val_classes = sorted(set(va_ds))
        acc = float(accuracy_score(va_ds, pred_ds))
        mf1 = float(f1_score(va_ds, pred_ds, labels=val_classes, average="macro", zero_division=0))

        # Dataset classification upper bound vs log(EOL) R^2
        reg = Ridge(alpha=10.0)
        reg.fit(Xt, y_eol_tr)
        r2_tr = float(r2_score(y_eol_tr, reg.predict(Xt)))
        r2_va = float(r2_score(y_eol_va, reg.predict(Xv)))
        proxy_metrics.append({
            "representation": name,
            "dim": int(X_tr.shape[1]),
            "val_dataset_id_acc_pct": round(100.0 * acc, 2),
            "val_dataset_id_macro_f1_pct": round(100.0 * mf1, 2),
            "train_log_eol_r2": round(r2_tr, 4),
            "val_log_eol_r2": round(r2_va, 4),
        })

    _eval_proxy("static_meta_4d", sm_tr, sm_va)
    _eval_proxy("qwen3_raw_1024d", Q_tr, Q_va)
    for sd in (42, 2024):
        me_tr = feats_by_seed[sd]["train_feat_s100"][:, 64:128].numpy().astype(np.float64)
        me_va = feats_by_seed[sd]["val_feat"][:, 99, 64:128].numpy().astype(np.float64)
        _eval_proxy(f"meta_emb_seed{sd}_64d", me_tr, me_va)

    # Pure dataset one-hot reference for log(EOL) R^2 (using train datasets)
    all_tr_ds = sorted(set(tr_ds))
    oh_tr = np.array([[1.0 if d == x else 0.0 for x in all_tr_ds] for d in tr_ds], dtype=np.float64)
    oh_va = np.array([[1.0 if d == x else 0.0 for x in all_tr_ds] for d in va_ds], dtype=np.float64)
    reg_oh = Ridge(alpha=1.0).fit(oh_tr, y_eol_tr)
    proxy_metrics.append({
        "representation": "true_dataset_onehot",
        "dim": len(all_tr_ds),
        "val_dataset_id_acc_pct": 100.0,
        "val_dataset_id_macro_f1_pct": 100.0,
        "train_log_eol_r2": round(float(r2_score(y_eol_tr, reg_oh.predict(oh_tr))), 4),
        "val_log_eol_r2": round(float(r2_score(y_eol_va, reg_oh.predict(oh_va))), 4),
    })

    dest = (out_dir or OUT_DIR) / "x3m_qwen3_prompt_audit.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    return {
        "audit_rows": audit_rows,
        "proxy_metrics": proxy_metrics,
        "rwth_pkl_stats": rwth_pkl_stats,
        "total_cells_checked": len(tr_fns) + len(va_fns),
        "n_missing_in_qwen3": 0,
    }


if __name__ == "__main__":
    from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
    from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    rm = load_or_build_raw_meta_ir_cache(p2b)
    feats = {sd: load_or_build_frozen_feats(sd, p2b) for sd in (42, 2024)}
    res = run_qwen3_prompt_audit(p2b, rm, feats)
    print("RWTH deep check:", res["rwth_pkl_stats"])
    for pm in res["proxy_metrics"]:
        print("PROXY:", pm)
    for ar in res["audit_rows"]:
        print(ar["dataset"], "qnom:", ar["prompt_qnom_ah"], "vs", ar["pkl_qnom_ah"], "80%non_soc:", ar["n_non_soc_80pct"], "|", ar["discrepancy_or_fingerprint_note"])
