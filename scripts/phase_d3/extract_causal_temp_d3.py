#!/usr/bin/env python3
"""Gate 0.2: Extract strictly causal observed temperature <= S (S={10,25,50,100}) from whitelisted train/val pkls.

Strictly forbids sealed test access (`load_train_val_whitelist` -> 761 cells only).
Verifies exact match at S=100 against phase3x_raw_meta_ir.pt:temp_med_c_le100 (< 1e-5).
"""

from __future__ import annotations

import concurrent.futures
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.phase6.vrcss_preflight import LOCAL_V10_ROOT, MANIFEST_PATH, load_train_val_whitelist

BUNDLE_PATH = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\phase6_bundle_notest.pt"
)
META_PATH = REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt"
OUT_CACHE_PATH = BUNDLE_PATH.parent / "d3_causal_temp_notest.npz"
PREFIXES = (10, 25, 50, 100)


def _extract_temp_worker(task: Tuple[str, str, str]) -> Tuple[str, str, np.ndarray]:
    sp, fn, pkl_path = task
    assert sp in ("train", "val"), f"Refusing forbidden split: {sp} ({fn})"
    with open(pkl_path, "rb") as f:
        bdata = pickle.load(f)

    by_S = {S: [] for S in PREFIXES}
    for cyc in bdata["cycle_data"]:
        cn_raw = cyc.get("cycle_number")
        if cn_raw is None:
            continue
        cn = int(cn_raw)
        if not (1 <= cn <= 100):
            continue
        t_arr = cyc.get("temperature_in_C")
        if t_arr is None:
            continue
        t_np = np.asarray(t_arr, dtype=np.float64)
        t_fin = t_np[np.isfinite(t_np)]
        if t_fin.size > 0:
            med_c = float(np.median(t_fin))
            for S in PREFIXES:
                if cn <= S:
                    by_S[S].append(med_c)

    out_vals = np.array(
        [float(np.median(by_S[S])) if len(by_S[S]) > 0 else np.nan for S in PREFIXES],
        dtype=np.float64,
    )
    return sp, fn, out_vals


def main() -> None:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    meta = torch.load(META_PATH, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta

    wl = load_train_val_whitelist(MANIFEST_PATH, LOCAL_V10_ROOT)
    assert len(wl) == 761, f"Expected 761 whitelisted train+val cells, got {len(wl)}"
    assert set(k[0] for k in wl.keys()) == {"train", "val"}

    tasks: List[Tuple[str, str, str]] = []
    for sp in ("train", "val"):
        for fn in bundle[sp]["file_name"]:
            assert (sp, fn) in wl, f"Missing ({sp}, {fn}) in train/val whitelist"
            tasks.append((sp, fn, wl[(sp, fn)]["pkl_path"]))

    print(f"[TEMP] Extracting causal temperature <= S={PREFIXES} from {len(tasks)} whitelisted pkls...")
    results: Dict[Tuple[str, str], np.ndarray] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for sp, fn, vals in ex.map(_extract_temp_worker, tasks, chunksize=8):
            results[(sp, fn)] = vals

    save_dict = {
        "test_accessed": np.array([False]),
        "prefixes": np.array(PREFIXES, dtype=np.int32),
    }
    for sp in ("train", "val"):
        flist = list(bundle[sp]["file_name"])
        mat = np.stack([results[(sp, fn)] for fn in flist], axis=0)  # (N, 4)
        ref_100 = np.asarray(meta[sp]["temp_med_c_le100"], dtype=np.float64)
        fin_ref = np.isfinite(ref_100)
        fin_new = np.isfinite(mat[:, 3])
        assert np.array_equal(fin_ref, fin_new), f"Finite mask mismatch at S=100 in {sp}"
        max_diff = float(np.max(np.abs(mat[fin_new, 3] - ref_100[fin_new])))
        print(
            f"[TEMP {sp:5s}] S=10/25/50/100 finite counts: {[int(np.isfinite(mat[:, k]).sum()) for k in range(4)]} "
            f"| S=100 max|diff vs meta|={max_diff:.2e}"
        )
        assert max_diff < 1e-5, f"S=100 mismatch vs meta in {sp}: {max_diff}"
        save_dict[f"{sp}_files"] = np.array(flist)
        save_dict[f"{sp}_temp"] = mat

    np.savez_compressed(OUT_CACHE_PATH, **save_dict)
    print(f"[TEMP] Saved verified causal temperature cache: {OUT_CACHE_PATH}")


if __name__ == "__main__":
    main()
