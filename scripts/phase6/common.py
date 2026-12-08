"""Phase 6 Common Data, Features, Exact Multi-Prefix Evaluation & Runtime Utilities.

Self-contained (numpy/torch/scipy/sklearn only; zero lightgbm dependency) so it runs
identically on Local Windows RTX 4060 and Remote Linux RTX A6000.
Strictly enforces sealed test set (test_accessed == False).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64

PREFIX_GRID: Tuple[int, ...] = (10, 25, 50, 100)
K_BINS = 8
D_SEQ = 16
H_PHI = 34
HORIZON_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("H1", 1, 100),
    ("H2", 101, 500),
    ("H3", 501, 1000),
    ("H4", 1001, 5000),
)
EXCL_STANFORD2_RWTH: Tuple[str, ...] = ("Stanford_2", "RWTH")
EXCL_HUST_ISU_ILCC: Tuple[str, ...] = ("HUST", "ISU_ILCC")

DEFAULT_BUNDLE_PATH = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\phase6_bundle_notest.pt"
)


class C2SeqPoolNet(nn.Module):
    """Exact C2-EndpointRepeat / C2SeqPoolNet shared nonlinear endpoint backbone (11,052 params)."""

    def __init__(
        self,
        d_c1: int = 78,
        d_step: int = 24,
        d_seq: int = D_SEQ,
        h_phi: int = H_PHI,
        hidden_dim: int = 64,
        k_knots: int = 36,
    ) -> None:
        super().__init__()
        self.d_seq = int(d_seq)
        self.phi = nn.Sequential(
            nn.Linear(d_step, h_phi),
            nn.GELU(),
            nn.Linear(h_phi, h_phi),
            nn.GELU(),
            nn.Linear(h_phi, d_seq),
        )
        self.seq_norm = nn.LayerNorm(d_seq)
        self.head = nn.Sequential(
            nn.Linear(d_c1 + d_seq, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, k_knots),
        )
        with torch.no_grad():
            nn.init.normal_(self.head[-1].weight, std=1e-3)
            self.head[-1].bias.zero_()

    def encode_seq_steps(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.phi(x_seq)


def set_strict_fp32_determinism() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def resolve_and_verify_device(
    device_str: str,
    *,
    require_gpu: bool = False,
    expected_gpu_substr: Optional[str] = None,
) -> torch.device:
    """Resolve torch.device with strict GPU enforcement (never silently fallback when GPU is requested/required)."""
    dstr = str(device_str or "").strip()
    wants_cuda = require_gpu or dstr.lower().startswith("cuda")
    if wants_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"GPU requested/required (device={dstr!r}, require_gpu={require_gpu}), "
                "but torch.cuda.is_available() is False!"
            )
        if not dstr.lower().startswith("cuda"):
            dstr = "cuda:0"
        idx = 0 if ":" not in dstr else int(dstr.split(":")[1])
        n_dev = torch.cuda.device_count()
        if idx < 0 or idx >= n_dev:
            raise RuntimeError(f"Requested CUDA device index {idx} out of range (device_count={n_dev})")
        dev_name = torch.cuda.get_device_name(idx)
        if expected_gpu_substr and expected_gpu_substr.lower() not in dev_name.lower():
            raise RuntimeError(
                f"Designated server GPU mismatch: expected substring {expected_gpu_substr!r}, got {dev_name!r} on cuda:{idx}"
            )
        return torch.device(f"cuda:{idx}")
    return torch.device(dstr or "cpu")


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None and convert numpy/path values for strict JSON."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def safe_json_dumps(obj: Any, *, indent: Optional[int] = 2, sort_keys: bool = False) -> str:
    return json.dumps(sanitize_for_json(obj), indent=indent, sort_keys=sort_keys, allow_nan=False)


def write_strict_json(path: Path, obj: Any, *, indent: int = 2) -> None:
    path.write_text(safe_json_dumps(obj, indent=indent), encoding="utf-8")


def compute_ordered_id_sha256(file_names: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update("\n".join(str(x) for x in file_names).encode("utf-8"))
    return h.hexdigest()


def compute_data_version_hash(manifest_path: Path) -> str:
    """SHA256 over canonical train/val eligible_for_phase1=True rows in split_manifest.csv (zero test access)."""
    rows: List[str] = []
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp = r.get("split", "").strip()
            if sp in ("train", "val") and r.get("eligible_for_phase1", "").strip() == "True":
                rows.append(f"{sp},{r['file_name'].strip()},{r['dataset'].strip()},{r['pkl_sha256'].strip()}")
    rows.sort()
    h = hashlib.sha256()
    h.update("\n".join(rows).encode("utf-8"))
    return h.hexdigest()


def compute_preprocess_version_hash(repo_root: Path = REPO_ROOT) -> str:
    """SHA256 over normalized source bytes of core preprocessing pipelines."""
    rel_paths = (
        "scripts/birole_pr_mamba_phase0r/v10_causal_pipeline.py",
        "scripts/phase5_0/causal_seq_models.py",
        "scripts/phase6/vrcss_preflight.py",
        "scripts/phase6/common.py",
    )
    h = hashlib.sha256()
    for rel in rel_paths:
        p = Path(repo_root) / rel
        h.update(rel.encode("utf-8"))
        h.update(p.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8"))
    return h.hexdigest()


def compute_run_config_hash(config: Dict[str, Any]) -> str:
    return hashlib.sha256(safe_json_dumps(config, indent=None, sort_keys=True).encode("utf-8")).hexdigest()


def save_verified_prediction_npz(
    path: Path,
    arrays: Dict[str, Any],
    *,
    config_hash: str,
    covered_folds: Sequence[int],
    expected_n_folds: int,
    ordered_id_sha256: str,
    data_version_hash: str,
    preprocess_version_hash: str,
) -> None:
    folds_sorted = sorted(set(int(x) for x in covered_folds))
    is_complete = bool(
        len(folds_sorted) == int(expected_n_folds)
        and folds_sorted == list(range(int(expected_n_folds)))
    )
    payload = dict(arrays)
    payload.update({
        "config_hash": np.asarray(str(config_hash)),
        "covered_folds": np.asarray(folds_sorted, dtype=np.int64),
        "expected_n_folds": np.asarray(int(expected_n_folds), dtype=np.int64),
        "is_complete": np.asarray(is_complete, dtype=bool),
        "ordered_id_sha256": np.asarray(str(ordered_id_sha256)),
        "data_version_hash": np.asarray(str(data_version_hash)),
        "preprocess_version_hash": np.asarray(str(preprocess_version_hash)),
    })
    np.savez_compressed(path, **payload)


def validate_cached_prediction_npz(
    path: Path,
    *,
    expected_config_hash: Optional[str] = None,
    expected_n_folds: Optional[int] = None,
    expected_ordered_id_sha256: Optional[str] = None,
    require_complete: bool = True,
) -> Tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as exc:
        return False, f"load_error:{exc}"
    required = ("config_hash", "covered_folds", "expected_n_folds", "is_complete", "ordered_id_sha256")
    for k in required:
        if k not in z.files:
            return False, f"missing_meta:{k}"
    if require_complete and not bool(z["is_complete"].item()):
        return False, "incomplete_folds"
    cov = [int(x) for x in z["covered_folds"].tolist()]
    exp_n = int(z["expected_n_folds"].item())
    if expected_n_folds is not None and exp_n != int(expected_n_folds):
        return False, f"expected_n_folds_mismatch:{exp_n}!={expected_n_folds}"
    if require_complete and cov != list(range(exp_n)):
        return False, f"fold_coverage_mismatch:{cov}"
    if expected_config_hash is not None:
        got_h = str(z["config_hash"].item())
        if got_h != str(expected_config_hash):
            return False, f"config_hash_mismatch:{got_h[:8]}!={expected_config_hash[:8]}"
    if expected_ordered_id_sha256 is not None:
        got_id = str(z["ordered_id_sha256"].item())
        if got_id != str(expected_ordered_id_sha256):
            return False, "ordered_id_sha256_mismatch"
    return True, "OK"


def load_phase6_bundle(bundle_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(bundle_path) if bundle_path is not None else DEFAULT_BUNDLE_PATH
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False, "Refusing bundle with test_accessed != False"
    assert "test" not in bundle, "Sealed test split MUST NOT exist in Phase 6 bundle!"
    return bundle


def fit_transform_r_base_local(
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    raw_ev_by_S: Dict[int, Dict[str, Any]],
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit prefix medians & pooled train std strictly on tr_idx (bit-identical to Phase 4-3)."""
    n_tr = raw_tr_by_S[PREFIX_GRID[0]]["static"].shape[0]
    n_ev = raw_ev_by_S[PREFIX_GRID[0]]["static"].shape[0]
    tr_sel = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    def _fit_std(bname: str, scale_inv_sqrt: bool) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        d = raw_tr_by_S[PREFIX_GRID[0]][bname].shape[1]
        raw_stack = np.concatenate([raw_tr_by_S[S][bname][tr_sel] for S in PREFIX_GRID], axis=0)
        g_med = np.array(
            [
                float(np.median(raw_stack[np.isfinite(raw_stack[:, j]), j]))
                if np.any(np.isfinite(raw_stack[:, j]))
                else 0.0
                for j in range(d)
            ],
            dtype=np.float64,
        )
        tr_imp_S: Dict[int, np.ndarray] = {}
        ev_imp_S: Dict[int, np.ndarray] = {}
        for S in PREFIX_GRID:
            at = np.array(raw_tr_by_S[S][bname][tr_sel], dtype=np.float64, copy=True)
            ae = np.array(raw_ev_by_S[S][bname][ev_sel], dtype=np.float64, copy=True)
            for j in range(d):
                fin = np.isfinite(at[:, j])
                ms = float(np.median(at[fin, j])) if np.any(fin) else g_med[j]
                at[:, j] = np.where(fin, at[:, j], ms)
                ae[:, j] = np.where(np.isfinite(ae[:, j]), ae[:, j], ms)
            tr_imp_S[S] = at
            ev_imp_S[S] = ae

        st = np.concatenate([tr_imp_S[S] for S in PREFIX_GRID], axis=0)
        mu = np.mean(st, axis=0)
        sd = np.std(st, axis=0)
        fac = (1.0 / math.sqrt(float(d))) if (scale_inv_sqrt and d > 0) else 1.0

        def _tx(arr: np.ndarray) -> np.ndarray:
            out = np.zeros_like(arr)
            for j in range(d):
                if sd[j] > 1e-8:
                    out[:, j] = ((arr[:, j] - mu[j]) / sd[j]) * fac
            return out

        return _tx(st), {S: _tx(ev_imp_S[S]) for S in PREFIX_GRID}

    comm_tr, comm_ev = _fit_std("common_anchor", True)
    stat_tr, stat_ev = _fit_std("static", True)
    soh_tr, soh_ev = _fit_std("soh_dyn", True)
    init_tr, init_ev = _fit_std("init_3cyc", False)
    late_tr, late_ev = _fit_std("latest_3cyc", False)

    scale48 = 1.0 / math.sqrt(48.0)
    X_tr = np.concatenate([comm_tr, stat_tr, soh_tr, init_tr * scale48, late_tr * scale48], axis=1)
    X_ev = {
        S: np.concatenate([comm_ev[S], stat_ev[S], soh_ev[S], init_ev[S] * scale48, late_ev[S] * scale48], axis=1)
        for S in PREFIX_GRID
    }
    return X_tr, X_ev


def fit_transform_seq_v3_100_local(
    V_seq_tr: np.ndarray,
    V_valid_tr: np.ndarray,
    V_seq_ev: np.ndarray,
    V_valid_ev: np.ndarray,
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit imputation medians & z-normalization strictly on tr_idx over t in 3..100; scale by 1/sqrt(24)."""
    n_tr = V_seq_tr.shape[0]
    n_ev = V_seq_ev.shape[0]
    tr_sel = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    at = np.array(V_seq_tr[tr_sel], dtype=np.float64, copy=True)
    mt = np.array(V_valid_tr[tr_sel], dtype=bool, copy=True)
    ae = np.array(V_seq_ev[ev_sel], dtype=np.float64, copy=True)
    me = np.array(V_valid_ev[ev_sel], dtype=bool, copy=True)

    flat_tr = at.reshape(-1, 24)
    med = np.zeros(24, dtype=np.float64)
    for j in range(24):
        fin = np.isfinite(flat_tr[:, j])
        med[j] = float(np.median(flat_tr[fin, j])) if np.any(fin) else 0.0
        at[:, :, j] = np.where(np.isfinite(at[:, :, j]), at[:, :, j], med[j])
        ae[:, :, j] = np.where(np.isfinite(ae[:, :, j]), ae[:, :, j], med[j])

    flat_imp = at.reshape(-1, 24)
    mu = np.mean(flat_imp, axis=0)
    sd = np.std(flat_imp, axis=0)
    fac = 1.0 / math.sqrt(24.0)

    X_tr = np.zeros_like(at)
    X_ev = np.zeros_like(ae)
    for j in range(24):
        if sd[j] > 1e-8:
            X_tr[:, :, j] = ((at[:, :, j] - mu[j]) / sd[j]) * fac
            X_ev[:, :, j] = ((ae[:, :, j] - mu[j]) / sd[j]) * fac

    X_tr = np.where(mt[:, :, None], X_tr, 0.0)
    X_ev = np.where(me[:, :, None], X_ev, 0.0)
    return X_tr, mt, X_ev, me


def build_raw_r3_and_seq(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Load precomputed raw multi-prefix R3 blocks + LODO folds + B3 matrix (zero lightgbm dependency)."""
    tr = bundle["train"]
    va = bundle["val"]
    assert "raw_r3_tr" in bundle and "raw_r3_va" in bundle, "Bundle missing precomputed raw_r3_tr/va"
    raw_tr = bundle["raw_r3_tr"]
    raw_va = bundle["raw_r3_va"]

    tr_ds = np.asarray(tr["dataset"])
    unique_ds = sorted(set(tr_ds.tolist()))
    lodo_folds: List[Dict[str, Any]] = []
    for ds in unique_ds:
        va_idx = np.flatnonzero(tr_ds == ds)
        tr_idx = np.flatnonzero(tr_ds != ds)
        lodo_folds.append({"fold_name": ds, "tr_idx": tr_idx, "va_idx": va_idx})

    M_B3 = build_b3_interp_matrix_fp64()
    return {
        "raw_tr": raw_tr,
        "raw_va": raw_va,
        "lodo_folds": lodo_folds,
        "unique_tr_ds": unique_ds,
        "M_B3": M_B3,
        "V_seq_tr": tr["V_seq_v3_100"].numpy().astype(np.float64),
        "V_val_tr": tr["V_valid_v3_100"].numpy().astype(bool),
        "V_seq_va": va["V_seq_v3_100"].numpy().astype(np.float64),
        "V_val_va": va["V_valid_v3_100"].numpy().astype(bool),
    }


def prepare_fold_calibration_tensors(
    bundle: Dict[str, Any],
    pre: Dict[str, Any],
    *,
    tr_sp: Dict[str, Any],
    ev_sp: Dict[str, Any],
    raw_tr_sp: Dict[int, Dict[str, Any]],
    raw_ev_sp: Dict[int, Dict[str, Any]],
    V_seq_tr_raw: np.ndarray,
    V_val_tr_raw: np.ndarray,
    V_seq_ev_raw: np.ndarray,
    V_val_ev_raw: np.ndarray,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit all calibration standardization statistics STRICTLY on tr_idx."""
    n_tr = len(tr_sp["file_name"])
    n_ev = len(ev_sp["file_name"])
    tr_sel = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    X_r3_tr_st, X_r3_ev_by_S = fit_transform_r_base_local(raw_tr_sp, raw_ev_sp, tr_idx=tr_sel, ev_idx=ev_sel)
    X_seq_tr, m_seq_tr, X_seq_ev, m_seq_ev = fit_transform_seq_v3_100_local(
        V_seq_tr_raw, V_val_tr_raw, V_seq_ev_raw, V_val_ev_raw,
        tr_idx=tr_sel, ev_idx=ev_sel,
    )

    nt = len(tr_sel)
    X_r3_tr = np.stack([X_r3_tr_st[k * nt : (k + 1) * nt] for k in range(len(PREFIX_GRID))], axis=1)
    X_r3_ev = np.stack([X_r3_ev_by_S[S] for S in PREFIX_GRID], axis=1)

    a_tr = np.stack([raw_tr_sp[S]["a_S"][tr_sel] for S in PREFIX_GRID], axis=1).astype(np.float32)
    a_ev = np.stack([raw_ev_sp[S]["a_S"][ev_sel] for S in PREFIX_GRID], axis=1).astype(np.float32)

    def _extract_p_obs(sp: Dict[str, Any], sel: np.ndarray) -> np.ndarray:
        qp = sp["q_prefix"].numpy()[sel].astype(np.float64)
        qm = sp["q_prefix_valid"].numpy()[sel].astype(bool)
        N = qp.shape[0]
        out = np.full((N, len(PREFIX_GRID), K_BINS), 1.0 / K_BINS, dtype=np.float32)
        for si, S in enumerate(PREFIX_GRID):
            for i in range(N):
                sub_m = qm[i, max(0, S - 3) : S]
                if np.any(sub_m):
                    q_use = np.mean(qp[i, max(0, S - 3) : S][sub_m], axis=0)
                else:
                    valid_idx = np.flatnonzero(qm[i, :S])
                    if valid_idx.size > 0:
                        q_use = qp[i, valid_idx[-1]]
                    else:
                        continue
                s = float(np.sum(q_use))
                if s > 1e-6:
                    out[i, si] = (q_use / s).astype(np.float32)
        return out

    p_obs_tr = _extract_p_obs(tr_sp, tr_sel)
    p_obs_ev = _extract_p_obs(ev_sp, ev_sel)

    soh_tr = tr_sp["b0_soh_causal"].numpy()[tr_sel].astype(np.float64)
    soh_m_tr = tr_sp["b0_mask"].numpy()[tr_sel].astype(bool)
    qd_tr = tr_sp["qd_slot"].numpy()[tr_sel].astype(np.float64)
    cyc_m_tr = tr_sp["cycle_valid_mask"].numpy()[tr_sel].astype(bool)
    qp_tr = tr_sp["q_prefix"].numpy()[tr_sel].astype(np.float64)
    qpm_tr = tr_sp["q_prefix_valid"].numpy()[tr_sel].astype(bool)

    soh_ev = ev_sp["b0_soh_causal"].numpy()[ev_sel].astype(np.float64)
    soh_m_ev = ev_sp["b0_mask"].numpy()[ev_sel].astype(bool)
    qd_ev = ev_sp["qd_slot"].numpy()[ev_sel].astype(np.float64)
    cyc_m_ev = ev_sp["cycle_valid_mask"].numpy()[ev_sel].astype(bool)
    qp_ev = ev_sp["q_prefix"].numpy()[ev_sel].astype(np.float64)
    qpm_ev = ev_sp["q_prefix_valid"].numpy()[ev_sel].astype(bool)

    def _norm_1d(arr_tr, mask_tr, arr_ev, mask_ev):
        fin_tr = arr_tr[mask_tr & np.isfinite(arr_tr)]
        mu = float(np.mean(fin_tr)) if fin_tr.size > 0 else 0.0
        sd = max(float(np.std(fin_tr)) if fin_tr.size > 0 else 1.0, 1e-6)
        out_tr = np.where(mask_tr & np.isfinite(arr_tr), (arr_tr - mu) / sd, 0.0).astype(np.float32)
        out_ev = np.where(mask_ev & np.isfinite(arr_ev), (arr_ev - mu) / sd, 0.0).astype(np.float32)
        return out_tr, out_ev

    soh_n_tr, soh_n_ev = _norm_1d(soh_tr, soh_m_tr, soh_ev, soh_m_ev)
    qd_n_tr, qd_n_ev = _norm_1d(qd_tr, cyc_m_tr, qd_ev, cyc_m_ev)

    qp_n_tr = np.zeros_like(qp_tr, dtype=np.float32)
    qp_n_ev = np.zeros_like(qp_ev, dtype=np.float32)
    for k in range(K_BINS):
        qp_n_tr[:, :, k], qp_n_ev[:, :, k] = _norm_1d(qp_tr[:, :, k], qpm_tr, qp_ev[:, :, k], qpm_ev)

    R_tr = tr_sp["R"].numpy()[tr_sel].astype(np.float64)
    Rm_tr = tr_sp["R_mask"].numpy()[tr_sel].astype(bool)
    R_ev = ev_sp["R"].numpy()[ev_sel].astype(np.float64)
    Rm_ev = ev_sp["R_mask"].numpy()[ev_sel].astype(bool)
    Rn_tr = np.zeros_like(R_tr, dtype=np.float32)
    Rn_ev = np.zeros_like(R_ev, dtype=np.float32)
    for br in (0, 1):
        m_t = Rm_tr[:, :, br, :]
        m_e = Rm_ev[:, :, br, :]
        for ch in (0, 1):
            vals = R_tr[:, :, br, ch, :][m_t & np.isfinite(R_tr[:, :, br, ch, :])]
            mu = float(np.mean(vals)) if vals.size > 0 else 0.0
            sd = max(float(np.std(vals)) if vals.size > 0 else 1.0, 1e-6)
            Rn_tr[:, :, br, ch, :] = np.where(m_t & np.isfinite(R_tr[:, :, br, ch, :]), (R_tr[:, :, br, ch, :] - mu) / sd, 0.0).astype(np.float32)
            Rn_ev[:, :, br, ch, :] = np.where(m_e & np.isfinite(R_ev[:, :, br, ch, :]), (R_ev[:, :, br, ch, :] - mu) / sd, 0.0).astype(np.float32)

    t_grid_tr = np.broadcast_to((np.arange(1, PREFIX_LEN + 1, dtype=np.float32) / 100.0)[None, :], (len(tr_sel), PREFIX_LEN))
    t_grid_ev = np.broadcast_to((np.arange(1, PREFIX_LEN + 1, dtype=np.float32) / 100.0)[None, :], (len(ev_sel), PREFIX_LEN))
    cyc_feat_base_tr = np.stack([soh_n_tr, qd_n_tr, soh_m_tr.astype(np.float32), cyc_m_tr.astype(np.float32), t_grid_tr], axis=-1)
    cyc_feat_base_ev = np.stack([soh_n_ev, qd_n_ev, soh_m_ev.astype(np.float32), cyc_m_ev.astype(np.float32), t_grid_ev], axis=-1)

    cyc_feat_vrcss_tr = np.concatenate([cyc_feat_base_tr, qp_n_tr, qpm_tr[:, :, None].astype(np.float32)], axis=-1)
    cyc_feat_vrcss_ev = np.concatenate([cyc_feat_base_ev, qp_n_ev, qpm_ev[:, :, None].astype(np.float32)], axis=-1)

    cyc_any_tr = cyc_m_tr | soh_m_tr | np.any(Rm_tr, axis=(2, 3))
    cyc_any_ev = cyc_m_ev | soh_m_ev | np.any(Rm_ev, axis=(2, 3))

    return {
        "tr_sel": tr_sel,
        "ev_sel": ev_sel,
        "X_r3_tr": torch.from_numpy(X_r3_tr.astype(np.float32)),
        "X_r3_ev": torch.from_numpy(X_r3_ev.astype(np.float32)),
        "X_seq_tr": torch.from_numpy(X_seq_tr.astype(np.float32)),
        "m_seq_tr": torch.from_numpy(m_seq_tr),
        "X_seq_ev": torch.from_numpy(X_seq_ev.astype(np.float32)),
        "m_seq_ev": torch.from_numpy(m_seq_ev),
        "a_tr": torch.from_numpy(a_tr),
        "a_ev": torch.from_numpy(a_ev),
        "p_obs_tr": torch.from_numpy(p_obs_tr),
        "p_obs_ev": torch.from_numpy(p_obs_ev),
        "R_tr": torch.from_numpy(Rn_tr),
        "Rm_tr": torch.from_numpy(Rm_tr),
        "R_ev": torch.from_numpy(Rn_ev),
        "Rm_ev": torch.from_numpy(Rm_ev),
        "cyc_feat_base_tr": torch.from_numpy(cyc_feat_base_tr),
        "cyc_feat_base_ev": torch.from_numpy(cyc_feat_base_ev),
        "cyc_feat_vrcss_tr": torch.from_numpy(cyc_feat_vrcss_tr),
        "cyc_feat_vrcss_ev": torch.from_numpy(cyc_feat_vrcss_ev),
        "cyc_valid_tr": torch.from_numpy(cyc_any_tr),
        "cyc_valid_ev": torch.from_numpy(cyc_any_ev),
        "soh_target_tr": tr_sp["soh_target"][tr_sel].clone(),
        "soh_valid_tr": tr_sp["soh_label_valid"][tr_sel].clone(),
        "q_future_tr": tr_sp["q_future_fp16"][tr_sel].float(),
        "vrcss_valid_tr": tr_sp["vrcss_future_valid"][tr_sel].clone(),
        "dataset_tr": [tr_sp["dataset"][i] for i in tr_sel.tolist()],
        "aging_id_tr": tr_sp["aging_condition_id"].numpy()[tr_sel],
        "raw_tr_sp": raw_tr_sp,
        "V_seq_tr_raw": V_seq_tr_raw,
        "V_val_tr_raw": V_val_tr_raw,
    }


def compute_fixed_horizon_metrics(
    split_data: Dict[str, Any],
    delta_by_S: Dict[int, np.ndarray],
    anchor_by_S: Dict[int, np.ndarray],
    *,
    arm: str,
) -> List[Dict[str, Any]]:
    """Compute h=100/500/1000 & ALL_FUTURE between-domain bias and within-domain Spearman rho."""
    rows: List[Dict[str, Any]] = []
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    ds_arr = np.asarray(split_data["dataset"])
    n = len(ds_arr)
    excl_map = (
        ("ALL_VALID_DS", ()),
        ("EXCL_STANFORD2_RWTH", set(EXCL_STANFORD2_RWTH)),
        ("EXCL_HUST_ISU_ILCC", set(EXCL_HUST_ISU_ILCC)),
    )

    for S in PREFIX_GRID:
        targets: List[Tuple[str, np.ndarray, np.ndarray]] = []
        for h in (100, 500, 1000):
            c = S + h
            if c <= y_all.shape[1]:
                valid_h = (c <= eol_all) & lv_all[:, S - 1] & lv_all[:, c - 1]
                y_true_h = np.where(valid_h, y_all[:, c - 1] - y_all[:, S - 1], np.nan)
            else:
                valid_h = np.zeros(n, dtype=bool)
                y_true_h = np.full(n, np.nan, dtype=np.float64)
            targets.append((f"h={h}", valid_h, y_true_h))

        valid_all = np.zeros(n, dtype=bool)
        y_true_all = np.full(n, np.nan, dtype=np.float64)
        fut_c_by_i: List[Optional[np.ndarray]] = [None] * n
        for i in range(n):
            eol_i = int(eol_all[i])
            vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
            fut_c = vc[vc > S]
            if len(fut_c) > 0 and bool(lv_all[i, S - 1]):
                valid_all[i] = True
                y_true_all[i] = float(np.mean(y_all[i, fut_c - 1] - y_all[i, S - 1]))
                fut_c_by_i[i] = fut_c
        targets.append(("ALL_FUTURE", valid_all, y_true_all))

        pred_delta = delta_by_S[S]
        anc_S = anchor_by_S[S]
        for h_lbl, valid_m, y_true in targets:
            if h_lbl.startswith("h="):
                h_val = int(h_lbl.split("=")[1])
                y_pred = np.where(valid_m, (anc_S + pred_delta[:, h_val - 1]) - y_all[:, S - 1], np.nan)
            else:
                y_pred = np.full(n, np.nan, dtype=np.float64)
                for i in range(n):
                    if valid_m[i]:
                        fc = fut_c_by_i[i]
                        y_pred[i] = float(np.mean((anc_S[i] + pred_delta[i, fc - S - 1]) - y_all[i, S - 1]))

            for sub_lbl, excl in excl_map:
                sub_mask = valid_m & (~np.isin(ds_arr, list(excl)))
                nv = int(np.sum(sub_mask))
                if nv == 0:
                    continue
                val_ds = sorted(set(ds_arr[sub_mask].tolist()))
                yp_s, yt_s = y_pred[sub_mask], y_true[sub_mask]
                tot_mse = float(np.mean((yp_s - yt_s) ** 2))
                btw_sq, wth_sq = 0.0, 0.0
                max_abs_bias = 0.0
                rhos: List[float] = []
                for d in val_ds:
                    m_d = sub_mask & (ds_arr == d)
                    n_d = int(np.sum(m_d))
                    pd_a, td_a = y_pred[m_d], y_true[m_d]
                    b_d = float(np.mean(pd_a) - np.mean(td_a))
                    max_abs_bias = max(max_abs_bias, abs(b_d))
                    w_d = (pd_a - np.mean(pd_a)) - (td_a - np.mean(td_a))
                    btw_sq += n_d * (b_d * b_d)
                    wth_sq += float(np.sum(w_d * w_d))
                    if n_d >= 5 and np.std(pd_a) > 1e-12 and np.std(td_a) > 1e-12:
                        rho_d = float(spearmanr(pd_a, td_a).statistic)
                        if math.isfinite(rho_d):
                            rhos.append(rho_d)

                all_pd_dm, all_td_dm = [], []
                for d in val_ds:
                    m_d = sub_mask & (ds_arr == d)
                    if int(np.sum(m_d)) >= 2:
                        all_pd_dm.append(y_pred[m_d] - np.mean(y_pred[m_d]))
                        all_td_dm.append(y_true[m_d] - np.mean(y_true[m_d]))
                if all_pd_dm:
                    p_cat = np.concatenate(all_pd_dm)
                    t_cat = np.concatenate(all_td_dm)
                    pooled_rho = float(spearmanr(p_cat, t_cat).statistic) if (np.std(p_cat) > 1e-12 and np.std(t_cat) > 1e-12) else float("nan")
                else:
                    pooled_rho = float("nan")

                btw_mse = btw_sq / float(nv)
                wth_mse = wth_sq / float(nv)
                rows.append({
                    "subset": sub_lbl,
                    "S": int(S),
                    "horizon": h_lbl,
                    "arm": arm,
                    "n_valid_cells": nv,
                    "n_valid_datasets": len(val_ds),
                    "total_mse": round(tot_mse, 7),
                    "between_bias_mse": round(btw_mse, 7),
                    "within_demeaned_mse": round(wth_mse, 7),
                    "between_share_pct": round(100.0 * btw_mse / max(tot_mse, 1e-12), 2),
                    "max_abs_domain_bias": round(max_abs_bias, 6),
                    "within_spearman_macro": round(float(np.mean(rhos)), 4) if rhos else float("nan"),
                    "within_spearman_pooled": round(pooled_rho, 4) if math.isfinite(pooled_rho) else float("nan"),
                })
    return rows


def summarize_dataset_equal(pooled_eval: Dict[str, Any]) -> Dict[str, float]:
    by_ds = pooled_eval["by_dataset"]
    return {
        "macro_ds_point_mape_pct": float(np.nanmean([v["point_mape_pct"] for v in by_ds.values()])),
        "macro_ds_cell_mape_pct": float(np.nanmean([v["cell_mape_pct"] for v in by_ds.values()])),
        "macro_ds_point_chg_mse": float(np.nanmean([v["point_change_mse"] for v in by_ds.values()])),
        "macro_ds_cell_chg_mse": float(np.nanmean([v["cell_change_mse"] for v in by_ds.values()])),
    }


def measure_flops_torch_module(fn, *args, **kwargs) -> int:
    try:
        from torch.profiler import ProfilerActivity, profile
        act = ProfilerActivity.CPU
        if any(torch.is_tensor(a) and a.is_cuda for a in args):
            act = ProfilerActivity.CUDA
        with torch.no_grad():
            with profile(activities=[ProfilerActivity.CPU, act] if act != ProfilerActivity.CPU else [ProfilerActivity.CPU], with_flops=True) as prof:
                fn(*args, **kwargs)
        return int(sum(e.flops for e in prof.key_averages() if e.flops))
    except Exception:
        return -1
