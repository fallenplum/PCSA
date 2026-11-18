"""Load authenticated cached physical VIQ and original LODO label roles."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import time

import numpy as np

from .observations import MODES, geometry, make_view

ROOT = Path(__file__).resolve().parents[2]
TAG = "shared_degradation_state_v1"
PRIVATE = ROOT / ".cache" / TAG
PUBLIC = ROOT / "results" / TAG
RESEARCH = ROOT / "research" / TAG
CONFIG = ROOT / "configs" / TAG
FOLDS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30, RWTH=48,
             SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)
GEOMETRY = ("q", "current", "dt", "mean_i", "valid", "timing", "gt_voltage")
VIEWS = ("features", "ref_idx", "ref_span", "ref_v", "ref_q", "ref_i", "knot_index", "knot_frac", "voltage_mask")
FORECAST = ("features", "valid", "ref_idx", "ref_span", "ref_v")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(tuple(a.shape)).encode() + a.tobytes()).hexdigest()


def load_physical(name, identity, physical_root=None):
    clean = (Path(physical_root) / (hashlib.sha256(name.encode()).hexdigest() + ".npz")
             if physical_root else Path(identity["path"]))
    if physical_root is None and sha(clean) != identity["sha256"]:
        raise ValueError("Historical physical-array archive identity differs")
    with np.load(clean, allow_pickle=False) as f:
        raw, valid = f["physical_viq"], f["point_mask"]
    if (array_sha(raw) != identity["input_array_sha256"]
            or array_sha(valid) != identity["mask_array_sha256"]):
        raise ValueError("Historical physical tensors differ")
    if not np.isfinite(raw[valid]).all():
        raise ValueError("Invalid value in the registered joint VIQ mask")
    return raw, valid


def prepare(binding, physical_root):
    identity = read(binding)
    cells = identity["cells"]
    if identity["physical_units"] != ["V", "A", "Ah"] or identity["domain_counts"] != FOLDS:
        raise ValueError("Frozen physical unit or cohort mismatch")
    if len(cells) != sum(FOLDS.values()):
        raise ValueError("Frozen count mismatch")
    by_domain = {key: defaultdict(int) for key in FOLDS}
    arrays = defaultdict(list)
    ids = sorted(cells)
    for j, name in enumerate(ids, 1):
        battery = cells[name]
        raw, valid = load_physical(name, battery, physical_root)
        geo = geometry(raw, valid)
        stats = by_domain[battery["domain"]]
        stats["cells"] += 1
        for phase in range(2):
            p = f"phase{phase}"
            for label, values in (("original_points", valid), ("retained_points", geo["valid"]),
                                  ("adjacent_edges", geo["edge"]), ("timing_proxy_edges", geo["timing"])):
                stats[f"{p}_{label}"] += int(values[:, phase].sum())
            stats[f"{p}_current_sign_mismatch"] += int((valid[:, phase] & (raw[:, phase, :, 1] * (1-2*phase) <= 0)).sum())
            raw_edge = valid[:, phase, 1:] & valid[:, phase, :-1]
            negative = np.diff(raw[:, phase, :, 2], axis=-1) < -1e-7
            stats[f"{p}_backward_Ah_edges"] += int((raw_edge & negative).sum())
        for mode in MODES:
            view = make_view(geo, mode)
            for key in VIEWS:
                arrays[f"{mode}/{key}"].append(view[key])
            stats[f"{mode}_supported_V_points"] += int(view["covered_mask"].sum())
            stats[f"{mode}_voltage_supported_cells"] += int(view["voltage_mask"].any())
            stats[f"{mode}_held_v_points"] += int(view["voltage_mask"].sum())
            stats[f"{mode}_reference_cells"] += int((view["ref_span"] > 0).any())
            if mode == "full":
                for key in GEOMETRY:
                    arrays[key].append(view[key])
        if j % 100 == 0:
            print("PREPARED_VIQ", j, flush=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    pack = PRIVATE / "OBSERVATIONS.npz"
    with pack.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, ids=np.asarray(ids), **{k: np.stack(v) for k, v in arrays.items()})
    pack.with_suffix(".tmp").replace(pack)
    report = dict(status="COMPLETE", units=dict(V="V", I="A", Q="Ah"), cells=len(ids),
                  data_role="input_only", target_label_reads=0,
                  phase_definition={"phase0":"cache positive current, charge",
                                    "phase1":"cache negative current, discharge"},
                  time_kind="conditional 3600*delta_Ah/abs(mean_A); no original timestamps",
                  source_binding_sha256=sha(binding), counts=by_domain)
    write(RESEARCH/"DATA_SUPPORT.json", report)
    write(PRIVATE/"OBSERVATIONS_RECEIPT.json", dict(sha256=sha(pack), created=time(), cells=len(ids),
                                                   data_support_sha256=sha(RESEARCH/"DATA_SUPPORT.json")))
    print("OBSERVATIONS_READY", len(ids), pack.stat().st_size, flush=True)


def role(baseline, fold, name, *, sealed=False):
    if name == "test" and not sealed:
        raise RuntimeError("Source selections must be sealed before target labels open")
    base = Path(baseline) / ".cache/viq_only_10lodo_v1/data/folds" / fold
    auth = {(r["fold"],r["file"]):r["sha256"] for r in
            read(CONFIG/"BENCHMARK_SOURCE_AUTHENTICATION.json")["source_metadata_files"]}
    for key in ("roles.json", "scaler.json", "reference_scaler.json"):
        if sha(base/key) != auth[fold,key]:
            raise ValueError(f"Frozen role metadata differs: {fold}/{key}")
    meta = base/(name+".json")
    if name != "test" and sha(meta) != auth[fold,meta.name]:
        raise ValueError(f"Frozen role receipt differs: {fold}/{name}")
    pack = meta.with_suffix(".npz")
    if sha(pack) != read(meta)["archive"]["sha256"]:
        raise ValueError(f"Frozen role archive differs: {fold}/{name}")
    with np.load(pack, allow_pickle=False) as data:
        keys = ("ids", "domains", "target_encoded", "loss_mask", "score_mask", "query_records",
                "anchor_label_encoded", "anchor_capacity_state")
        out = {key: data[key] for key in keys}
    if out["ids"].astype(str).tolist() != read(base/"roles.json")[name]:
        raise ValueError("Frozen battery order differs")
    if not np.array_equal(out["query_records"], read(CONFIG/"SPEC.json")["queries"]):
        raise ValueError("Frozen query grid differs")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding", required=True, type=Path)
    parser.add_argument("--physical-root", type=Path)
    args = parser.parse_args()
    prepare(args.binding, args.physical_root)


if __name__ == "__main__":
    main()
