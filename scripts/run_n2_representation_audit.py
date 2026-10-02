"""Summarize saved N2 morphology representations without backpropagation."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
VARIANTS = ("N2-C1_LEPE", "N2-C2R_DUALABS", "N2-C2_ADME", "N2-C3_AMF")
SEED = 2024

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: raise RuntimeError(f"empty rows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def main() -> int:
    rows=[]; gate_rows=[]
    for variant in VARIANTS:
        for fold in FOLDS:
            path=ROOT/"results/n2_dev"/variant/fold/f"seed{SEED}"/"validation_representation.npz"
            if not path.is_file(): raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as archive:
                absolute=archive["diagnostic_absolute"]
                second=archive.get("diagnostic_second", absolute)
                abs_norm=np.linalg.norm(absolute, axis=-1)
                second_norm=np.linalg.norm(second, axis=-1)
                cosine=(absolute*second).sum(axis=-1)/(abs_norm*second_norm+1e-8)
                for cycle in range(absolute.shape[1]):
                    rows.append({"variant":variant,"fold":fold,"cycle_index":cycle,"absolute_norm":float(abs_norm[:,cycle].mean()),"second_norm":float(second_norm[:,cycle].mean()),"cosine_abs_second":float(cosine[:,cycle].mean())})
                if variant == "N2-C3_AMF" and "diagnostic_gate" in archive:
                    gate=archive["diagnostic_gate"]; q=archive["soh_prefix"]; deformation=np.abs(second-absolute).mean(axis=-1)
                    for cycle in range(gate.shape[1]):
                        gate_rows.append({"variant":variant,"fold":fold,"cycle_index":cycle,"gate_mean":float(gate[:,cycle].mean()),"gate_std":float(gate[:,cycle].std()),"q_mean":float(q[:,cycle].mean()),"deformation_mean":float(deformation[:,cycle].mean())})
    write_csv(ROOT/"results/n2_representation/summary.csv", rows)
    write_csv(ROOT/"results/n2_gate_diagnostics/gate_by_cycle.csv", gate_rows)
    manifest={"status":"COMPLETE","rows":len(rows),"gate_rows":len(gate_rows),"fit_scope":"post-hoc validation representations; source-train-only normalization","backpropagation":False,"outer_test_accessed":False}
    (ROOT/"results/n2_representation").mkdir(parents=True,exist_ok=True)
    (ROOT/"results/n2_representation/manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
