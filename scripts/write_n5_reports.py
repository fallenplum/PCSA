from __future__ import annotations
import csv, hashlib, subprocess, sys, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from n5_common import FOLDS, QUERY_INDICES, SEED, CHECKPOINT_BRANCH
def read_json(p): return json.loads(p.read_text(encoding="utf-8"))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def main():
    obj=read_json(ROOT/"audit/N5_TARGET_EXTRACTION_AUDIT.json"); sep=read_json(ROOT/"audit/N5_DATA_SEPARATION_AUDIT.json")
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip(); head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(); parent=subprocess.check_output(["git","rev-parse","HEAD^"],cwd=ROOT,text=True).strip(); status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True).stdout.strip()
    import numpy, torch
    try:
        import sklearn; skver=sklearn.__version__
    except Exception: skver="unavailable"
    split_lines="\n".join(f"- {x['fold']}: source split SHA256 {x['split_sha256']}" for x in obj["folds"])
    provenance=f"""# N5 Git Provenance

- Repository: fallenplum/PCSA
- Parent branch: {CHECKPOINT_BRANCH}
- Parent SHA: {parent}
- Current branch: {branch}
- Current local SHA before final commit: {head}
- Working tree before final commit: {'clean' if not status else 'contains N5 artifacts pending commit'}
- Python: {sys.version.split()[0]}
- NumPy: {numpy.__version__}
- scikit-learn: {skver}
- PyTorch: {torch.__version__}
- Target extraction: scripts/run_n1a_input_attribution.py::AttributionDataset, fields soh_trajectory and trajectory_mask
- Absolute target conversion: encoded target * 0.2 + 0.8
- Query anchors: round(linspace(100, 4999, 128)), first {int(QUERY_INDICES[0])}, last {int(QUERY_INDICES[-1])}
- Source folds: HUST, ISU_ILCC, RWTH, MATR
- Outer test accessed: False

## Protocol boundary

## Fold split hashes

{split_lines}

The prompt requires PCA/prototype fitting on source-train rows with all 128 anchors valid and forbids target imputation. The target audit found zero such rows in every fold; all geometry-fitting objects were therefore withheld.
"""
    (ROOT/"audit/N5_GIT_PROVENANCE.md").write_text(provenance,encoding="utf-8")
    # Add split hashes from target audit to provenance.
    lines=["# N5 Main Report","","## Decision","",f"Final status: **N5_INVALID_PROTOCOL**","", "The locked target extraction contract cannot supply a nonempty complete-anchor matrix. No PCA, SVD, prototype, coefficient, or ridge geometry object was fitted."]
    lines += ["","## Fold counts","", "| Fold | Train | Validation | Complete train | Complete validation | Excluded train | Excluded validation |","|---|---:|---:|---:|---:|---:|---:|"]
    for x in obj["folds"]: lines.append(f"| {x['fold']} | {x['train_sample_count']} | {x['validation_sample_count']} | {x['complete_anchor_train_count']} | {x['complete_anchor_validation_count']} | {x['train_excluded_count']} | {x['validation_excluded_count']} |")
    counts_text=", ".join(f"{x['fold']}={x['train_sample_count']}/{x['validation_sample_count']}" for x in obj["folds"])
    lines += ["","## Required answers","",f"1. Complete 128-anchor trajectories: zero in all four folds. Source train/validation rows are {counts_text}.","2. Absolute SOH low-rank status: not estimable under the locked complete-anchor rule.","3. Shape-only low-rank status: not estimable.","4. First-difference geometry: not estimable.","5. Smallest rank at <=0.50% oracle ABS MAPE: undefined because no train-fitted PCA basis exists.","6. >=3/4 fold condition: not testable.","7. Effective rank and participation ratio: not computed.","8. k=8/k=16 validation coverage: not computed; validation masks were used for coverage audit only.","9. Prototype coverage <=1.00%: not tested; source-train prototype matrix is empty.","10. Prototype collapse: not applicable.","11. Shared versus dataset-specific geometry: not estimable.","12. Poorly covered datasets: all validation rows fail the complete 128-anchor requirement.","13. Train/validation coefficient distributions: not computed.","14. History-to-coefficient probe: NOT_RUN_PROTOCOL_BOUNDARY.","15. Low-rank prior decoder: not justified.","16. Prototype-memory decoder: not justified.","17. Shared/domain-conditioned prior: defer until target contract is repaired.","18. Oracle-only claims: anchor coverage is descriptive; no oracle reconstruction was produced.","19. Predictive claims: none are supported by N5.","20. N6: repair the target anchor contract first, then rerun N5 before any prior decoder experiment.",""]
    lines += ["## Data separation","", "Validation targets were not used for fitting. No target imputation was performed. The outer test was not accessed.", "", "## Status", "", "N5_INVALID_PROTOCOL"]
    (ROOT/"report/N5_MAIN_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (ROOT/"report/N5_LOW_RANK_REPORT.md").write_text("# N5 Low-Rank Report\n\nStatus: **NOT_RUN_PROTOCOL_BOUNDARY**. The complete source-train target matrix has zero rows in every fold; PCA/SVD was not fitted.\n",encoding="utf-8")
    (ROOT/"report/N5_SHAPE_GEOMETRY_REPORT.md").write_text("# N5 Shape Geometry Report\n\nStatus: **NOT_RUN_PROTOCOL_BOUNDARY**. SHAPE geometry requires a fitted complete-anchor target matrix; no imputation or alternate grid was allowed.\n",encoding="utf-8")
    (ROOT/"report/N5_PROTOTYPE_REPORT.md").write_text("# N5 Prototype Report\n\nStatus: **NOT_RUN_PROTOCOL_BOUNDARY**. KMeans prototypes were not fitted because the source-train complete-anchor set is empty.\n",encoding="utf-8")
    (ROOT/"report/N5_DATASET_GEOMETRY_REPORT.md").write_text("# N5 Dataset Geometry Report\n\nStatus: **NOT_RUN_PROTOCOL_BOUNDARY**. No train-fitted PCA basis exists for dataset centroid or transfer-ratio diagnostics.\n",encoding="utf-8")
    (ROOT/"report/N5_PREDICTABILITY_PROBE_REPORT.md").write_text("# N5 Predictability Probe Report\n\nStatus: **NOT_RUN_PROTOCOL_BOUNDARY**. The optional ridge probe requires source-train PCA coefficients, which cannot be obtained without a valid complete-anchor geometry fit.\n",encoding="utf-8")
    (ROOT/"report/N5_BASELINE_BOUNDARY.md").write_text("# N5 Baseline Boundary\n\nN4R's 1.685114% is a source-validation second-stage restart diagnostic from a validation-selected checkpoint. N5 produces no forecasting metric and does not compare oracle geometry quantities with that development diagnostic.\n",encoding="utf-8")
    (ROOT/"report/N5_DECISION.md").write_text("# N5 Decision\n\nFinal status: **N5_INVALID_PROTOCOL**.\n\nThe locked 128-anchor target grid reaches index 4999, while no source-train or source-validation battery has all 128 target anchors valid. The prompt forbids imputation and changing the grid. Repair the target extraction or horizon contract, then rerun N5. Do not start N6 prior-decoder training from this audit.\n",encoding="utf-8")
if __name__=="__main__": main()
