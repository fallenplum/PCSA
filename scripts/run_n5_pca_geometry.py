from __future__ import annotations
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from n5_common import FOLDS, write_csv

def placeholder(path, fields, rows):
    write_csv(path, rows, fields)

def main():
    audit=json.loads((ROOT/"audit/N5_TARGET_EXTRACTION_AUDIT.json").read_text(encoding="utf-8"))
    status="NOT_RUN_PROTOCOL_BOUNDARY" if audit["status"]=="N5_INVALID_PROTOCOL" else "READY"
    geom=ROOT/"results/n5_geometry"; geom.mkdir(parents=True,exist_ok=True)
    rows=[{"status":status,"fold":f,"view":v,"metric_type":"ORACLE_GEOMETRY_ONLY","reason":"zero complete 128-anchor trajectories; PCA without imputation is forbidden"} for f in FOLDS for v in ("ABS","SHAPE","DIFF")]
    for name in ("abs_pca_summary.csv","shape_pca_summary.csv","diff_pca_summary.csv"):
        placeholder(geom/name,["status","fold","view","metric_type","reason"],rows)
    placeholder(geom/"singular_spectrum.csv",["status","fold","view","reason"],rows)
    placeholder(geom/"effective_rank.csv",["status","fold","view","reason"],rows)
    placeholder(geom/"masked_geometry_diagnostic.csv",["status","fold","view","available_anchor_coverage_source_train","available_anchor_coverage_source_validation","reason"],[{"status":"MASKED_COVERAGE_ONLY","fold":f,"view":v,"available_anchor_coverage_source_train":"see anchor_coverage.csv","available_anchor_coverage_source_validation":"see anchor_coverage.csv","reason":"descriptive mask coverage; no imputation, PCA, SVD, or reconstruction"} for f in FOLDS for v in ("ABS","SHAPE","DIFF")])
    base=ROOT/"results"
    proto=base/"n5_prototypes"; proto.mkdir(parents=True,exist_ok=True)
    for name in ("prototype_summary.csv","cluster_statistics.csv","oracle_validation_coverage.csv","prototype_trajectories.csv"):
        placeholder(proto/name,["status","metric_type","reason"],[{"status":status,"metric_type":"ORACLE_GEOMETRY_ONLY","reason":"prototype fitting requires nonempty complete-anchor train targets"}])
    ds=base/"n5_dataset_geometry"; ds.mkdir(parents=True,exist_ok=True)
    for name in ("per_dataset_reconstruction.csv","latent_centroids.csv","geometry_transfer_ratio.csv"):
        placeholder(ds/name,["status","metric_type","reason"],[{"status":status,"metric_type":"ORACLE_GEOMETRY_ONLY","reason":"no train-fitted PCA basis exists"}])
    coef=base/"n5_coefficients"; coef.mkdir(parents=True,exist_ok=True)
    for name in ("train_coefficients_k8.csv","val_oracle_coefficients_k8.csv","train_coefficients_k16.csv","val_oracle_coefficients_k16.csv","distribution_shift.csv"):
        placeholder(coef/name,["status","metric_type","reason"],[{"status":status,"metric_type":"ORACLE_GEOMETRY_ONLY","reason":"coefficient extraction requires a fitted PCA basis"}])
    pred=base/"n5_predictability"; pred.mkdir(parents=True,exist_ok=True)
    placeholder(pred/"ridge_probe_summary.csv",["status","metric_type","reason"],[{"status":"NOT_RUN_PROTOCOL_BOUNDARY","metric_type":"DIAGNOSTIC_ONLY","reason":"optional history-to-coefficient probe skipped because no valid target geometry can be fitted"}])
    placeholder(pred/"decoded_trajectory_summary.csv",["status","metric_type","reason"],[{"status":"NOT_RUN_PROTOCOL_BOUNDARY","metric_type":"ORACLE_GEOMETRY_ONLY","reason":"no PCA coefficient target"}])
    print(json.dumps({"status":status,"reason":"complete-anchor set empty in all folds"},ensure_ascii=False))

if __name__=="__main__": main()
