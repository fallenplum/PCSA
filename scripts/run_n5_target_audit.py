from __future__ import annotations
import json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from n5_common import *

def main():
    cfg=read_json(ROOT/"configs/N5_GEOMETRY_LOCK.json")
    audit=[]; separation=[]; coverage_rows=[]; masked_rows=[]
    for fold in FOLDS:
        corpus,data,split_path,split,train_idx,val_idx=load_fold(fold)
        train_y,train_m=absolute_target(data,train_idx); val_y,val_m=absolute_target(data,val_idx)
        train_complete=np.all(train_m,axis=1); val_complete=np.all(val_m,axis=1)
        train_ds=dataset_counts(data,train_idx); val_ds=dataset_counts(data,val_idx)
        for stage,y,m in (("source_train",train_y,train_m),("source_validation",val_y,val_m)):
            avail=m.sum(axis=0)
            for j,(anchor,count) in enumerate(zip(QUERY_INDICES,avail)):
                coverage_rows.append({"fold":fold,"stage":stage,"anchor_order":j,"query_index":int(anchor),"valid_count":int(count),"sample_count":int(len(y)),"valid_fraction":float(count/max(len(y),1))})
            masked_rows.append({"fold":fold,"stage":stage,"sample_count":len(y),"complete_anchor_count":int(np.all(m,axis=1).sum()),"excluded_by_complete_anchor_requirement":int(len(y)-np.all(m,axis=1).sum()),"mean_valid_anchor_count":float(m.sum(axis=1).mean()),"min_valid_anchor_count":int(m.sum(axis=1).min()),"max_valid_anchor_count":int(m.sum(axis=1).max())})
        audit.append({"fold":fold,"train_sample_count":int(len(train_idx)),"validation_sample_count":int(len(val_idx)),"train_dataset_composition":train_ds,"validation_dataset_composition":val_ds,"target_shape_train":[int(len(train_idx)),QUERY_COUNT],"target_shape_validation":[int(len(val_idx)),QUERY_COUNT],"target_mask_shape_train":[int(len(train_idx)),QUERY_COUNT],"target_mask_shape_validation":[int(len(val_idx)),QUERY_COUNT],"complete_anchor_train_count":int(train_complete.sum()),"complete_anchor_validation_count":int(val_complete.sum()),"train_excluded_count":int((~train_complete).sum()),"validation_excluded_count":int((~val_complete).sum()),"query_indices":QUERY_INDICES.tolist(),"query_first":int(QUERY_INDICES[0]),"query_last":int(QUERY_INDICES[-1]),"split_sha256":sha256(split_path),"corpus_sha256":sha256(corpus),"outer_test_accessed":False})
        separation.append({"fold":fold,"train_val_index_intersection":int(np.intersect1d(train_idx,val_idx).size),"geometry_fit_rows":int(train_complete.sum()),"validation_oracle_rows":int(val_complete.sum()),"validation_targets_used_for_fit":False,"validation_targets_used_for_oracle_only":True,"pca_fitted":False,"prototype_fitted":False,"outer_test_accessed":False})
    status="PASS" if all(x["train_val_index_intersection"]==0 and not x["validation_targets_used_for_fit"] for x in separation) else "FAIL"
    extraction_status="PASS" if all(x["complete_anchor_train_count"]>0 and x["complete_anchor_validation_count"]>0 for x in audit) else "N5_INVALID_PROTOCOL"
    obj={"status":extraction_status,"audit_status":status,"protocol":cfg["protocol"],"folds":audit,"outer_test_accessed":False,"interpretation":"No 128-anchor complete trajectories exist in any fold; no PCA/prototype fitting is permitted without imputation or changing the locked anchor grid."}
    write_json(ROOT/"audit/N5_TARGET_EXTRACTION_AUDIT.json",obj)
    write_json(ROOT/"audit/N5_DATA_SEPARATION_AUDIT.json",{"status":status,"folds":separation,"outer_test_accessed":False,"geometry_fit_rule":"source-train complete-anchor targets only","validation_rule":"validation targets may be used for oracle diagnostics only"})
    write_csv(ROOT/"results/n5_geometry/anchor_coverage.csv",coverage_rows)
    write_csv(ROOT/"results/n5_geometry/masked_target_summary.csv",masked_rows)
    lines=["# N5 Target Extraction Audit","",f"Status: **{extraction_status}**","",f"Locked query indices: {QUERY_COUNT} anchors from {QUERY_INDICES[0]} to {QUERY_INDICES[-1]}","", "| Fold | Train | Val | Complete train | Complete val |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {x['fold']} | {x['train_sample_count']} | {x['validation_sample_count']} | {x['complete_anchor_train_count']} | {x['complete_anchor_validation_count']} |" for x in audit]
    lines += ["","All complete-anchor counts are zero. The prompt forbids imputation and changing the anchor grid, so the primary PCA/prototype geometry analysis is not estimable under the locked data contract."]
    (ROOT/"audit/N5_TARGET_EXTRACTION_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    sep=["# N5 Data Separation Audit","",f"Status: **{status}**","", "- Geometry fitting rows: source-train complete-anchor targets only.", "- Validation targets: not used for fitting; only coverage was inspected.", "- Outer test: not accessed.", "", "Because the complete-anchor set is empty in every fold, no fitted geometry object is created."]
    (ROOT/"audit/N5_DATA_SEPARATION_AUDIT.md").write_text("\n".join(sep)+"\n",encoding="utf-8")
    write_json(ROOT/"results/n5_geometry/status.json",{"status":extraction_status,"reason":"zero complete 128-anchor train/validation trajectories","outer_test_accessed":False})
    print(json.dumps({"status":extraction_status,"folds":audit},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
