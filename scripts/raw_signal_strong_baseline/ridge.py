"""Sixteen preregistered subset/pooled Ridge grids, never refitting old controls."""
from __future__ import annotations

import numpy as np
from . import common as c, features
from scripts.condition_generalization import ridge as previous_solver
from scripts.condition_generalization import metrics

ALPHAS = previous_solver.ALPHAS


def _directory(unit):
    return c.PRIVATE / "ridge" / unit["unit_id"]


def select_alpha(risks):
    """Strict improvement above 1e-12; ties within tolerance choose larger alpha."""
    c.require(len(risks)==len(ALPHAS),"EXACT_NINE_ALPHA_RISKS_REQUIRED")
    best=0
    for i in range(1,len(ALPHAS)):
        value=float(risks[i]["mae"]);old=float(risks[best]["mae"])
        if value<old-1e-12 or abs(value-old)<=1e-12 and ALPHAS[i]>ALPHAS[best]:
            best=i
    return best


def _embed_coefficients(coefficients,variant):
    selected=np.concatenate((np.arange(520),520+features.column_indices(variant),np.asarray([880,881])))
    out=np.zeros((coefficients.shape[0],128,882),np.float64)
    out[:,:,selected]=coefficients
    return out


def fit_unit(unit,lock,*,train_pack=None,val_pack=None):
    """Fit exactly this registered nine-alpha grid using train/validation only."""
    from . import data
    c.require(unit in lock["ridge_units"] and unit["split"] in c.SPLITS
        and unit["variant"] in features.VARIANTS,"RIDGE_UNIT_NOT_IN_FROZEN_MATRIX")
    directory=_directory(unit);receipt_path=directory/"receipt.json"
    if receipt_path.exists():
        receipt=c.read(receipt_path)
        c.require(receipt["lock_sha256"]==c.sha(c.LOCK),"RIDGE_RECEIPT_LOCK_CHANGED")
        for item in receipt.get("files",[]):c.authenticated(c.PRIVATE,item)
        return receipt
    c.require(not (c.PUBLIC/"SELECTION_COMPLETE.json").exists(),"NEW_RIDGE_FIT_AFTER_SELECTION_SEAL_FORBIDDEN")
    train_pack=train_pack if train_pack is not None else data.load_pack(unit["split"],"train")
    val_pack=val_pack if val_pack is not None else data.load_pack(unit["split"],"val")
    c.require(not set(train_pack["ids"])&set(val_pack["ids"]),"TRAIN_VAL_CELL_OVERLAP")
    variant=unit["variant"]
    X=features.matrix(train_pack,variant);V=features.matrix(val_pack,variant)
    co,inter,support,solvers=previous_solver.fit_grid(X,train_pack["target_encoded"],
        train_pack["target_mask"],train_pack["anchor"].astype(np.float64))
    risks=[];max_zero_difference=0.
    padded=None if variant=="MEAN" else _embed_coefficients(co,variant)
    Z=None if variant=="MEAN" else features.matrix(val_pack,variant,zero_fill=True)
    for i,alpha in enumerate(ALPHAS):
        q=previous_solver.queries(V,val_pack["anchor"].astype(np.float64),co[i],inter[i])
        if padded is not None:
            zq=previous_solver.queries(Z,val_pack["anchor"].astype(np.float64),padded[i],inter[i])
            difference=float(np.max(np.abs(q-zq)))
            c.require(difference<=1e-10,"COLUMN_DELETE_ZERO_EMBEDDING_PREDICTION_MISMATCH")
            max_zero_difference=max(max_zero_difference,difference)
        dense=metrics.dense_from_queries(q)
        score,_=metrics.score(dense,val_pack["target_encoded"],val_pack["target_mask"],
            val_pack["ids"],val_pack["sources"],val_pack["split_groups"])
        value=score["full"]["mae"]
        c.require(value is not None and np.isfinite(value),"NO_FINITE_GROUP_MACRO_VALIDATION_RISK")
        risks.append({"alpha":alpha,"mae":value,"validation":score})
    chosen=select_alpha(risks)
    path=directory/"coefficients.npz"
    c.save_npz(path,coefficients=co,intercepts=inter,source_support=support,
        selected_index=np.asarray(chosen),alpha_grid=np.asarray(ALPHAS),query_cycles=c.query_cycles())
    selected_q=previous_solver.queries(V,val_pack["anchor"].astype(np.float64),co[chosen],inter[chosen])
    val_path=directory/"source_val.npz"
    c.save_npz(val_path,queries=selected_q,prediction=metrics.dense_from_queries(selected_q),
        target_encoded=val_pack["target_encoded"],target_mask=val_pack["target_mask"],
        ids=val_pack["ids"],sources=val_pack["sources"],split_groups=val_pack["split_groups"],
        anchor=val_pack["anchor"],target_support=np.asarray("V1.1"))
    result={"status":"COMPLETE","unit_id":unit["unit_id"],"split":unit["split"],
        "variant":variant,"model":unit.get("model","Ridge-"+variant),"seed":None,
        "lock_sha256":c.sha(c.LOCK),"selected_alpha":ALPHAS[chosen],"selected_index":chosen,
        "coefficient_sha256":c.sha(path),"feature_dimension":X.shape[1],
        "raw_feature_dimension":features.RAW_DIMENSIONS[variant],"train_cells":len(X),
        "train_features_sha256":features.array_hash(X),"val_features_sha256":features.array_hash(V),
        "selection_metric":"full_native_MAE_cell_then_protocol_pair_then_source_equal_weight",
        "tie_rule":"within_1e-12_choose_larger_alpha","alpha_grid":risks,
        "solver_groups":solvers,"factorizations":sum(s.get("factorizations",0) for s in solvers),
        "source_zero_query_count":int((support==0).sum()),"validation":risks[chosen]["validation"],
        "column_zero_fill_equivalence":{"kind":"algebraic_embedding_of_fitted_coefficients_no_extra_fit",
            "applicable":variant!="MEAN","max_validation_query_difference":max_zero_difference if variant!="MEAN" else None,
            "independent_refitting_equivalence_tested_synthetically":True},
        "new_fitted_grids":1,"alpha_candidates":len(ALPHAS),"new_neural_optimizer_updates":0,
        "files":[c.item(path),c.item(val_path)],"old_controls_refitted":False,"test_evaluations":0}
    c.write(receipt_path,result)
    c.write(directory/"DONE.json",{"status":"COMPLETE","lock_sha256":c.sha(c.LOCK),
        "unit_id":unit["unit_id"],"receipt_sha256":c.sha(receipt_path)})
    return result


def predict(unit,lock,pack):
    c.require(unit in lock["ridge_units"],"UNKNOWN_SELECTED_RIDGE_UNIT")
    directory=_directory(unit);r=c.read(directory/"receipt.json")
    c.require(r["status"]=="COMPLETE" and r["lock_sha256"]==c.sha(c.LOCK),"RIDGE_SELECTION_IDENTITY_CHANGED")
    for item in r["files"]:c.authenticated(c.PRIVATE,item)
    saved=c.load_npz(directory/"coefficients.npz")
    c.require(np.array_equal(saved["query_cycles"],c.query_cycles()) and
        np.array_equal(saved["alpha_grid"],np.asarray(ALPHAS)),"RIDGE_QUERY_OR_ALPHA_GRID_CHANGED")
    chosen=int(saved["selected_index"])
    c.require(chosen==r["selected_index"] and float(ALPHAS[chosen])==r["selected_alpha"],"SELECTED_ALPHA_CHANGED")
    X=features.matrix(pack,unit["variant"])
    c.require(X.shape[1]==r["feature_dimension"],"SELECTED_FEATURE_DIMENSION_CHANGED")
    return previous_solver.queries(X,pack["anchor"].astype(np.float64),
        saved["coefficients"][chosen],saved["intercepts"][chosen])


def replay_selected_baseline(split,trainpack,valpack):
    """Replay existing Bfull and B0 on validation, with no new fit or test access."""
    c.require(split in c.SPLITS,"UNKNOWN_BASELINE_SPLIT")
    receipt=c.read(c.OLD_PRIVATE/"ridge"/split/"receipt.json")
    for item in receipt["files"]:c.authenticated(c.OLD_PRIVATE,item)
    results=[]
    for name,variant in (("A+M","FULL"),("S+M","B0")):
        entry=next(g for g in receipt["grids"] if g["variant"]==name)
        coefficient_path=c.OLD_PRIVATE/"ridge"/split/(name.replace("+","_")+".npz")
        old=c.load_npz(coefficient_path)
        i=int(old["selected_index"])
        c.require(i==entry["selected_index"] and ALPHAS[i]==entry["selected_alpha"],"OLD_SELECTED_ALPHA_CHANGED")
        X=features.matrix(valpack,variant)
        q=previous_solver.queries(X,valpack["anchor"].astype(np.float64),old["coefficients"][i],old["intercepts"][i])
        dense=metrics.dense_from_queries(q)
        summary,_=metrics.score(dense,valpack["target_encoded"],valpack["target_mask"],
            valpack["ids"],valpack["sources"],valpack["split_groups"])
        metrics.assert_same(summary,entry["validation"])
        results.append({"model":"Ridge-"+name,"status":"PASS","selected_alpha":ALPHAS[i],
            "coefficient_sha256":c.sha(coefficient_path),"feature_dimension":X.shape[1],
            "source_val_full_MAE":summary["full"]["mae"],"reused_existing_coefficients":True,
            "new_fitted_grids":0,"test_values_read":False})
    return {"status":"PASS","split":split,"baseline_replays":results,"new_fitted_grids":0,
        "train_cells":len(trainpack["features"]),"val_cells":len(valpack["features"])}
