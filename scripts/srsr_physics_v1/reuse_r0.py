"""Authenticate thirty historical SR111-Flow controls using source arrays.

Previous target evaluation receipts are never opened.  Final target inference
is a separate entry point requiring this study's source-selection seal.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import data


WINDOWS = {"full": (101,5000), "near": (101,200), "mid": (201,500),
           "far800": (501,800), "far1000": (501,1000), "tail": (1001,5000)}
MEASURES = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
SOURCE_ALIASES = {
    "queries": ("queries", "selected_queries", "query_values"),
    "anchor": ("learned_anchor", "anchor", "anchors"),
    "prediction": ("prediction", "dense_prediction"),
    "ids": ("ids", "battery_ids"),
    "domains": ("domains", "datasets"),
    "target_encoded": ("target_encoded",),
    "score_mask": ("score_mask",),
    "loss_mask": ("loss_mask",),
    "anchor_label_encoded": ("anchor_label_encoded",),
    "anchor_capacity_state": ("anchor_capacity_state",),
    "query_records": ("query_records",),
}


def _require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _rows(rows):
    _require(len(rows) == 30, "R0_REQUIRES_THIRTY_AUTHENTICATED_FLOW_BINDINGS")
    keys = [(str(row["fold"]), int(row["seed"])) for row in rows]
    _require(len(set(keys)) == 30 and len(set(fold for fold,seed in keys)) == 10, "R0_TEN_LODO_THREE_SEED_IDENTITY")
    _require(set(seed for fold,seed in keys) == {31415,2024,1234}, "R0_REGISTERED_SEEDS_CHANGED")
    _require(all(row["encoder"] == "FLOW" for row in rows), "R0_FLOW_BINDINGS_ONLY")
    return rows


def _unit(row):
    return dict(name=f"REUSE__{row['fold']}__R0__{row['seed']}", phase="historical_reuse",
                context=row["fold"], fold=row["fold"], arm="R0", seed=int(row["seed"]))


def _row_sha(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def _authenticated_path(binding, row, prefix):
    """Only a file with the registered bytes can satisfy a candidate binding."""
    primary, expected = row[prefix+"_path"], row[prefix+"_sha256"]
    candidate_key = {"selected_checkpoint":"selected_checkpoint_candidates",
                     "source_archive":"source_archive_candidates",
                     "source_fit_receipt":"source_fit_receipt_candidates"}[prefix]
    candidates = list(dict.fromkeys([primary, *row.get(candidate_key,[])]))
    root = Path(binding["existing_root"])
    for candidate in candidates:
        path = root/candidate
        if path.is_file() and data.sha(path) == expected:
            return path
    raise RuntimeError("AUTHENTICATED_"+prefix.upper()+"_NOT_FOUND_OR_SHA_MISMATCH")


def _source_archive(path, pack):
    """Read an explicit source whitelist, align unique cell identities exactly."""
    values, schema = {}, {}
    with np.load(path,allow_pickle=False) as archive:
        for name, aliases in SOURCE_ALIASES.items():
            available = [key for key in aliases if key in archive.files]
            if not available:
                continue
            values[name] = np.array(archive[available[0]],copy=True)
            schema[name] = available[0]
            for alias in available[1:]:
                _require(np.array_equal(values[name],archive[alias],equal_nan=True) if values[name].dtype.kind in "fc"
                    else np.array_equal(values[name],archive[alias]), "AMBIGUOUS_SOURCE_SCHEMA_ALIAS")
    required = ("queries","ids","domains","target_encoded","score_mask")
    _require(all(key in values for key in required), "SOURCE_ARCHIVE_MISSING_IDENTITY_OR_LEGAL_SUPPORT")
    old_ids, current_ids = values["ids"].astype(str), np.asarray(pack["ids"]).astype(str)
    _require(len(set(old_ids)) == len(old_ids) and set(old_ids) == set(current_ids), "SOURCE_CELL_SUPPORT_CHANGED")
    positions = {value:index for index,value in enumerate(old_ids)}
    order = np.asarray([positions[value] for value in current_ids])
    values = {key:(value if key == "query_records" else value[order]) for key,value in values.items()}
    identity = {}
    for key in ("ids","domains","target_encoded","score_mask","loss_mask","anchor_label_encoded","anchor_capacity_state"):
        if key not in values:
            identity[key] = "NOT_STORED_IN_OLD_ARCHIVE"
            continue
        reference, current = values[key], np.asarray(pack[key])
        same = np.array_equal(reference,current,equal_nan=True) if reference.dtype.kind in "fc" else np.array_equal(reference.astype(str),current.astype(str)) if key in ("ids","domains") else np.array_equal(reference,current)
        _require(same, "SOURCE_ID_LABEL_MASK_MISMATCH_"+key.upper())
        identity[key] = "EXACT"
    _require(values["queries"].shape == (len(current_ids),128) and np.isfinite(values["queries"]).all(), "SOURCE_128_QUERY_GEOMETRY")
    _require(np.array_equal(pack["query_records"],data.QUERY), "CURRENT_QUERY_COORDINATES_CHANGED")
    if "query_records" in values:
        _require(np.array_equal(values["query_records"],data.QUERY), "OLD_QUERY_COORDINATES_CHANGED")
    return values, dict(schema=schema, identities=identity, reordered_by_exact_ID=not np.array_equal(order,np.arange(len(order))))


def interpolate(queries):
    coordinates = np.rint(np.linspace(101.,5000.,128))
    positions = np.arange(1.,5001.)
    return np.stack([np.interp(positions,coordinates,row,left=row[0],right=row[-1]) for row in np.asarray(queries,np.float64)])


def independent_score(dense, pack):
    """Native FP32 unit map, followed by independent FP64 cell/domain sums."""
    prediction, target, mask = np.asarray(dense), np.asarray(pack["target_encoded"]), np.asarray(pack["score_mask"])
    ids, domains = np.asarray(pack["ids"]).astype(str), np.asarray(pack["domains"]).astype(str)
    _require(prediction.shape == target.shape == mask.shape == (len(ids),5000) and mask.dtype == bool,
             "INDEPENDENT_R0_SCORING_GEOMETRY")
    _require(np.isfinite(prediction).all() and np.isfinite(target[mask]).all(), "INDEPENDENT_R0_NONFINITE_ARRAY")
    p = np.add(np.float32(.8),np.multiply(np.float32(.2),prediction.astype(np.float32))).astype(np.float64)
    y = np.add(np.float32(.8),np.multiply(np.float32(.2),target.astype(np.float32))).astype(np.float64)
    legal = mask & (y > .01)
    legal[:,:100] = False
    aggregates, all_cells = {}, []
    for window,(left,right) in WINDOWS.items():
        rows = []
        for index,cell_id in enumerate(ids):
            observed = np.flatnonzero(legal[index,left-1:right])+left-1
            if not len(observed):
                continue
            error = p[index,observed]-y[index,observed]
            bias = float(np.sum(error,dtype=np.float64)/len(observed))
            rows.append(dict(battery_id=str(cell_id),domain=str(domains[index]),window=window,points=len(observed),
                MAPE=float(100*np.sum(np.abs(error)/y[index,observed],dtype=np.float64)/len(observed)),
                MAE=float(np.sum(np.abs(error),dtype=np.float64)/len(observed)),
                RMSE=math.sqrt(float(np.sum(error*error,dtype=np.float64)/len(observed))),signed_bias=bias,
                level_MSE=bias*bias,centered_MSE=float(np.sum((error-bias)**2,dtype=np.float64)/len(observed))))
        sources = {}
        for source in sorted(set(row["domain"] for row in rows)):
            cells = [row for row in rows if row["domain"] == source]
            sources[source] = dict(cells=len(cells),points=sum(row["points"] for row in cells),
                **{key:sum(row[key] for row in cells)/len(cells) for key in MEASURES})
        points = sum(row["points"] for row in rows)
        aggregates[window] = dict(cells=len(rows),points=points,sources=sources,source_count=len(sources),
            point_MAPE=sum(row["MAPE"]*row["points"] for row in rows)/points if points else None,
            **{key:sum(source[key] for source in sources.values())/len(sources) if sources else None for key in MEASURES})
        all_cells.extend(rows)
    _require(aggregates["full"]["cells"] == len(ids), "R0_EVERY_FROZEN_CELL_REQUIRES_LEGAL_FUTURE_SUPPORT")
    return aggregates,all_cells


def _metric_difference(left,right):
    _require(isinstance(left,dict) and isinstance(right,dict) and set(left) == set(right), "R0_METRIC_KEYS_MISMATCH")
    maximum = 0.
    for key,value in left.items():
        expected = right[key]
        if isinstance(value,dict):
            maximum = max(maximum,_metric_difference(value,expected))
        elif isinstance(value,(float,int,np.number)) and expected is not None:
            maximum = max(maximum,abs(float(value)-float(expected)))
        else:
            _require(value == expected, "R0_METRIC_SUPPORT_OR_VALUE_MISMATCH")
    return maximum


def _predict(binding,row,pack,device):
    from . import runtime
    from .model import build
    checkpoint_path = _authenticated_path(binding,row,"selected_checkpoint")
    model,metadata = build("R0",int(row["seed"]),runtime.initializer(binding,int(row["seed"])))
    selected = torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    _require("model" in selected, "OLD_R0_CHECKPOINT_MODEL_STATE_REQUIRED")
    model.load_state_dict(selected["model"],strict=True)
    model.to(device).eval()
    before = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        before.update(name.encode())
        before.update(value.detach().cpu().contiguous().numpy().tobytes())
    queries,anchors = [],[]
    start = time.perf_counter()
    with torch.no_grad():
        for left in range(0,len(pack["ids"]),8):
            tensors = {key:torch.as_tensor(np.array(pack[key][left:left+8],copy=True),device=device)
                       for key in ("raw","point_mask","reference","features")}
            output = model(**runtime.inputs(tensors,slice(None)))
            queries.append(output["queries"].cpu().numpy().astype(np.float64))
            anchors.append(output["anchor"].cpu().numpy().astype(np.float64))
    q,a = np.concatenate(queries),np.concatenate(anchors)
    _require(np.isfinite(q).all() and np.isfinite(a).all(), "R0_NONFINITE_RESTORED_PREDICTION")
    after = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        after.update(name.encode())
        after.update(value.detach().cpu().contiguous().numpy().tobytes())
    _require(before.hexdigest() == after.hexdigest(), "R0_INFERENCE_CHANGED_WEIGHTS_OR_BUFFERS")
    output = dict(queries=q,learned_anchor=a,prediction=interpolate(q),inference_seconds=np.asarray(time.perf_counter()-start))
    del model,selected
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return output,dict(build=metadata,model_state_sha256=before.hexdigest(),weights_and_buffers_unchanged=True)


def _certify(binding,row,device):
    from . import runtime
    from scripts.signal_only_4lodo_epo import metrics
    private,public = Path(binding["private_root"]),Path(binding["public_root"])
    checkpoint = _authenticated_path(binding,row,"selected_checkpoint")
    source = _authenticated_path(binding,row,"source_archive")
    source_fit = _authenticated_path(binding,row,"source_fit_receipt")
    fit = data.read(source_fit)
    if "selected_checkpoint_sha256" in fit:
        _require(fit["selected_checkpoint_sha256"] == row["selected_checkpoint_sha256"], "OLD_R0_FIT_SELECTED_SHA_MISMATCH")
    if "selected_update" in fit:
        _require(int(fit["selected_update"]) == int(row["selected_update"]), "OLD_R0_SELECTED_UPDATE_MISMATCH")
    pack = data.load(binding,row["fold"],row["fold"],"val")
    _require(str(row["fold"]) not in set(np.asarray(pack["domains"]).astype(str)),"R0_SOURCE_CONTAINS_OUTER_TARGET_DOMAIN")
    reference,schema = _source_archive(source,pack)
    output,model_identity = _predict(binding,row,pack,device)
    tolerance = row["restore_tolerance"]
    atol,rtol = float(tolerance["atol"]),float(tolerance["rtol"])
    difference = np.abs(output["queries"]-reference["queries"])
    maximum = float(difference.max())
    restored = bool(np.allclose(output["queries"],reference["queries"],atol=atol,rtol=rtol))
    anchor_difference = None
    if "anchor" in reference:
        _require(reference["anchor"].shape == output["learned_anchor"].shape,"OLD_R0_ANCHOR_GEOMETRY")
        anchor_difference = float(np.max(np.abs(output["learned_anchor"]-reference["anchor"])))
        restored &= bool(np.allclose(output["learned_anchor"],reference["anchor"],atol=atol,rtol=rtol))
    if "prediction" in reference:
        _require(reference["prediction"].shape == (len(pack["ids"]),5000),"OLD_R0_DENSE_GEOMETRY")
        _require(np.max(np.abs(interpolate(reference["queries"])-reference["prediction"])) <= 1e-10,
                 "OLD_R0_SOURCE_INTERPOLATION_MISMATCH")
    native,cells = independent_score(output["prediction"],pack)
    primary,_ = metrics.score(output["prediction"],pack["target_encoded"],pack["score_mask"],pack["domains"],pack["ids"])
    metric_difference = _metric_difference(native,primary)
    _require(metric_difference <= 1e-10,"R0_SOURCE_INDEPENDENT_METRIC_REPLAY_FAIL")
    original_native,_ = independent_score(interpolate(reference["queries"]),pack)
    directory = private/"reused_R0"/row["name"]
    runtime.save_array(directory/"source.npz",**output,ids=pack["ids"],domains=pack["domains"],
        target_encoded=pack["target_encoded"],score_mask=pack["score_mask"],
        anchor_label_encoded=pack["anchor_label_encoded"],anchor_capacity_state=pack["anchor_capacity_state"])
    data.write(directory/"source_cells.json",cells)
    result = dict(status="DONE_WITH_EVIDENCE" if restored else "FAILED_RETAINED_REQUIRES_MATCHED_RETRAIN_OR_REPAIR",
        unit=_unit(row),binding_name=row["name"],binding_row_sha256=_row_sha(row),
        selected_checkpoint_sha256=data.sha(checkpoint),old_source_archive_sha256=data.sha(source),
        old_source_fit_receipt_sha256=data.sha(source_fit),selected_update=int(row["selected_update"]),
        lock_sha256=data.sha(binding["execution_lock"]),model_identity=model_identity,source_schema=schema,
        maximum_encoded_query_difference=maximum,maximum_encoded_anchor_difference=anchor_difference,
        tight_1e10_forward_target_met=maximum <= 1e-10 and (anchor_difference is None or anchor_difference <= 1e-10),
        registered_restore_tolerance=dict(atol=atol,rtol=rtol),registered_tolerance_passed=restored,
        source_validation=native,original_source_archive_score=original_native,
        old_to_replayed_source_score_maximum_difference=_metric_difference(native,original_native),
        independent_metric_maximum_difference=metric_difference,source_cells=len(pack["ids"]),
        restored_source_archive_sha256=data.sha(directory/"source.npz"),
        per_cell_metrics_sha256=data.sha(directory/"source_cells.json"),
        previous_target_receipts_opened=0,target_array_reads=0,new_training_updates=0,
        reuse_decision="ACCEPT_WITH_REGISTERED_FORWARD_TOLERANCE" if restored else "DO_NOT_REUSE",
        old_anchor_available="anchor" in reference,
        numerical_exactness_claim=bool(maximum == 0 and anchor_difference is not None and anchor_difference == 0),
        available_query_fields_bitwise_equal=bool(maximum == 0))
    data.write(public/"R0_source_certifications"/(row["name"]+".json"),result)
    return result


def certify_all(binding,rows,device="cuda"):
    from . import runtime
    runtime.initialize_environment()
    records,failures = [],[]
    for row in _rows(rows):
        try:
            records.append(_certify(binding,row,device))
            print("R0_SOURCE_CERTIFIED",row["name"],records[-1]["maximum_encoded_query_difference"],flush=True)
        except Exception as error:
            failure = dict(status="FAILED_RETAINED",binding_name=row["name"],type=type(error).__name__,
                           detail=str(error),traceback=traceback.format_exc())
            failures.append(failure)
            data.write(Path(binding["private_root"])/"reused_R0"/row["name"]/"SOURCE_FAILURE.json",failure)
    accepted = sum(record["registered_tolerance_passed"] for record in records)
    summary = dict(status="DONE_WITH_EVIDENCE" if accepted == 30 else "PARTIAL_WITH_RETAINED_FAILURES",
        expected_units=30,authenticated_units=len(records),accepted_units=accepted,
        failed_units=30-accepted,records=records,previous_target_receipts_opened=0,
        target_array_reads=0,new_training_updates=0,
        failures=[dict(binding_name=row["binding_name"],type=row["type"],private_detail_retained=True) for row in failures],
        implementation_sha256=data.sha(__file__))
    data.write(Path(binding["public_root"])/"R0_SOURCE_CERTIFICATION.json",summary)
    return summary


def evaluate_all(binding,rows,device="cuda"):
    from . import runtime
    from scripts.signal_only_4lodo_epo import metrics
    runtime.initialize_environment()
    private,public = Path(binding["private_root"]),Path(binding["public_root"])
    seal = data.read(public/"ALL_SOURCE_SELECTIONS_SEALED.json")
    _require(seal["status"] == "DONE_WITH_EVIDENCE" and seal["lock_sha256"] == data.sha(binding["execution_lock"]),
             "R0_REQUIRES_CURRENT_ALL_SOURCE_SELECTIONS_SEALED")
    source_summary = data.read(public/"R0_SOURCE_CERTIFICATION.json")
    _require(source_summary["accepted_units"] == 30 and source_summary["failed_units"] == 0,
             "R0_SOURCE_CERTIFICATION_INCOMPLETE")
    results = []
    for row in _rows(rows):
        certificate = data.read(public/"R0_source_certifications"/(row["name"]+".json"))
        _require(certificate["binding_row_sha256"] == _row_sha(row) and certificate["registered_tolerance_passed"],
                 "R0_SOURCE_CERTIFICATE_IDENTITY_CHANGED")
        _require(certificate["selected_checkpoint_sha256"] == data.sha(_authenticated_path(binding,row,"selected_checkpoint")),
                 "R0_SELECTED_CHECKPOINT_CHANGED_AFTER_SOURCE_CERTIFICATION")
        pack = data.load(binding,row["fold"],row["fold"],"test",target_allowed=True)
        _require(set(np.asarray(pack["domains"]).astype(str)) == {str(row["fold"])},"R0_TARGET_WRONG_DOMAIN_SUPPORT")
        output,identity = _predict(binding,row,pack,device)
        aggregates,cells = independent_score(output["prediction"],pack)
        primary,_ = metrics.score(output["prediction"],pack["target_encoded"],pack["score_mask"],pack["domains"],pack["ids"])
        discrepancy = _metric_difference(aggregates,primary)
        _require(discrepancy <= 1e-10,"R0_TARGET_INDEPENDENT_METRIC_REPLAY_FAIL")
        directory = private/"reused_R0"/row["name"]
        runtime.save_array(directory/"test.npz",**output,ids=pack["ids"],domains=pack["domains"],
            target_encoded=pack["target_encoded"],score_mask=pack["score_mask"],
            anchor_label_encoded=pack["anchor_label_encoded"],anchor_capacity_state=pack["anchor_capacity_state"])
        data.write(directory/"test_cells.json",cells)
        receipt = dict(status="DONE_WITH_EVIDENCE",unit=_unit(row),role="test",aggregate=aggregates,
            selected_checkpoint_sha256=certificate["selected_checkpoint_sha256"],selected_update=int(row["selected_update"]),
            prediction_archive_sha256=data.sha(directory/"test.npz"),per_cell_metrics_sha256=data.sha(directory/"test_cells.json"),
            source_certificate_sha256=data.sha(public/"R0_source_certifications"/(row["name"]+".json")),
            source_seal_sha256=data.sha(public/"ALL_SOURCE_SELECTIONS_SEALED.json"),
            lock_sha256=data.sha(binding["execution_lock"]),independent_metric_maximum_difference=discrepancy,
            model_identity=identity,new_training_updates=0,target_used_for_selection=False,previous_target_receipts_opened=0)
        data.write(public/"evaluations"/(_unit(row)["name"]+"__test.json"),receipt)
        results.append(receipt)
        print("R0_TARGET_EVALUATED",row["name"],flush=True)
    summary = dict(status="DONE_WITH_EVIDENCE",units=len(results),new_training_updates=0,
                   target_used_for_selection=False,previous_target_receipts_opened=0,records=results)
    data.write(public/"R0_TARGET_EVALUATION.json",summary)
    return summary
