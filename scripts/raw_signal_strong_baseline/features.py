"""Frozen S/F/M coordinates and preregistered RAW-content interventions.

F's numeric columns reuse the previous split's feature scaler verbatim. MEAN
is separately formed in original P0 RAW units using exactly the same Mstar,
then standardized using supported training cells only. No targets are read.
"""
from __future__ import annotations

import hashlib
import json
import numpy as np
import torch

from scripts.causal_delta_bridge import ridge as legacy
from src.models.causal_delta_bridge import prepare_raw_slots

VARIANTS = ("I", "V", "Q", "VQ", "EARLY", "LATE", "ENDS", "MEAN")
RAW_DIMENSIONS = {"I": 120, "V": 120, "Q": 120, "VQ": 240,
                  "EARLY": 90, "LATE": 90, "ENDS": 180, "MEAN": 90}
FEATURE_SCHEMA = "RAW_SIGNAL_S520_F360_M2_V1"
MEAN_SCALER_SCHEMA = "RAW_SIGNAL_MEAN_NATIVE_SUPPORTED_TRAIN_COLUMNS_V1"
SCALE_FLOOR = 1e-6
require = legacy.require


def column_indices(variant):
    """Return indices within F, preserving [block,phase,channel,bin] order."""
    require(variant in VARIANTS or variant in ("FULL", "B0"), "UNKNOWN_RAW_CONTENT_VARIANT")
    keep = np.zeros((4, 2, 3, 15), dtype=np.bool_)
    if variant == "FULL":
        keep[:] = True
    elif variant in ("V", "I", "Q", "VQ"):
        channels = {"V": (0,), "I": (1,), "Q": (2,), "VQ": (0, 2)}[variant]
        keep[:, :, channels, :] = True
    elif variant in ("EARLY", "LATE", "ENDS"):
        blocks = {"EARLY": (0,), "LATE": (3,), "ENDS": (0, 3)}[variant]
        keep[blocks, :, :, :] = True
    elif variant == "MEAN":
        raise ValueError("MEAN_HAS_NEW_POOLED_COLUMNS_NOT_A_SUBSET")
    result = np.flatnonzero(keep.reshape(360)).astype(np.int64)
    require(len(result) == (360 if variant == "FULL" else 0 if variant == "B0" else RAW_DIMENSIONS[variant]),
            "RAW_COLUMN_COUNT_CHANGED")
    return result


def schema():
    return {"schema": FEATURE_SCHEMA, "field_order": ["S[0:520]", "F[520:880]", "M[880:882]"],
        "shared_dimension": 520, "raw_dimension": 360, "metadata_dimension": 2,
        "raw_shape": [4, 2, 3, 15], "cycle_blocks": [[1,25],[26,50],[51,75],[76,100]],
        "channels": ["V", "I", "Q"], "bins_per_phase": 15,
        "bin_semantics": "fixed stored resampling coordinates, not verified SOC alignment",
        "channel_time_column_selection": {v: column_indices(v).tolist() for v in VARIANTS if v != "MEAN"},
        "raw_dimension_by_variant": RAW_DIMENSIONS,
        "subset_scale": "original split-train feature columns; no subset refitting",
        "mean_source": "required RAW_unstandardized from authenticated existing P0 prefix",
        "mean_support": "same fixed-first-five Mstar as all arms; block valid point counts",
        "mean_scaler": "current split train supported cells; population std floor 1e-6",
        "EARLY_LIMIT": "restricts VIQ only; all arms retain SOH1:100 and SOH100 anchor",
        "S_LIMIT": "common mask and coverage are retained; not strict SOH-only",
        "new_reference_delta_or_future_features": False}


def _validate_prefix(pack):
    needed = ("RAW", "RAW_unstandardized", "S", "soh_mask", "point_mask", "anchor", "metadata")
    require(all(k in pack for k in needed), "PREFIX_AND_NATIVE_RAW_FIELDS_REQUIRED")
    raw = np.asarray(pack["RAW"])
    require(raw.dtype == np.float32 and raw.ndim == 5 and raw.shape[1:] == (100,2,3,150)
            and len(raw)>0, "MATCHED_STANDARDIZED_RAW_B100_2_3_150_REQUIRED")
    n = len(raw)
    native = np.asarray(pack["RAW_unstandardized"])
    require(native.shape == raw.shape and np.issubdtype(native.dtype, np.floating), "NATIVE_P0_PREFIX_SHAPE")
    point = np.asarray(pack["point_mask"])
    soh_mask = np.asarray(pack["soh_mask"])
    require(point.shape == (n,100,2,150) and point.dtype == np.bool_, "BOOLEAN_PREFIX_POINT_MASK_REQUIRED")
    require(soh_mask.shape == (n,100) and soh_mask.dtype == np.bool_ and soh_mask[:,99].all(), "LEGAL_SOH100_REQUIRED")
    observed = np.broadcast_to(point[:,:,:,None,:], raw.shape)
    require(np.isfinite(raw[observed]).all() and np.isfinite(native[observed]).all(), "NONFINITE_OBSERVED_RAW")
    soh=np.asarray(pack["S"])
    require(soh.shape==(n,100) and np.isfinite(soh[soh_mask]).all(), "FINITE_STANDARDIZED_SOH_REQUIRED")
    anchor=np.asarray(pack["anchor"])
    metadata=np.asarray(pack["metadata"])
    require(anchor.shape==(n,) and np.isfinite(anchor).all(), "FINITE_OWN_ANCHOR_REQUIRED")
    require(metadata.shape==(n,2) and np.isfinite(metadata).all(), "TWO_FROZEN_METADATA_FIELDS_REQUIRED")
    return n, raw, native, point, soh, soh_mask, anchor, metadata


def extract_bundle(pack, shared_scaler):
    """Extract only prefix fields; additional labels or IDs are never traversed."""
    n,raw,native,point,soh,soh_mask,anchor,metadata=_validate_prefix(pack)
    legacy._validate_scaler(shared_scaler)
    raw_summary=np.empty((n,360),np.float64)
    native_summary=np.empty_like(raw_summary)
    raw_supported=np.empty((n,360),np.bool_)
    raw_counts=np.empty((n,360),np.int64)
    ratios=np.empty((n,120),np.float64)
    coverage=np.empty((n,200),np.float64)
    for start in range(0,n,32):
        stop=min(start+32,n)
        with torch.no_grad():
            slots=prepare_raw_slots(torch.from_numpy(np.ascontiguousarray(raw[start:stop])),
                torch.from_numpy(np.ascontiguousarray(point[start:stop])), "A")
        common=slots["Mstar"].cpu().numpy()
        aa,vv,rr=legacy._masked_summary(slots["content"].cpu().numpy(),common)
        original=native[start:stop].astype(np.float64,copy=False).transpose(0,1,3,2,4).reshape(stop-start,100,3,300)
        original=np.where(common[:,:,None,:],original,0.)
        nn,nv,nr=legacy._masked_summary(original,common)
        require(np.array_equal(vv,nv) and np.array_equal(rr,nr), "MEAN_MUST_RETAIN_IDENTICAL_MSTAR")
        counts=common.reshape(stop-start,4,25,2,15,10).sum(axis=(2,5),dtype=np.int64)
        counts=np.broadcast_to(counts[:,:,:,None,:],(stop-start,4,2,3,15)).copy()
        require(np.array_equal(counts.reshape(stop-start,360)>0,vv), "SUPPORT_COUNT_GEOMETRY_CHANGED")
        raw_summary[start:stop]=aa; native_summary[start:stop]=nn
        raw_supported[start:stop]=vv;raw_counts[start:stop]=counts.reshape(stop-start,360)
        ratios[start:stop]=rr
        coverage[start:stop]=common.reshape(stop-start,100,2,150).mean(axis=-1,dtype=np.float64).reshape(stop-start,200)
    shared=np.concatenate((np.where(soh_mask,soh.astype(np.float64),0.),soh_mask.astype(np.float64),coverage,ratios),axis=1)
    S=(shared-shared_scaler["common_mean"])/shared_scaler["common_scale"]
    S[:,:100]=np.where(soh_mask,S[:,:100],0.)
    F=np.where(raw_supported,(raw_summary-shared_scaler["raw_mean"])/shared_scaler["raw_scale"],0.)
    M=metadata.astype(np.float64,copy=True)
    full=np.concatenate((S,F,M),axis=1)
    counts=raw_counts.reshape(n,4,2,3,15)
    total_count=counts.sum(axis=1,dtype=np.int64)
    totals=(native_summary.reshape(n,4,2,3,15)*counts).sum(axis=1,dtype=np.float64)
    mean_supported=(total_count>0).reshape(n,90)
    mean_raw=np.where(total_count>0,totals/np.maximum(total_count,1),0.).reshape(n,90)
    require(full.shape==(n,882) and np.isfinite(full).all() and np.isfinite(mean_raw).all(), "INVALID_FULL_OR_MEAN_FEATURES")
    return {"features":full,"shared_features":S,"raw_features":F,"metadata":M,
        "raw_summary":raw_summary,"mean_block_native_summary":native_summary,
        "raw_counts":raw_counts,"raw_supported":raw_supported,
        "mean_raw":mean_raw,"mean_supported":mean_supported,"anchor":anchor.astype(np.float64,copy=True)}


def fit_mean_scaler(train_bundle):
    values=np.asarray(train_bundle["mean_raw"],dtype=np.float64)
    support=np.asarray(train_bundle["mean_supported"])
    require(values.ndim==2 and values.shape[1]==90 and len(values)>0 and support.shape==values.shape
            and support.dtype==np.bool_ and np.isfinite(values[support]).all(), "TRAIN_SUPPORTED_MEAN_GEOMETRY")
    observed=support.sum(axis=0,dtype=np.int64)
    mean=np.where(support,values,0.).sum(axis=0,dtype=np.float64)/np.maximum(observed,1)
    centered=np.where(support,values-mean,0.)
    std=np.sqrt(np.square(centered).sum(axis=0,dtype=np.float64)/np.maximum(observed,1))
    return {"schema":MEAN_SCALER_SCHEMA,"fit_role":"current_G_train_supported_cells_only",
        "train_cells":len(values),"observed_count":observed.tolist(),"mean":mean.tolist(),
        "population_std":std.tolist(),"scale":np.maximum(std,SCALE_FLOOR).tolist(),
        "scale_floor":SCALE_FLOOR,"source":"existing_unstandardized_P0_prefix_Mstar_point_weighted_mean",
        "missing_values_after_transform":"zero"}


def add_mean_features(bundle, scaler):
    require(scaler.get("schema")==MEAN_SCALER_SCHEMA and scaler.get("fit_role")=="current_G_train_supported_cells_only"
            and scaler.get("scale_floor")==SCALE_FLOOR,"FROZEN_MEAN_SCALER_REQUIRED")
    mean=np.asarray(scaler["mean"],np.float64);scale=np.asarray(scaler["scale"],np.float64)
    require(mean.shape==scale.shape==(90,) and np.isfinite(mean).all() and np.isfinite(scale).all()
            and (scale>=SCALE_FLOOR).all(),"INVALID_MEAN_COLUMN_SCALE")
    values=np.asarray(bundle["mean_raw"],dtype=np.float64); support=np.asarray(bundle["mean_supported"])
    require(values.shape==support.shape and values.shape[1]==90 and support.dtype==np.bool_,"MEAN_ROLE_GEOMETRY_CHANGED")
    result=dict(bundle)
    result["mean_features"]=np.where(support,(values-mean)/scale,0.)
    require(np.isfinite(result["mean_features"]).all(),"NONFINITE_TRANSFORMED_MEAN")
    return result


def matrix(bundle,variant,*,zero_fill=False):
    full=np.asarray(bundle["features"])
    require(full.ndim==2 and full.shape[1]==882 and full.dtype==np.float64 and np.isfinite(full).all(),"EXACT_FP64_882_FEATURES_REQUIRED")
    S,F,M=full[:,:520],full[:,520:880],full[:,880:882]
    if variant=="MEAN":
        require(not zero_fill,"MEAN_CANNOT_BE_ZERO_FILLED_IN_360_COORDINATES")
        mean=np.asarray(bundle["mean_features"])
        require(mean.shape==(len(full),90) and mean.dtype==np.float64 and np.isfinite(mean).all(),"FROZEN_MEAN_FEATURES_REQUIRED")
        result=np.concatenate((S,mean,M),axis=1)
    elif zero_fill:
        selected=column_indices(variant)
        values=np.zeros_like(F);values[:,selected]=F[:,selected]
        result=np.concatenate((S,values,M),axis=1)
    else:
        result=np.concatenate((S,F[:,column_indices(variant)],M),axis=1)
    require(result.dtype==np.float64 and np.isfinite(result).all(),"NONFINITE_RIDGE_MATRIX")
    return result


def array_hash(array):
    a=np.ascontiguousarray(array)
    head=json.dumps({"shape":list(a.shape),"dtype":a.dtype.str},sort_keys=True).encode()
    return hashlib.sha256(head+b"\0"+a.tobytes()).hexdigest()
