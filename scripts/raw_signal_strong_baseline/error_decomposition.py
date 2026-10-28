"""Descriptive squared-error identity on fixed replicated original-author Gs.

No truth-based correction is ever produced.  The second term is a centered
prediction-error component, not an identified individual-aging variance.
"""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
from scripts.condition_generalization import metrics as m
from scripts.condition_generalization.readout import archive_fields


def one_archive(spec,archive,original_groups):
    prediction,target,mask,ids,sources,pairs=archive_fields(archive)
    valid=m.valid_mask(mask,archive.get("capacity_state"))
    m.require(np.isfinite(prediction[valid]).all() and np.isfinite(target[valid]).all(),"NONFINITE_DECOMPOSITION_VALUES")
    ids=list(map(str,ids));sources=list(map(str,sources));groups=defaultdict(list);unmapped=[]
    for i,(cell,source) in enumerate(zip(ids,sources)):
        group=original_groups.get(cell)
        if isinstance(group,dict):group=group.get("original_experiment_group")
        if group is None or str(group)=="":unmapped.append(i)
        else:groups[(source,str(group))].append(i)
    results=[];details=[]
    for window,(start,stop) in m.WINDOWS.items():
        denominator=int(valid[:,start:stop].sum())
        repeat=[(key,ix) for key,ix in sorted(groups.items()) if len(ix)>=2]
        repeated_indices=sorted({i for key,ix in repeat for i in ix})
        repeat_denominator=int(valid[repeated_indices,start:stop].sum()) if repeated_indices else 0
        participating=[];used_indices=set();used_points=0;positions=0;max_identity_error=0.
        for (source,group),indices in repeat:
            common=np.all(valid[indices,start:stop],axis=0)
            coordinates=np.flatnonzero(common)+start
            n=len(coordinates)
            record=dict(split=spec["split"],model=spec["model"],seed=spec["seed"],window=window,
                source_dataset=source,original_experiment_group=group,members=len(indices),
                common_positions=n,member_batteries=[ids[i] for i in indices],
                group_valid_cell_points=int(valid[indices,start:stop].sum()),
                common_cellpoint_coverage=(len(indices)*n/int(valid[indices,start:stop].sum()))
                    if valid[indices,start:stop].any() else None,
                used_cell_points=len(indices)*n,
                status="ESTIMABLE" if n else "NO_COMMON_VALID_TARGET_POSITION")
            if not n:
                details.append(record);continue
            # Fixed membership: every point uses every tested member of this G.
            e=.2*(prediction[np.ix_(indices,coordinates)].astype(np.float64)
                -target[np.ix_(indices,coordinates)].astype(np.float64))
            common_mean=e.mean(axis=0)
            total=np.mean(e*e,axis=0)
            common_square=common_mean*common_mean
            centered=np.mean((e-common_mean[None,:])**2,axis=0)
            residual=float(np.max(np.abs(total-common_square-centered)))
            m.require(residual<=1e-12,"SQUARED_ERROR_IDENTITY_FAILED")
            max_identity_error=max(max_identity_error,residual)
            a,b,d=(float(x.mean()) for x in (total,common_square,centered))
            record.update(total_mse=a,common_signed_error_squared=b,centered_error_component=d,
                centered_fraction=d/a if a>0 else None,max_identity_residual=residual,
                used_cell_points=len(indices)*n)
            participating.append(record);details.append(record)
            used_indices.update(indices);used_points+=len(indices)*n;positions+=n
        by_source=defaultdict(list)
        for record in participating:by_source[record["source_dataset"]].append(record)
        values={metric:m.mean(m.mean(r[metric] for r in part) for part in by_source.values())
            for metric in ("total_mse","common_signed_error_squared","centered_error_component")}
        row=dict(split=spec["split"],model=spec["model"],seed=spec["seed"],window=window,
            status="ESTIMABLE" if participating else "NOT_ESTIMABLE",original_groups=len(groups),
            repeated_original_groups=len(repeat),participating_original_groups=len(participating),
            registered_test_cells=len(ids),repeat_eligible_cells=len(repeated_indices),participating_cells=len(used_indices),
            unmapped_cells=len(unmapped),common_group_positions=positions,used_cell_points=used_points,
            all_test_valid_cell_points=denominator,repeat_group_valid_cell_points=repeat_denominator,
            cellpoint_coverage_all=used_points/denominator if denominator else None,
            cellpoint_coverage_repeat=used_points/repeat_denominator if repeat_denominator else None,
            test_cell_coverage=len(used_indices)/len(ids) if ids else None,
            max_identity_residual=max_identity_error,aggregation="within_original_G_coordinates_then_original_G_then_source",
            fixed_membership_intersection=True,truth_based_prediction_correction=False,
            second_component_is_identified_individual_aging=False,**values)
        a=row["total_mse"];row["centered_fraction"]=row["centered_error_component"]/a if a is not None and a>0 else None
        results.append(row)
    return results,details


def decompose_archives(archives,original_groups):
    rows,private=[],[]
    for spec,archive in archives:
        result,detail=one_archive(spec,archive,original_groups);rows.extend(result);private.extend(detail)
    return rows,private
