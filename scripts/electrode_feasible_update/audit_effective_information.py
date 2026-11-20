"""Descriptive, zero-training information audit of authenticated observer caches.

The 1e-5 threshold describes FP32 near-zero coordinates, never model quality.
No raw VIQ, prediction archive or SOH label is opened by this program.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from . import audit_source_caches as helpers


ROOT, PRIVATE, PUBLIC, REPORT = helpers.ROOT, helpers.PRIVATE, helpers.PUBLIC, helpers.REPORT
THRESHOLD = 1e-5
COMPONENTS = ("relative_log_Cp", "relative_log_Cn", "relative_log_L")
GROUPS = ("all_post20", "existing_write", "recovered_write", "no_repaired_write")


def authorize(role):
    if role == "source":
        path = REPORT/"SOURCE_OBSERVATION_CACHES.json"
        certification = helpers.read(path)
        expected = {f"{fold}/{r}/{mode}" for fold in ("ISU_ILCC","MATR")
                    for r,mode in (("train","train_blocks"),("val","full"),("val","evaluation_blocks"))}
        if certification["status"] != "COMPLETE" or set(certification["source_roles"]) != expected:
            raise ValueError("All six authenticated source caches are required")
        return certification["source_roles"],path,None,None
    # Metadata and source authentication happen before any target feature file.
    path = REPORT/"TARGET_OBSERVATION_CACHES.json"
    certification = helpers.read(path)
    seal = PRIVATE/"SOURCE_SELECTIONS_SEALED.json"
    if (certification["status"] != "COMPLETE" or set(certification["folds"]) != {"ISU_ILCC","MATR"}
            or certification["source_seal_sha256"] != helpers.sha(seal)):
        raise PermissionError("Both complete target caches and their sealed source run are required")
    from ..voltage_state_mamba.source_data import verify_source_seal
    digest = verify_source_seal(seal,REPORT/"SOURCE_EXECUTION_LOCK.json",PRIVATE/"fits")
    return {f"{fold}/test/full":receipt for fold,receipt in certification["folds"].items()},path,digest,helpers.sha(seal)


def load(context, receipt):
    folder = PRIVATE/"features"/context
    if helpers.read(folder/"receipt.json") != receipt:
        raise ValueError("Registered observer cache receipt changed")
    for name,field in (("features.npz","archive_sha256"),("soft_features.npz","soft_archive_sha256")):
        if helpers.sha(folder/name) != receipt[field]:raise ValueError("Observer feature archive changed")
    for name,digest in receipt["private_audits"].items():
        if helpers.sha(folder/name) != digest:raise ValueError("Observer diagnostic array changed")
    if receipt["original_soft_replay"]["status"] != "EXACT_ARRAY_REPLAY":
        raise ValueError("Original soft arrays did not reproduce")
    batteries=list(helpers.rows(folder/"BATTERY_AUDIT_PRIVATE.csv"))
    arrays={}
    for branch,name in (("soft","soft_features.npz"),("feasible","features.npz")):
        with np.load(folder/name,allow_pickle=False) as pack:
            state,valid=pack["electrode_state"],pack["electrode_valid"]
        if (state.dtype!=np.float32 or valid.dtype!=np.bool_ or state.shape!=(len(batteries),100,3)
                or valid.shape!=(len(batteries),100) or not np.isfinite(state).all()):
            raise ValueError("Unexpected FP32 observation geometry")
        arrays[branch]=(state.astype(np.float64),valid)
    index={row["cell"]:i for i,row in enumerate(batteries)}
    steps={branch:np.full((len(batteries),100),-1,dtype=np.int64) for branch in arrays}
    for row in helpers.rows(folder/"RECORD_AUDIT_PRIVATE.csv"):
        if row["stage"] not in ("soft_family_full","feasible_family_full"):continue
        i,k=index[row["cell"]],int(row["record"])-1
        if row["stage"]=="soft_family_full":steps["soft"][i,k]=int(row["soft_step"])
        steps["feasible"][i,k]=int(row["feasible_step"])
    return folder,batteries,arrays,steps


def information(context, batteries, arrays, steps):
    fold,role,mode=context.split("/")
    soft,valid_old=arrays["soft"]
    repaired,valid_new=arrays["feasible"]
    after20=np.arange(100)[None]>=20
    masks=dict(all_post20=np.broadcast_to(after20,valid_old.shape),
               existing_write=valid_old&valid_new&after20,
               recovered_write=~valid_old&valid_new&after20,
               no_repaired_write=~valid_new&after20)
    individual=[]
    for branch,(state,valid) in arrays.items():
        for group,group_mask in masks.items():
            active=group_mask&valid&after20
            if ((steps[branch]<0)&active).any():raise ValueError("Missing final-family iterate for a supported cache record")
            # The current record belongs to the named group; the previous
            # provided record must be valid and post20, even across group changes.
            adjacent=(active[:,1:]&valid[:,:-1]&after20[:,1:]&after20[:,:-1])
            within_group=adjacent&group_mask[:,:-1]
            differences=np.abs(np.diff(state,axis=1))
            for i,battery in enumerate(batteries):
                values=np.abs(state[i,active[i]])
                changes=differences[i,adjacent[i]]
                within_changes=differences[i,within_group[i]]
                maxima=values.max(0) if len(values) else None
                variation=changes.max(0) if len(changes) else None
                within_variation=within_changes.max(0) if len(within_changes) else None
                row=dict(fold=fold,role=role,mode=mode,domain=battery["domain"],cell=battery["cell"],
                         branch=branch,write_group=group,group_records=int(group_mask[i].sum()),
                         active_records=int(active[i].sum()),adjacent_pairs=int(adjacent[i].sum()),
                         selected_update0_records=int(((steps[branch][i]==0)&active[i]).sum()),
                         within_group_adjacent_pairs=int(within_group[i].sum()),
                         exceeds_roundoff_threshold=bool(maxima is not None and maxima.max()>THRESHOLD),
                         adjacent_exceeds_roundoff_threshold=bool(variation is not None and variation.max()>THRESHOLD),
                         within_group_adjacent_exceeds_roundoff_threshold=bool(within_variation is not None and within_variation.max()>THRESHOLD),
                         max_absolute_state=float(maxima.max()) if maxima is not None else None,
                         max_absolute_adjacent_change=float(variation.max()) if variation is not None else None,
                         max_absolute_within_group_adjacent_change=float(within_variation.max()) if within_variation is not None else None)
                for k,name in enumerate(COMPONENTS):
                    row[name+"_max_absolute"]=float(maxima[k]) if maxima is not None else None
                    row[name+"_adjacent_max_absolute"]=float(variation[k]) if variation is not None else None
                    row[name+"_within_group_adjacent_max_absolute"]=float(within_variation[k]) if within_variation is not None else None
                individual.append(row)
    grouped=defaultdict(list)
    for row in individual:
        grouped[(row["domain"],row["branch"],row["write_group"])].append(row)
        grouped[("ALL_CONTEXT_CELLS",row["branch"],row["write_group"])].append(row)
    output=[]
    value_fields=("max_absolute_state","max_absolute_adjacent_change","max_absolute_within_group_adjacent_change",
                  *(name+suffix for name in COMPONENTS for suffix in ("_max_absolute","_adjacent_max_absolute","_within_group_adjacent_max_absolute")))
    for (domain,branch,group),members in grouped.items():
        active=[row for row in members if row["active_records"]]
        with_pairs=[row for row in members if row["adjacent_pairs"]]
        within_pairs=[row for row in members if row["within_group_adjacent_pairs"]]
        nonzero=sum(row["exceeds_roundoff_threshold"] for row in members)
        change=sum(row["adjacent_exceeds_roundoff_threshold"] for row in members)
        within_change=sum(row["within_group_adjacent_exceeds_roundoff_threshold"] for row in members)
        row=dict(fold=fold,role=role,mode=mode,domain=domain,branch=branch,write_group=group,cells=len(members),
                 cells_with_group_records=sum(item["group_records"]>0 for item in members),
                 cells_with_active_writes=len(active),active_records=sum(item["active_records"] for item in members),
                 selected_update0_records=sum(item["selected_update0_records"] for item in members),
                 cells_max_absolute_state_gt_1e_minus5=nonzero,
                 nonzero_fraction_among_all_context_cells=nonzero/len(members),
                 nonzero_fraction_among_writing_cells=nonzero/len(active) if active else None,
                 cells_with_adjacent_pairs=len(with_pairs),adjacent_pairs=sum(item["adjacent_pairs"] for item in members),
                 cells_adjacent_change_gt_1e_minus5=change,
                 adjacent_change_fraction_among_supported_cells=change/len(with_pairs) if with_pairs else None)
        row.update(cells_with_within_group_adjacent_pairs=len(within_pairs),
                   within_group_adjacent_pairs=sum(item["within_group_adjacent_pairs"] for item in members),
                   cells_within_group_adjacent_change_gt_1e_minus5=within_change,
                   within_group_change_fraction_among_supported_cells=within_change/len(within_pairs) if within_pairs else None)
        row["selected_update0_fraction_among_active_records"]=row["selected_update0_records"]/row["active_records"] if row["active_records"] else None
        for field in value_fields:
            values=[item[field] for item in members if item[field] is not None]
            for p in (50,90):row[field+f"_p{p}"]=float(np.percentile(values,p)) if values else None
        output.append(row)
    return individual,output


def target_selection(context, batteries, arrays):
    """Same source readback definitions, using only already finished target caches."""
    folder=PRIVATE/"features"/context
    indices={row["cell"]:i for i,row in enumerate(batteries)}
    domains=np.asarray([row["domain"] for row in batteries])
    old=arrays["soft"][1];new=arrays["feasible"][1]
    raw=np.zeros_like(old);found=np.zeros_like(old);geometry=np.zeros_like(old)
    held=np.zeros_like(old,dtype=np.int64);steps=np.full_like(held,-1);visited=np.zeros_like(old)
    for row in helpers.rows(folder/"RECORD_AUDIT_PRIVATE.csv"):
        if row["stage"]!="soft_family_full":continue
        i,k=indices[row["cell"]],int(row["record"])-1
        if visited[i,k]:raise ValueError("Repeated fixed-family record")
        visited[i,k]=True;raw[i,k]=row["feasible_valid"]=="True"
        found[i,k]=row["found_feasible"]=="True";geometry[i,k]=row["soft_geometry_feasible"]=="True"
        held[i,k]=int(row["held_points"]);steps[i,k]=int(row["feasible_step"])
    if not visited.all():raise ValueError("Incomplete target raw geometry readback")
    scale=np.asarray([row["scale_available"]=="True" for row in batteries])
    fixed=raw&(scale&(raw[:,:20].sum(1)>=3))[:,None]
    fold,role,mode=context.split("/")
    output=[]
    for domain in (*sorted(set(domains)),"ALL_CONTEXT_CELLS"):
        mask=np.ones(len(domains),dtype=bool) if domain=="ALL_CONTEXT_CELLS" else domains==domain
        a,b,c=old[mask],fixed[mask],new[mask]
        recovered=(~geometry[mask]&found[mask]&(held[mask]>=3));selected=steps[mask][recovered]
        output.append(dict(fold=fold,role=role,mode=mode,domain=domain,cells=int(mask.sum()),
            old_soft_cells=int(a.any(1).sum()),fixed_family_new_reference_cells=int(b.any(1).sum()),final_feasible_cells=int(c.any(1).sum()),
            old_soft_records=int(a.sum()),fixed_family_new_reference_records=int(b.sum()),final_feasible_records=int(c.sum()),
            fixed_family_recovered_records=int((b&~a).sum()),fixed_family_lost_records=int((a&~b).sum()),
            additional_final_records_beyond_fixed_family=int((c&~b).sum()),fixed_family_records_not_in_final=int((b&~c).sum()),
            raw_soft_discarded_but_feasible_found=int(recovered.sum()),
            raw_none_ever_feasible=int((~found[mask]&(held[mask]>=3)).sum()),
            recovered_raw_best_feasible_step_p50=float(np.percentile(selected,50)) if len(selected) else None,
            recovered_raw_best_feasible_step_p90=float(np.percentile(selected,90)) if len(selected) else None,
            recovered_raw_selected_update0_fraction=float(np.mean(selected==0)) if len(selected) else None,
            caveat="An originally unusable family has only a default index, not a valid identified physical prior"))
    quality_groups=defaultdict(list)
    for row in helpers.rows(folder/"QUALITY_PRIVATE.csv"):
        group=row["group"]
        if group=="paired":group+="_changed_family" if row["family_changed"]=="True" else "_same_family"
        quality_groups[(row["domain"],group)].append(row)
    quality=[]
    for (domain,group),members in quality_groups.items():
        supported=[row for row in members if int(row["held_points"])>=3]
        row=dict(fold=fold,role=role,mode=mode,domain=domain,group=group,records=len(members),held_supported_records=len(supported))
        for field in ("soft_held_RMSE_mV","feasible_held_RMSE_mV"):
            values=[float(item[field]) for item in supported]
            for p in (50,90):row[field+f"_p{p}"]=float(np.percentile(values,p)) if values else None
        values=[float(item["feasible_held_RMSE_mV"])-float(item["soft_held_RMSE_mV"]) for item in supported] if group.startswith("paired") else []
        for p in (50,90):row[f"same_record_error_change_mV_p{p}"]=float(np.percentile(values,p)) if values else None
        row["quality_scope"]="Descriptive only; invalid candidate errors do not certify inverse identification"
        quality.append(row)
    return output,quality


def run(role="source"):
    registered,certification_path,execution_lock_digest,seal_digest=authorize(role)
    private_rows,public_rows,selection,quality,checks=[],[],[],[],[]
    previous_ids=set()
    overlap=False
    for context,receipt in sorted(registered.items()):
        folder,batteries,arrays,steps=load(context,receipt)
        current_ids={item["cell"] for item in batteries}
        overlap=overlap or bool(previous_ids&current_ids)
        previous_ids.update(current_ids)
        individual,aggregated=information(context,batteries,arrays,steps)
        private_rows.extend(individual);public_rows.extend(aggregated)
        if role=="target":
            selected,held=target_selection(context,batteries,arrays)
            selection.extend(selected);quality.extend(held)
        checks.append(dict(context=context,cache_receipt_sha256=helpers.sha(folder/"receipt.json"),
                           repaired_archive_sha256=receipt["archive_sha256"],soft_archive_sha256=receipt["soft_archive_sha256"]))
    prefix=role.upper()
    public_file=PUBLIC/f"{prefix}_RELATIVE_INFORMATION.csv"
    private_file=PRIVATE/f"{prefix}_RELATIVE_INFORMATION_PRIVATE.csv"
    helpers.table(public_file,public_rows);helpers.table(private_file,private_rows)
    files={public_file.name:helpers.sha(public_file)}
    if role=="target":
        for name,values in (("TARGET_REPAIR_DECOMPOSITION.csv",selection),("TARGET_QUALITY_PAIRED_FAMILY.csv",quality)):
            helpers.table(PUBLIC/name,values);files[name]=helpers.sha(PUBLIC/name)
    result=dict(status="COMPLETE",role=role,code_sha256=helpers.sha(Path(__file__)),threshold=THRESHOLD,
                threshold_definition="Strict max absolute original FP32 coordinate >1e-5; fixed roundoff description, not a predictive or physical quality threshold",
                groups="Masks compare soft/repaired support; no_repaired_write is retained even when empty; quantiles exclude cells without active writes",
                adjacent_definition="Both adjacent provided records must have branch-valid observations and be after record20; current record belongs to group; do not bridge gaps",
                within_group_adjacent_definition="Additional stricter descriptive view: both adjacent records belong to same named support group",
                selected_update0_definition="Actual final selected family per branch; soft-family raw counterfactual steps are not substituted for changed-family feasible steps",
                coordinate_units="relative log Cp,Cn,L divided by0.1 from selected prior and early reference; not native physical truth",
                limit="Nonzero relative observation is not proof of identifiable physical change, actual learned write, or SOH benefit",
                context_counts_overlap=overlap,unique_battery_ids_across_contexts=len(previous_ids),
                overlap_computation="Exact private observer cell-identity intersection across registered contexts; no identities published",
                certification_sha256=helpers.sha(certification_path),source_execution_lock_sha256=execution_lock_digest,
                source_seal_sha256=seal_digest,
                contexts=checks,public_files=files,private_file_sha256=helpers.sha(private_file),
                raw_VIQ_arrays_read=0,SOH_label_arrays_read=0,prediction_arrays_read=0,
                new_observer_fits=0,optimizer_updates=0,bootstrap_replicates=0,
                target_feature_arrays_read=len(registered)*2 if role=="target" else 0,
                target_prefix_opened_before_complete_caches=False,locked_code_or_training_modified=False)
    (REPORT/f"{prefix}_EFFECTIVE_INFORMATION_AUDIT.json").write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=result["status"],role=role,contexts=len(checks),public_rows=len(public_rows),
                         target_feature_arrays_read=result["target_feature_arrays_read"],SOH_label_arrays_read=0)),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("source","target"),nargs="?",default="source")
    run(parser.parse_args().role)
