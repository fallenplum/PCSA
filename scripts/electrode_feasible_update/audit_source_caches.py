"""Read-only source-cache replay and support decomposition after extraction."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TAG = "electrode_feasible_update_v1"
PRIVATE, PUBLIC, REPORT = ROOT/".cache"/TAG, ROOT/"results"/TAG, ROOT/"research"/TAG


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        yield from csv.DictReader(stream)


def table(path, values):
    fields = list(dict.fromkeys(key for row in values for key in row))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(values)


def run():
    certification=read(REPORT/"SOURCE_OBSERVATION_CACHES.json")
    expected={f"{fold}/{role}/{mode}" for fold in ("ISU_ILCC","MATR")
              for role,mode in (("train","train_blocks"),("val","full"),("val","evaluation_blocks"))}
    if certification["status"] != "COMPLETE" or set(certification["source_roles"]) != expected:
        raise ValueError("Exactly six complete source contexts required")
    decomposition,quality,checks=[],[],[]
    for context in sorted(expected):
        receipt=certification["source_roles"][context]
        folder=PRIVATE/"features"/context
        if read(folder/"receipt.json") != receipt or receipt["original_soft_replay"]["status"] != "EXACT_ARRAY_REPLAY":
            raise ValueError("Source cache receipt changed")
        for name,field in (("features.npz","archive_sha256"),("soft_features.npz","soft_archive_sha256")):
            if sha(folder/name) != receipt[field]:raise ValueError("Source cache array identity changed")
        for name,digest in receipt["private_audits"].items():
            if sha(folder/name) != digest:raise ValueError("Private source audit changed")
        batteries=list(rows(folder/"BATTERY_AUDIT_PRIVATE.csv"))
        ids={row["cell"]:i for i,row in enumerate(batteries)}
        domains=np.asarray([row["domain"] for row in batteries])
        with np.load(folder/"soft_features.npz",allow_pickle=False) as pack:soft=pack["electrode_valid"]
        with np.load(folder/"features.npz",allow_pickle=False) as pack:final=pack["electrode_valid"]
        raw=np.zeros_like(soft);found=np.zeros_like(soft);geometry=np.zeros_like(soft)
        held=np.zeros_like(soft,dtype=np.int64);seen=np.zeros_like(soft,dtype=bool)
        feasible_steps=np.full_like(held,-1)
        order_errors=0;fits=0;paired_max=0.
        for row in rows(folder/"RECORD_AUDIT_PRIVATE.csv"):
            fits+=1
            feasible=row["found_feasible"]=="True"
            if feasible:
                order_errors+=int(not (0<=int(row["first_feasible_step"])<=int(row["feasible_step"])<=72))
                order_errors+=int(float(row["feasible_objective"])<float(row["soft_objective"])-1e-12)
            if row["soft_valid"]==row["feasible_valid"]=="True":
                paired_max=max(paired_max,abs(float(row["soft_held_error"])-float(row["feasible_held_error"])))
            if row["stage"]!="soft_family_full":continue
            i,k=ids[row["cell"]],int(row["record"])-1
            if seen[i,k]:raise ValueError("Duplicate fixed-family source trajectory")
            seen[i,k]=True;raw[i,k]=row["feasible_valid"]=="True"
            found[i,k]=feasible;geometry[i,k]=row["soft_geometry_feasible"]=="True"
            held[i,k]=int(row["held_points"])
            feasible_steps[i,k]=int(row["feasible_step"])
        if not seen.all() or order_errors or paired_max!=0.:
            raise ValueError("Dual-selection replay failed")
        scale=np.asarray([row["scale_available"]=="True" for row in batteries])
        reference=scale&(raw[:,:20].sum(1)>=3)
        fixed=raw&reference[:,None]
        fold,role,mode=context.split("/")
        prefix=dict(fold=fold,role=role,mode=mode)
        for domain in (*sorted(set(domains)),"ALL_CONTEXT_CELLS"):
            mask=np.ones(len(domains),dtype=bool) if domain=="ALL_CONTEXT_CELLS" else domains==domain
            a,b,c=soft[mask],fixed[mask],final[mask]
            valid_data=held[mask]>=3
            recovered_raw=~geometry[mask]&found[mask]&valid_data
            recovered_steps=feasible_steps[mask][recovered_raw]
            decomposition.append(dict(prefix,domain=domain,cells=int(mask.sum()),
                old_soft_cells=int(a.any(1).sum()),fixed_family_new_reference_cells=int(b.any(1).sum()),final_feasible_cells=int(c.any(1).sum()),
                old_soft_records=int(a.sum()),fixed_family_new_reference_records=int(b.sum()),final_feasible_records=int(c.sum()),
                fixed_family_recovered_records=int((b&~a).sum()),fixed_family_lost_records=int((a&~b).sum()),
                additional_final_records_beyond_fixed_family=int((c&~b).sum()),fixed_family_records_not_in_final=int((b&~c).sum()),
                raw_soft_discarded_but_feasible_found=int((~geometry[mask]&found[mask]&valid_data).sum()),
                raw_none_ever_feasible=int((~found[mask]&valid_data).sum()),
                recovered_raw_best_feasible_step_p50=float(np.percentile(recovered_steps,50)) if len(recovered_steps) else None,
                recovered_raw_best_feasible_step_p90=float(np.percentile(recovered_steps,90)) if len(recovered_steps) else None,
                recovered_raw_selected_update0_fraction=float(np.mean(recovered_steps==0)) if len(recovered_steps) else None,
                old_family_usable_cells=int(a.any(1).sum()),
                caveat="Original unavailable cells have a default family index, not a usable selected family; contexts overlap"))
        qgroups=defaultdict(list)
        for row in rows(folder/"QUALITY_PRIVATE.csv"):
            group=row["group"]
            if group=="paired":group+="_changed_family" if row["family_changed"]=="True" else "_same_family"
            qgroups[(row["domain"],group)].append(row)
        for (domain,group),members in qgroups.items():
            supported=[row for row in members if int(row["held_points"])>=3]
            record=dict(prefix,domain=domain,group=group,records=len(members),held_supported_records=len(supported))
            for metric in ("soft_held_RMSE_mV","feasible_held_RMSE_mV"):
                values=[float(row[metric]) for row in supported]
                for p in (50,90):record[metric+f"_p{p}"]=float(np.percentile(values,p)) if values else None
            values=[float(row["feasible_held_RMSE_mV"])-float(row["soft_held_RMSE_mV"]) for row in supported] if group.startswith("paired") else []
            for p in (50,90):record[f"same_record_error_change_mV_p{p}"]=float(np.percentile(values,p)) if values else None
            record["quality_scope"]="No mV acceptance threshold; invalid candidate error is diagnostic, not a selected valid observer"
            quality.append(record)
        checks.append(dict(context=context,record_fit_trajectories=fits,selection_order_errors=order_errors,
                           same_trajectory_paired_held_error_max_V=paired_max,
                           original_soft_replay=receipt["original_soft_replay"],
                           repaired_cache_sha256=receipt["archive_sha256"],soft_cache_sha256=receipt["soft_archive_sha256"]))
    table(PUBLIC/"SOURCE_REPAIR_DECOMPOSITION.csv",decomposition)
    table(PUBLIC/"SOURCE_QUALITY_PAIRED_FAMILY.csv",quality)
    result=dict(status="PASS",source_contexts=6,code_sha256=sha(Path(__file__)),
                source_certification_sha256=sha(REPORT/"SOURCE_OBSERVATION_CACHES.json"),checks=checks,
                audited_record_fit_trajectories=sum(row["record_fit_trajectories"] for row in checks),
                original_soft_arrays_all_exact=True,all_selection_order_checks_pass=True,
                reference_counterfactual="Keep original selected/default family, accept its feasible record fits, then rebuild first20 reference with >=3 valid records and original scale availability",
                overlapping_contexts_not_independent_cells=True,
                files={name:sha(PUBLIC/name) for name in ("SOURCE_REPAIR_DECOMPOSITION.csv","SOURCE_QUALITY_PAIRED_FAMILY.csv")},
                additional_observer_fits=0,downstream_optimizer_updates=0,target_array_reads=0,source_future_SOH_reads=0,
                original_or_locked_code_modified=False)
    path=REPORT/"SOURCE_DUAL_SELECTION_REPLAY.json"
    path.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=result["status"],source_contexts=6,audited_record_fit_trajectories=result["audited_record_fit_trajectories"],
                         target_array_reads=0,additional_observer_fits=0)),flush=True)
    return result


if __name__=="__main__":run()
