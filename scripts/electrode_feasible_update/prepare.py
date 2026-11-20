"""Authenticate dual-selection source caches before matched downstream training."""
from __future__ import annotations

from collections import defaultdict
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..electrode_sensitive_update import prepare as historical
from ..electrode_sensitive_update import electrode as original_observer
from ..shared_degradation_state_v1.data import ROOT, read, sha, write, load_physical
from ..voltage_state_mamba.train import FOLDS, atomic_archive
from ..voltage_state_mamba.voltage import held_voltage_blocks
from ..voltage_state_mamba.source_data import verify_source_seal
from ..voltage_state_mamba_followup.score import table
from .observer import KEYS, extract_dual, prior_bank


TAG = "electrode_feasible_update_v1"
PRIVATE, REPORT, PUBLIC = ROOT/".cache"/TAG, ROOT/"research"/TAG, ROOT/"results"/TAG
FEATURES = PRIVATE/"features"
BINDING = historical.BINDING
SOURCE_VIEWS = historical.SOURCE_VIEWS


def identity(ids, fold, role, mode, held, binding_sha, prior_sha):
    return historical.identity(ids,fold,role,mode,held,binding_sha,prior_sha)


def _code():
    return {name:sha(Path(__file__).with_name(name)) for name in ("observer.py","prepare.py")}


def _arrays(path):
    with np.load(path,allow_pickle=False) as archive:
        return {key:torch.from_numpy(archive[key]) for key in KEYS}


def load_cached(folder, expected):
    folder = Path(folder)
    receipt = read(folder/"receipt.json")
    if (receipt["status"] != "COMPLETE" or receipt["identity"] != expected
            or receipt["repair_code_sha256"] != _code()
            or receipt["archive_sha256"] != sha(folder/"features.npz")
            or receipt["soft_archive_sha256"] != sha(folder/"soft_features.npz")):
        raise ValueError("Dual-selection cache identity changed")
    values = _arrays(folder/"features.npz")
    n = expected["cells"]
    for (key,value),shape in zip(values.items(),((n,100,3),(n,100,3,3),(n,100,3,3),(n,100))):
        dtype = torch.bool if key == "electrode_valid" else torch.float32
        if value.shape != shape or value.dtype != dtype or not torch.isfinite(value).all():
            raise ValueError("Repaired observer shape, dtype or finiteness changed")
    return values,receipt


def _replay(soft, old_folder, expected):
    old_receipt = read(old_folder/"receipt.json")
    if old_receipt["identity"] != expected or sha(old_folder/"features.npz") != old_receipt["archive_sha256"]:
        raise ValueError("Original source observer cache identity changed")
    original = _arrays(old_folder/"features.npz")
    comparisons = {}
    for key in KEYS:
        left,right = soft[key].numpy(),original[key].numpy()
        equal = np.array_equal(left,right)
        comparisons[key] = dict(exact=bool(equal),mismatched_entries=int(np.count_nonzero(left != right)),
                                max_abs_difference=float(np.max(np.abs(left.astype(np.float64)-right.astype(np.float64)))))
    passed = all(row["exact"] for row in comparisons.values())
    if not passed:
        raise ValueError("Original soft cache arrays do not exactly reproduce: "+str(comparisons))
    return dict(status="EXACT_ARRAY_REPLAY",original_receipt_sha256=sha(old_folder/"receipt.json"),
                original_archive_sha256=sha(old_folder/"features.npz"),comparisons=comparisons)


def _audit_tables(audits, ids, domains, fold, role, mode):
    lookup = {str(cell):str(domain) for cell,domain in zip(ids,domains)}
    prefix = dict(fold=fold,role=role,mode=mode)
    records = [dict(prefix,domain=lookup[row["cell"]],**row) for row in audits["records"]]
    batteries = [dict(prefix,domain=lookup[row["cell"]],**row) for row in audits["batteries"]]
    quality = [dict(prefix,domain=lookup[row["cell"]],**row) for row in audits["quality"]]
    domain_groups = defaultdict(list)
    for row in batteries:domain_groups[row["domain"]].append(row)
    public_batteries = []
    for domain,members in domain_groups.items():
        count_fields = ("soft_valid_records","feasible_valid_records","paired_records","recovered_records",
                        "lost_records","fixed_family_feasible_records","soft_reference_records","feasible_reference_records")
        result = dict(prefix,domain=domain,cells=len(members),
                      family_changed_cells=sum(row["family_changed"] for row in members),
                      scale_available_cells=sum(row["scale_available"] for row in members),
                      soft_available_cells=sum(row["soft_valid_records"] > 0 for row in members),
                      feasible_available_cells=sum(row["feasible_valid_records"] > 0 for row in members),
                      **{field:sum(row[field] for row in members) for field in count_fields})
        for field in ("fixed_family_reference_log_shift_norm","final_reference_log_shift_norm"):
            values = [row[field] for row in members if row[field] is not None]
            result[field+"_mean"] = float(np.mean(values)) if values else None
        public_batteries.append(result)
    phase_groups = defaultdict(list)
    for row in records:
        phase_groups[(row["domain"],row["stage"],row["family"])].append(row)
    public_phase = []
    public_records = []
    for (domain,stage,family),members in phase_groups.items():
        for phase,electrode in np.ndindex(2,2):
            suffix = f"phase{phase}_{('p','n')[electrode]}"
            public_phase.append(dict(prefix,domain=domain,stage=stage,family=family,phase=phase,electrode=("p","n")[electrode],
                                     record_fits=len(members),
                                     **{field:sum(row[field+"_"+suffix] for row in members)
                                        for field in ("under_steps","over_steps","soft_selected_under_points","soft_selected_over_points")},
                                     **{field:max(row[field+"_"+suffix] for row in members)
                                        for field in ("max_under","max_over","soft_selected_under","soft_selected_over")}))
        by_record = defaultdict(list)
        for row in members:by_record[row["record"]].append(row)
        for record,items in by_record.items():
            valid_data = [row for row in items if row["held_points"] >= 3]
            paired = [row for row in valid_data if row["soft_valid"] and row["feasible_valid"]]
            recovered = [row for row in valid_data if not row["soft_valid"] and row["feasible_valid"]]
            public_records.append(dict(prefix,domain=domain,stage=stage,family=family,record=record,record_fits=len(items),
                                       records_with_held_support=len(valid_data),
                                       soft_valid=sum(row["soft_valid"] for row in items),
                                       feasible_valid=sum(row["feasible_valid"] for row in items),
                                       discarded_soft_but_found_feasible=sum(not row["soft_geometry_feasible"] and row["found_feasible"] for row in valid_data),
                                       no_feasible_iterate=sum(not row["found_feasible"] for row in valid_data),
                                       paired_records=len(paired),recovered_only_records=len(recovered),
                                       paired_soft_held_RMSE_mV_mean=float(np.mean([row["soft_held_error"] for row in paired])*1000) if paired else None,
                                       paired_feasible_held_RMSE_mV_mean=float(np.mean([row["feasible_held_error"] for row in paired])*1000) if paired else None,
                                       recovered_only_held_RMSE_mV_mean=float(np.mean([row["feasible_held_error"] for row in recovered])*1000) if recovered else None))
    quality_groups = defaultdict(list)
    for row in quality:quality_groups[(row["domain"],row["group"])].append(row)
    public_quality = []
    for (domain,group),members in quality_groups.items():
        supported = [row for row in members if row["held_points"] >= 3]
        result = dict(prefix,domain=domain,group=group,records=len(members),
                      records_with_held_support=len(supported),
                      family_changed_records=sum(row["family_changed"] for row in members),
                      fixed_family_feasible_records=sum(row["fixed_family_feasible_valid"] for row in members),
                      error_note="paired=same records; recovered-only separate; invalid candidate errors are diagnostic only")
        for field in ("soft_held_RMSE_mV","feasible_held_RMSE_mV"):
            values = [row[field] for row in supported]
            for label,quantile in (("p50",.5),("p90",.9)):
                result[field+"_"+label] = float(np.quantile(values,quantile)) if values else None
        delta = [row["feasible_held_RMSE_mV"]-row["soft_held_RMSE_mV"] for row in supported] if group == "paired" else []
        result["paired_error_change_mV_p50"] = float(np.quantile(delta,.5)) if delta else None
        result["paired_error_change_mV_p90"] = float(np.quantile(delta,.9)) if delta else None
        public_quality.append(result)
    return records,batteries,quality,public_records,public_batteries,public_phase,public_quality


def build_cached(folder, expected, pack, held, device, bank, *, original_folder=None):
    folder = Path(folder)
    if (folder/"receipt.json").is_file():
        return load_cached(folder,expected)
    start = perf_counter()
    values,stats,audits = extract_dual(pack,held,device,bank)
    replay = _replay(values["soft"],original_folder,expected) if original_folder is not None else None
    atomic_archive(folder/"features.npz",**{key:value.numpy() for key,value in values["feasible"].items()})
    atomic_archive(folder/"soft_features.npz",**{key:value.numpy() for key,value in values["soft"].items()})
    records,batteries,quality,record_public,battery_public,phase_public,quality_public = _audit_tables(
        audits,pack["ids"],pack["domains"],expected["fold"],expected["role"],expected["mode"])
    table(folder/"RECORD_AUDIT_PRIVATE.csv",records)
    table(folder/"BATTERY_AUDIT_PRIVATE.csv",batteries)
    table(folder/"QUALITY_PRIVATE.csv",quality)
    stem = f"{expected['fold']}__{expected['role']}__{expected['mode']}"
    public = {"RECORD_STATUS":record_public,"BATTERY_STATUS_BY_DOMAIN":battery_public,
              "PHASE_ELECTRODE_VIOLATIONS":phase_public,"QUALITY_BY_SUPPORT_GROUP":quality_public}
    for name,rows in public.items():table(PUBLIC/f"{stem}__{name}.csv",rows)
    result = dict(status="COMPLETE",identity=expected,repair_code_sha256=_code(),
                  archive_sha256=sha(folder/"features.npz"),soft_archive_sha256=sha(folder/"soft_features.npz"),
                  counts=stats["feasible"],soft_counts=stats["soft"],original_soft_replay=replay,
                  seconds=perf_counter()-start,per_record_candidate_steps=73,per_trajectory_adam_updates=72,
                  selection="minimum unchanged fitting objective among original-seen feasible iterates; held V never selects an iterate",
                  original_soft_selection_preserved=True,geometry_bounds_and_family_rule_unchanged=True,
                  public_audits={name:dict(rows=len(rows),sha256=sha(PUBLIC/f"{stem}__{name}.csv")) for name,rows in public.items()},
                  private_audits={name:sha(folder/name) for name in ("RECORD_AUDIT_PRIVATE.csv","BATTERY_AUDIT_PRIVATE.csv","QUALITY_PRIVATE.csv")},
                  source_future_SOH_reads=0,target_label_reads=0,downstream_neural_optimizer_updates=0)
    write(folder/"receipt.json",result)
    print("FEASIBLE_CACHE_READY",stem,stats,"SOFT_REPLAY",None if replay is None else replay["status"],flush=True)
    return values["feasible"],result


def source_features(device):
    binding = read(BINDING)
    if binding["physical_units"] != ["V","A","Ah"]:
        raise ValueError("Original physical units changed")
    bank,prior = prior_bank(device)
    roles = {}
    for fold in FOLDS:
        for role in ("train","val"):
            field = "source_train_ids" if role == "train" else "source_validation_ids"
            names = binding["folds"][fold][field]
            if set(names)&set(binding["folds"][fold]["target_ids"]):
                raise ValueError("Source role includes held target cells")
            raw,mask = zip(*(load_physical(name,binding["cells"][name]) for name in names))
            pack = dict(ids=np.asarray(names),domains=np.asarray([binding["cells"][name]["domain"] for name in names]),
                        physical=np.stack(raw),point_mask=np.stack(mask))
            del raw,mask
            for _,mode in (entry for entry in SOURCE_VIEWS if entry[0] == role):
                held = held_voltage_blocks(torch.from_numpy(pack["point_mask"]),mode) if mode != "full" else None
                expected = identity(pack["ids"],fold,role,mode,held,sha(BINDING),prior)
                _,receipt = build_cached(FEATURES/fold/role/mode,expected,pack,held,device,bank,
                                         original_folder=historical.FEATURES/fold/role/mode)
                roles[f"{fold}/{role}/{mode}"] = receipt
            del pack
            gc.collect()
    result = dict(status="COMPLETE",source_roles=roles,all_six_original_soft_caches_exact=True,
                  repair_code_sha256=_code(),source_future_SOH_reads=0,target_array_reads=0,
                  downstream_neural_optimizer_updates=0)
    write(REPORT/"SOURCE_OBSERVATION_CACHES.json",result)
    return result


def load_source_cache(fold, role, mode, pack, held, registered):
    expected = identity(pack["ids"],fold,role,mode,held,sha(BINDING),registered["identity"]["mohtat_artifact_sha256"])
    values,receipt = load_cached(FEATURES/fold/role/mode,expected)
    if receipt != registered:
        raise ValueError("Registered source observer receipt changed")
    return values,receipt


def build_target_cache(pack, fold, device, bank, lock, seal):
    lock_path = REPORT/"SOURCE_EXECUTION_LOCK.json" if isinstance(lock,dict) else Path(lock)
    if isinstance(lock,dict) and read(lock_path) != lock:
        raise ValueError("Target observer supplied a different execution lock")
    verify_source_seal(seal,lock_path,PRIVATE/"fits")
    expected = identity(pack["ids"],fold,"test","full",None,sha(BINDING),sha(original_observer.PROBE_ROOT/"ELECTRODE_REFERENCE.npz"))
    folder = FEATURES/fold/"test"/"full"
    values,receipt = build_cached(folder,expected,pack,None,device,bank,
                                  original_folder=historical.FEATURES/fold/"test"/"full")
    soft = _arrays(folder/"soft_features.npz")
    return values,soft["electrode_valid"],receipt


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    source_features(torch.device("cuda"))
