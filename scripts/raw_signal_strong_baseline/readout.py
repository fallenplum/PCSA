"""One sealed readout of fixed RAW-feature controls and same-feature MLPs.

The unchanged condition-study scorer supplies all native arithmetic.  New code
only handles the mixed deterministic/RNG model roster and its paired risks.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.condition_generalization import metrics as m
from scripts.condition_generalization import readout as old

SEEDS = (42, 3407)
SPLITS = ("G1", "G2")
SOURCES = ("ISU_ILCC",)
VARIANTS = ("I", "V", "Q", "VQ", "EARLY", "LATE", "ENDS", "MEAN")
MLPS = ("Summary-MLP-NM", "Summary-MLP-AM")
OLD_NEURAL = ("N", "A", "N+M", "A+M")
NEURAL = (*OLD_NEURAL, *MLPS)
REUSED_MODELS = (*OLD_NEURAL, "Ridge-S", "Ridge-A", "Ridge-S+M", "Ridge-A+M", "Anchor")
POPULATIONS = ("all", "B_joint")
COUNTS = old.COUNTS
require, mean, sha = m.require, m.mean, old.sha
PRIMARY = ("Summary-MLP-AM", "Ridge-A+M")
MODEL_CONTRASTS = (PRIMARY, ("Summary-MLP-AM", "Summary-MLP-NM"), ("Summary-MLP-AM", "A+M"))
SIGNAL_CONTRASTS = tuple(("Ridge-"+v, "Ridge-S+M") for v in VARIANTS) + tuple(
    ("Ridge-A+M", "Ridge-"+v) for v in VARIANTS)
CONTRASTS = (*MODEL_CONTRASTS, *SIGNAL_CONTRASTS)

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
        allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    tmp.replace(path)

def anonymous(value):
    if isinstance(value, list):
        return [anonymous(item) for item in value]
    if isinstance(value, dict):
        require(not {"battery_id", "battery_ids", "ids"}.intersection(value), "CELL_ROWS_MUST_REMAIN_PRIVATE")
        result = {}
        for key, item in value.items():
            if key in ("split_group_id", "original_experiment_group"):
                result["anonymous_"+key] = hashlib.sha256(str(item).encode()).hexdigest()[:16]
            else:
                result[key] = anonymous(item)
        return result
    return value

def csv_write(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    rows = [anonymous(row) for row in rows]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, (list, dict, tuple)) else value for key, value in row.items()})

def unit_identity(unit):
    model = unit.get("model", unit.get("arm"))
    split, seed = unit.get("split"), unit.get("seed")
    require(split in SPLITS and isinstance(model, str), "G1_G2_AND_MODEL_REQUIRED")
    require(seed in SEEDS if model in NEURAL else seed is None, "MODEL_SEED_IDENTITY_CHANGED")
    return split, model, seed

def registered_units():
    new, reused = set(), set()
    for split in SPLITS:
        new.update((split, model, seed) for model in MLPS for seed in SEEDS)
        new.update((split, "Ridge-"+variant, None) for variant in VARIANTS)
        reused.update((split, model, seed) for model in OLD_NEURAL for seed in SEEDS)
        reused.update((split, model, None) for model in REUSED_MODELS if model not in OLD_NEURAL)
    return new, reused

def validate_selection(path, expected_sha256, specs):
    require(sha(path) == expected_sha256, "SELECTION_BYTES_CHANGED")
    selected = read(path)
    require(selected.get("status") in ("COMPLETE", "SELECTION_COMPLETE"), "ALL_SELECTIONS_MUST_BE_SEALED")
    new, reused = registered_units()
    units = selected.get("units", [])
    old_units = selected.get("reused_units", [])
    # Prefer distinct provenance lists.  A combined list remains valid only if
    # it contains the entire exact roster; no unregistered winner may appear.
    if old_units:
        require({unit_identity(u) for u in units} == new, "EXACT_24_NEW_SELECTIONS_REQUIRED")
        require({unit_identity(u) for u in old_units} == reused, "EXACT_26_REUSED_SELECTIONS_REQUIRED")
        units = [*units, *old_units]
    else:
        require({unit_identity(u) for u in units} == new | reused, "EXACT_50_READOUT_ROSTER_REQUIRED")
    identities = [unit_identity(u) for u in units]
    require(len(identities) == len(set(identities)), "DUPLICATE_SELECTION_UNIT")
    terminal = ("COMPLETE", "SELECTED", "FAILED", "EXECUTION_LIMITED", "NO_QUERY_SUPERVISION", "SKIPPED")
    require(all(u.get("status") in terminal for u in units), "UNFINISHED_SELECTION_UNIT")
    success = {unit_identity(u) for u in units if u["status"] in ("COMPLETE", "SELECTED")}
    actual = [unit_identity(spec) for spec in specs]
    require(len(actual) == len(set(actual)) and set(actual) == success, "ARCHIVES_MUST_MATCH_ALL_SEALED_SUCCESSES")
    return selected, units

def overall_rows(units):
    """Each Ridge is one deterministic fit, never two independent seed rows."""
    buckets = defaultdict(list)
    for row in units:
        buckets[(row["model"], row["population"], row["window"])].append(row)
    result = []
    metrics = (*m.METRICS, *("cell_macro_"+v for v in m.METRICS))
    for (model, population, window), values in sorted(buckets.items()):
        seeds = SEEDS if model in NEURAL else (None,)
        per_seed, missing = [], []
        for seed in seeds:
            cells = [r for r in values if r["seed"] == seed]
            if len(cells) != 2 or {r["split"] for r in cells} != set(SPLITS):
                missing.extend(split+"/"+model+"/"+str(seed) for split in SPLITS
                    if split not in {r["split"] for r in cells})
                continue
            risk = {name: mean(r[name] for r in cells) if all(r[name] is not None for r in cells) else None for name in metrics}
            per_seed.append(dict(scope="G", model=model, seed=seed, population=population, window=window,
                aggregation="equal_G_risk", **{n:sum(r[n] for r in cells) for n in COUNTS}, **risk))
        result.extend(per_seed)
        complete = len(per_seed) == len(seeds) and not missing
        same = complete and all(len({r[n] for r in per_seed}) == 1 for n in COUNTS)
        result.append(dict(scope="G",model=model,seed="mean",population=population,window=window,
            aggregation="equal_G_then_seed_risks_no_prediction_ensemble",seed_count=len(per_seed),
            status="COMPLETE" if same else "EXECUTION_LIMITED", missing_units=missing,
            **{n:per_seed[0][n] if same else None for n in COUNTS},
            **{n:mean(r[n] for r in per_seed) if complete and all(r[n] is not None for r in per_seed) else None for n in metrics}))
    return result

def one_contrast(rows, candidate, baseline, *, population, window):
    seeds = SEEDS if candidate in NEURAL or baseline in NEURAL else (None,)
    lookup = defaultdict(dict)
    for row in rows:
        if row["model"] in (candidate, baseline) and row["population"] == population and row["window"] == window:
            key = row["split"], row["source_dataset"], row["seed"], row["model"]
            require(row["battery_id"] not in lookup[key], "DUPLICATE_PAIRED_CELL")
            lookup[key][row["battery_id"]] = row
    missing, pairs, strata = [], [], []
    meta = dict(scope="G",candidate=candidate,baseline=baseline,contrast=candidate+" - "+baseline,
        population=population,window=window, expected_splits=list(SPLITS),expected_sources=list(SOURCES),
        deterministic_baseline_reused_across_seeds=baseline not in NEURAL and seeds != (None,))
    for split in SPLITS:
        for source in SOURCES:
            canonical = None
            for seed in seeds:
                a = lookup.get((split,source,seed if candidate in NEURAL else None,candidate))
                b = lookup.get((split,source,seed if baseline in NEURAL else None,baseline))
                if not a or not b:
                    missing.append(split+"/"+source+"/"+str(seed)+":missing_model_unit"); continue
                if set(a) != set(b) or canonical is not None and set(a) != canonical:
                    missing.append(split+"/"+source+"/"+str(seed)+":cell_identity_mismatch"); continue
                canonical = set(a)
                part = []
                for cell in sorted(a):
                    aa, bb = a[cell], b[cell]
                    if any(aa[k] != bb[k] for k in ("split_group_id","points","in_population")):
                        missing.append(split+"/"+source+"/"+str(seed)+":support_mismatch"); continue
                    if not aa["in_population"] or not aa["points"]: continue
                    part.append(dict(split=split,source_dataset=source,seed=seed,battery_id=cell,
                        split_group_id=aa["split_group_id"],points=aa["points"],candidate_mae=aa["mae"],baseline_mae=bb["mae"]))
                if not part:
                    missing.append(split+"/"+source+"/"+str(seed)+":no_window_support"); continue
                pairs.extend(part)
                by_group = defaultdict(list)
                for r in part:by_group[r["split_group_id"]].append(r)
                strata.append(dict(split=split,source_dataset=source,seed=seed,
                    candidate_mae=mean(mean(r["candidate_mae"] for r in g) for g in by_group.values()),
                    baseline_mae=mean(mean(r["baseline_mae"] for r in g) for g in by_group.values())))
    if missing:return dict(meta,status="EXECUTION_LIMITED",missing=sorted(set(missing))),[]
    cells = defaultdict(list)
    for r in pairs:cells[(r["split"],r["source_dataset"],r["split_group_id"],r["battery_id"])].append(r)
    clustered = defaultdict(list)
    for key, values in cells.items():
        if len(values) != len(seeds) or {r["seed"] for r in values} != set(seeds) or len({r["points"] for r in values}) != 1:
            return dict(meta,status="EXECUTION_LIMITED",missing=["seed_cell_support_mismatch"]),[]
        clustered[key[:3]].append(dict(points=values[0]["points"],
            candidate_mae=mean(r["candidate_mae"] for r in values),baseline_mae=mean(r["baseline_mae"] for r in values)))
    groups=[]
    for key, values in sorted(clustered.items()):
        a,b=(mean(r[k] for r in values) for k in ("candidate_mae","baseline_mae"))
        groups.append(dict(meta,**dict(zip(("split","source_dataset","split_group_id"),key)),
            candidate_mae=a,baseline_mae=b,gain_abs=b-a,batteries=len(values),points=sum(r["points"] for r in values)))
    def risk(predicate):
        values=[r for r in strata if predicate(r)]
        a,b=(mean(r[k] for r in values) for k in ("candidate_mae","baseline_mae"))
        return dict(candidate_mae=a,baseline_mae=b,gain_abs=b-a,gain_rel=(b-a)/b if b>0 else None)
    total=risk(lambda r:True)
    return dict(meta,status="COMPLETE",missing=[],**total,candidate_minus_baseline=-total["gain_abs"],
        by_split={s:risk(lambda r,s=s:r["split"]==s) for s in SPLITS},
        by_seed={str(s):risk(lambda r,s=s:r["seed"]==s) for s in seeds},
        by_source={s:risk(lambda r,s=s:r["source_dataset"]==s) for s in SOURCES},
        tested_groups=len(groups),paired_batteries=len(cells),points=sum(r["points"] for g in clustered.values() for r in g),
        improved_groups=sum(r["gain_abs"]>0 for r in groups),
        improved_group_fraction=mean(r["gain_abs"]>0 for r in groups)),groups

def paired_contrasts(rows):
    contrasts,groups=[],[]
    for candidate,baseline in CONTRASTS:
        for population in POPULATIONS:
            for window in m.WINDOWS:
                summary,pairs=one_contrast(rows,candidate,baseline,population=population,window=window)
                summary["comparison_family"]="model" if (candidate,baseline) in MODEL_CONTRASTS else "signal"
                contrasts.append(summary);groups.extend(pairs)
    return contrasts,groups

def signal_summary(contrasts,bootstrap):
    """Fixed numerical facts, without a post-hoc equivalence/winner threshold."""
    results=[]
    def at(candidate,baseline,population,window):
        found=[r for r in contrasts if all(r[k]==v for k,v in
            dict(candidate=candidate,baseline=baseline,population=population,window=window).items())]
        return found[0] if len(found)==1 else None
    def interval(candidate,baseline,population,window):
        found=[r for r in bootstrap if all(r[k]==v for k,v in
            dict(candidate=candidate,baseline=baseline,population=population,window=window).items())]
        return found[0] if len(found)==1 else None
    for variant in VARIANTS:
        model="Ridge-"+variant
        for population in POPULATIONS:
            for window in m.WINDOWS:
                added=at(model,"Ridge-S+M",population,window)
                remainder=at("Ridge-A+M",model,population,window)
                meta=dict(variant=variant,population=population,window=window,
                    additive_channel_attribution_claim=False,equivalence_margin_preregistered=False)
                if not added or not remainder or added['status']!='COMPLETE' or remainder['status']!='COMPLETE':
                    results.append(dict(meta,status='EXECUTION_LIMITED'));continue
                full_gain=added['gain_abs']+remainder['gain_abs']
                full_mae=remainder['candidate_mae'];variant_mae=added['candidate_mae']
                gain_G={g:added['by_split'][g]['gain_abs'] for g in SPLITS}
                remainder_G={g:remainder['by_split'][g]['gain_abs'] for g in SPLITS}
                results.append(dict(meta,status='COMPLETE',B0_mae=added['baseline_mae'],variant_mae=variant_mae,
                    FULL_mae=full_mae,variant_gain_over_B0=added['gain_abs'],FULL_gain_over_B0=full_gain,
                    variant_prediction_gain_to_FULL_gain_ratio=added['gain_abs']/full_gain if full_gain>0 else None,
                    FULL_gain_over_variant=remainder['gain_abs'],FULL_gain_over_variant_rel=remainder['gain_rel'],
                    variant_gain_by_G=gain_G,FULL_gain_over_variant_by_G=remainder_G,
                    variant_better_than_B0_in_both_G=all(v>0 for v in gain_G.values()),
                    FULL_better_than_variant_in_both_G=all(v>0 for v in remainder_G.values()),
                    variant_gain_ci95=(interval(model,'Ridge-S+M',population,window) or {}).get('gain_abs_ci95'),
                    FULL_gain_over_variant_ci95=(interval('Ridge-A+M',model,population,window) or {}).get('gain_abs_ci95')))
    return results

def score_archive(archive, *, split, model, seed, target_support="V1.1"):
    """Same old scorer, with the current two MLP names registered as seeded."""
    require(seed in SEEDS if model in NEURAL else seed is None,"TWO_SEEDS_OR_UNSEEDED_REFERENCE_REQUIRED")
    args=old.archive_fields(archive)
    state=archive.get("capacity_state")
    certification=archive.get("target_support",target_support)
    if isinstance(certification,np.ndarray) and certification.ndim==0:certification=certification.item()
    require(state is not None or certification=="V1.1","EXPLICIT_V1_1_SUPPORT_REQUIRED")
    valid=m.valid_mask(args[2],state);rows=[]
    for population in POPULATIONS:
        members=m.joint_population(valid) if population=="B_joint" else None
        _,cells=m.score(args[0],args[1],valid,*args[3:],members=members)
        rows.extend(dict(row,split=split,model=model,seed=seed,population=population) for row in cells)
    return rows

def run_readout(specs, *, selection_path, selection_sha256, output_dir, private_dir,
                original_groups=None, execution_flags=None, scope=None):
    selected,selected_units=validate_selection(selection_path,selection_sha256,specs)
    output_dir,private_dir=Path(output_dir),Path(private_dir)
    group_mapping_sha256=hashlib.sha256(json.dumps(original_groups or {},sort_keys=True,
        separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
    marker=output_dir/"READOUT_COMPLETE.json"
    if marker.exists():
        done=read(marker);require(done["selection_sha256"]==selection_sha256,"READOUT_SELECTION_CHANGED")
        require(done["original_group_mapping_sha256"]==group_mapping_sha256,"ORIGINAL_G_MAPPING_CHANGED")
        require(all(sha(output_dir/name)==digest for name,digest in done["public_sha256"].items()),"READOUT_PUBLIC_BYTES_CHANGED")
        return done
    rows,failures,supports,reused_archives=[],[],{},[]
    new,reused=registered_units()
    for spec in specs:
        identity=unit_identity(spec)
        if spec.get("status")=="READOUT_FAILED":
            require(bool(spec.get("failure_reason")),"FAILED_INFERENCE_REASON_REQUIRED")
            failures.append({k:spec.get(k) for k in ("split","model","seed","status","failure_reason")});continue
        require(sha(spec["path"])==spec["sha256"],"FROZEN_ARCHIVE_BYTES_CHANGED")
        with np.load(spec["path"],allow_pickle=False) as z:archive={k:z[k] for k in z.files}
        support=old.support_identity(archive)
        require(supports.setdefault(spec["split"],support)==support,"SAME_SPLIT_TARGET_AND_SUPPORT_CHANGED")
        rows.extend(score_archive(archive,split=spec["split"],model=spec["model"],seed=spec["seed"],
            target_support=spec.get("target_support","V1.1")))
        if identity in reused:reused_archives.append((spec,archive))
    sources,groups,units=old.aggregate_rows(rows)
    overall=overall_rows(units)
    contrasts,group_pairs=paired_contrasts(rows)
    bootstrap=old.bootstrap_pairs(group_pairs,resamples=2000,seed=20261028)
    information=signal_summary(contrasts,bootstrap)
    from .decision import decide
    decision=decide(contrasts,bootstrap,execution_flags=execution_flags,scope=scope)
    decision['readout_failures']=failures
    private_dir.mkdir(parents=True,exist_ok=True)
    risks=private_dir/"TEST_CELL_RISKS.jsonl"
    with risks.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
    from .error_decomposition import decompose_archives
    decomp,detail=decompose_archives(reused_archives,original_groups or {})
    write(private_dir/"ORIGINAL_G_ERROR_COMPONENTS_PRIVATE.json",detail)
    tables={"TEST_BY_SOURCE_SPLIT_SEED.csv":sources,"TEST_BY_GROUP.csv":groups,
        "TEST_BY_SPLIT_SEED.csv":units,"TEST_OVERALL.csv":overall,
        "PAIRED_CONTRASTS.csv":contrasts,"PAIRED_PROTOCOL_GROUPS.csv":group_pairs,
        "SIGNAL_INFORMATION_SUMMARY.csv":information,
        "ORIGINAL_G_ERROR_DECOMPOSITION.csv":decomp,
        "ORIGINAL_G_ERROR_BY_GROUP.csv":[{k:v for k,v in row.items() if k!='member_batteries'} for row in detail]}
    for name,table in tables.items():csv_write(output_dir/name,table)
    write(output_dir/"BOOTSTRAP.json",dict(status="COMPLETE",resamples=2000,seed=20261028,
        intervals=bootstrap,CI_is_resource_gate=False,auxiliary_multiplicity_corrected=False,
        limitations="exposed development cohort; paired frozen-model group sampling excludes selection/training uncertainty"))
    write(output_dir/"RESEARCH_DECISION.json",decision)
    names=[*tables,"BOOTSTRAP.json","RESEARCH_DECISION.json"]
    done=dict(status="COMPLETE",readout_status="PARTIAL" if failures or len(specs)<50 else "COMPLETE",
        selection_sha256=selection_sha256,original_group_mapping_sha256=group_mapping_sha256,
        registered_new_units=len(new),registered_reused_units=len(reused),
        registered_selection_units=len(selected_units),readout_units=len(specs),scored_readout_units=len(specs)-len(failures),
        readout_failures=failures,cell_risk_rows=len(rows),support_identity_by_split=supports,
        aggregation="point_cell_pair_source_G_seed_risks; deterministic Ridge not independent seeds",
        public_sha256={name:sha(output_dir/name) for name in names},
        private_sha256={risks.name:sha(risks),"ORIGINAL_G_ERROR_COMPONENTS_PRIVATE.json":sha(private_dir/"ORIGINAL_G_ERROR_COMPONENTS_PRIVATE.json")},
        private_arrays_published=False,test_reselection_performed=False)
    write(marker,done)
    return done
