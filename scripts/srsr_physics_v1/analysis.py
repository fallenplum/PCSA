"""Locked comparisons, independent array replay and complete negative-result reporting."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from . import data
from .independent_replay import replay_archive, native_values


METRICS=("MAPE","MAE","RMSE")


def csv_write(path,rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _cell_index(rows, with_seed=False):
    indexed = {}
    for row in rows:
        key = (str(row["domain"]), str(row["battery_id"]), str(row["window"]))
        if with_seed:
            key += (str(row["seed"]),)
        if key in indexed:
            raise AssertionError("DUPLICATE_PAIRED_CELL_WINDOW_OR_SEED")
        assert isinstance(row["points"], (int, np.integer)) and row["points"] > 0, "INVALID_NATIVE_RISK_SUPPORT_COUNT"
        assert all(np.isfinite(row[metric]) for metric in METRICS), "NONFINITE_NATIVE_RISK"
        indexed[key] = row
    return indexed


def summarize(cells,phase,split,arm,expected_seeds=None):
    assert cells, "EMPTY_NATIVE_RISK_ROWS"
    indexed = _cell_index(cells, with_seed=True)
    cells = [indexed[key] for key in sorted(indexed)]
    observed_seeds={str(row["seed"]) for row in cells}
    expected_seeds=observed_seeds if expected_seeds is None else {str(seed) for seed in expected_seeds}
    assert observed_seeds == expected_seeds, "MISSING_OR_UNREGISTERED_COMPLETE_SEED"
    grouped=defaultdict(list)
    for row in cells:
        grouped[(row["window"],str(row["seed"]),row["domain"])].append(row)
    risk=[]
    for (window,seed,domain),values in grouped.items():
        for metric in METRICS:
            risk.append(dict(phase=phase,split=split,arm=arm,domain=domain,seed=seed,window=window,
                metric=metric,value=float(np.mean([v[metric] for v in values])),n_cells=len(values),
                n_points=sum(v["points"] for v in values),aggregation="battery_equal_within_domain"))
    # Seed risk is averaged within the same observed battery before aggregation.
    averaged=defaultdict(list)
    for row in cells:
        averaged[(row["domain"],row["battery_id"],row["window"])].append(row)
    means=[]
    for (domain,battery,window),values in averaged.items():
        assert len(values)==len(expected_seeds) and {str(v["seed"]) for v in values}==expected_seeds, "MISSING_OR_DUPLICATE_PAIRED_SEED"
        assert len({v["points"] for v in values})==1, "SEED_SCORING_SUPPORT_COUNT_CHANGED"
        means.append(dict(domain=domain,battery_id=battery,window=window,seed="seed_mean",
            points=values[0]["points"],**{metric:float(np.mean([v[metric] for v in values])) for metric in METRICS}))
    by_domain=defaultdict(list)
    for row in means:
        by_domain[(row["window"],row["domain"])].append(row)
    for (window,domain),values in by_domain.items():
        for metric in METRICS:
            risk.append(dict(phase=phase,split=split,arm=arm,domain=domain,seed="seed_mean",window=window,
                metric=metric,value=float(np.mean([v[metric] for v in values])),n_cells=len(values),
                n_points=sum(v["points"] for v in values),aggregation="seed_within_battery_then_battery_equal"))
    windows=sorted({row["window"] for row in means})
    domain_rows = list(risk)
    for seed in sorted({row["seed"] for row in domain_rows}):
        for window in windows:
            for metric in METRICS:
                values=[r for r in domain_rows if r["seed"]==seed and r["window"]==window and r["metric"]==metric]
                if not values:
                    continue
                risk.append(dict(phase=phase,split=split,arm=arm,domain="DOMAIN_MACRO",seed=seed,window=window,
                    metric=metric,value=float(np.mean([v["value"] for v in values])),n_cells=sum(v["n_cells"] for v in values),
                    n_points=sum(v["n_points"] for v in values),aggregation="equal_available_domains"))
    return risk,means


def paired(control,candidate,phase,split,control_name,candidate_name,bootstrap=10000,primary_comparison=False):
    assert isinstance(bootstrap, (int, np.integer)) and bootstrap > 0, "POSITIVE_BOOTSTRAP_COUNT_REQUIRED"
    by_base=_cell_index(control)
    by_new=_cell_index(candidate)
    if set(by_base)!=set(by_new):
        raise AssertionError("PAIRED_BATTERY_WINDOW_SUPPORT_DIFFERS")
    rng=np.random.default_rng(20261114)
    rows=[]
    private=[]
    windows=sorted({key[2] for key in by_base})
    for window in windows:
        domains=sorted({key[0] for key in by_base if key[2]==window})
        for metric in METRICS:
            domain_gains=[]
            domain_draws=[]
            total=0
            for domain in domains:
                keys=sorted(k for k in by_base if k[0]==domain and k[2]==window)
                values=np.asarray([by_base[k][metric]-by_new[k][metric] for k in keys])
                assert all(by_base[k]["points"]==by_new[k]["points"] for k in keys)
                indices=rng.integers(0,len(values),size=(bootstrap,len(values)))
                draws=values[indices].mean(1)
                domain_draws.append(draws)
                domain_gains.append(float(values.mean()))
                total+=len(values)
                lo,hi=np.quantile(draws,[.025,.975])
                rows.append(dict(phase=phase,split=split,control=control_name,candidate=candidate_name,
                    domain=domain,seed="seed_mean",window=window,metric=metric,gain=float(values.mean()),
                    ci_low=float(lo),ci_high=float(hi),n_pairs=len(values),
                    improvement_fraction=float(np.mean(values>0)),worsening_fraction=float(np.mean(values<0)),
                    aggregation="paired_battery_after_within_battery_seed_mean"))
                for key,gain in zip(keys,values):
                    private.append(dict(domain=domain,battery_id=key[1],window=window,metric=metric,
                        control=control_name,candidate=candidate_name,gain=float(gain)))
            draws=np.stack(domain_draws).mean(0)
            lo,hi=np.quantile(draws,[.025,.975])
            row=dict(phase=phase,split=split,control=control_name,candidate=candidate_name,
                domain="DOMAIN_MACRO",seed="seed_mean",window=window,metric=metric,
                gain=float(np.mean(domain_gains)),ci_low=float(lo),ci_high=float(hi),n_pairs=total,
                positive_domains=int(np.sum(np.asarray(domain_gains)>0)),domains=len(domains),
                aggregation="domain_equal_stratified_paired_battery_bootstrap_after_seed_mean")
            if primary_comparison and split=="test" and window=="full" and metric=="MAPE":
                simultaneous=np.quantile(draws,[.0125,.9875])
                row.update(family_two_97p5_ci_low=float(simultaneous[0]),family_two_97p5_ci_high=float(simultaneous[1]),
                           multiplicity_family="two_preregistered_target_full_MAPE_comparisons",
                           conditional_familywise_confidence=.95, per_comparison_confidence=.975)
            rows.append(row)
    return rows,private


def compare_seeds(base,candidate,phase,split,control,candidate_name):
    a=_cell_index(base, with_seed=True)
    b=_cell_index(candidate, with_seed=True)
    assert set(a)==set(b)
    values=defaultdict(list)
    for key in a:
        assert a[key]["points"] == b[key]["points"], "PAIRED_SEED_SCORING_SUPPORT_COUNT_CHANGED"
        for metric in METRICS:
            values[(key[0],key[2],key[3],metric)].append(a[key][metric]-b[key][metric])
    rows=[]
    for (domain,window,seed,metric),gains in values.items():
        rows.append(dict(phase=phase,split=split,control=control,candidate=candidate_name,
            domain=domain,seed=seed,window=window,metric=metric,gain=float(np.mean(gains)),
            n_pairs=len(gains),aggregation="paired_battery_within_fitted_seed"))
    return rows


def near_tail_comparison(pairs, domains, phase, control, candidate):
    selected = [row for row in pairs if row["phase"] == phase and row["split"] == "test"
                and row["control"] == control and row["candidate"] == candidate and row["metric"] == "MAE"]
    near = {(row["domain"], row["battery_id"]): row["gain"] for row in selected if row["window"] == "near"}
    tail = {(row["domain"], row["battery_id"]): row["gain"] for row in selected if row["window"] == "tail"}
    assert len(near) == sum(row["window"] == "near" for row in selected), "DUPLICATE_NEAR_PAIRED_BATTERY"
    assert len(tail) == sum(row["window"] == "tail" for row in selected), "DUPLICATE_TAIL_PAIRED_BATTERY"
    results = []
    for domain in domains:
        near_keys = {key for key in near if key[0] == domain}
        tail_keys = {key for key in tail if key[0] == domain}
        common = sorted(near_keys & tail_keys)
        row = dict(phase=phase, control=control, candidate=candidate, domain=domain, cells=len(common),
                   near_available_cells=len(near_keys), tail_available_cells=len(tail_keys),
                   near_only_cells=len(near_keys - tail_keys), tail_only_cells=len(tail_keys - near_keys),
                   scoring_population="same_battery_near_and_tail_intersection_after_seed_mean")
        if not common:
            row["status"] = "NO_COMMON_NEAR_TAIL_SUPPORT"
        else:
            a, b = np.asarray([near[key] for key in common]), np.asarray([tail[key] for key in common])
            row.update(near_MAE_gain=float(a.mean()), tail_MAE_gain=float(b.mean()),
                       both_improved=int(((a > 0) & (b > 0)).sum()),
                       near_cost_tail_gain=int(((a < 0) & (b > 0)).sum()),
                       near_gain_tail_cost=int(((a > 0) & (b < 0)).sum()),
                       both_worse=int(((a < 0) & (b < 0)).sum()),
                       neutral_cells=int(((a == 0) | (b == 0)).sum()))
            assert sum(row[key] for key in ("both_improved", "near_cost_tail_gain", "near_gain_tail_cost",
                                            "both_worse", "neutral_cells")) == len(common)
        results.append(row)
    return results


def compute_costs(fits, attempts):
    """Report recorded process allocation time, preserving incomplete coverage."""
    fit_attempts = [row for row in attempts if row["mode"] == "fit"]
    costs = []
    for arm in sorted({row["unit"]["arm"] for row in fits}):
        selected = [row for row in fits if row["unit"]["arm"] == arm]
        actual = [row for row in fit_attempts if row["unit"]["arm"] == arm]
        assert all(np.isfinite(row["wall_seconds"]) and row["wall_seconds"] >= 0 for row in actual), "INVALID_PROCESS_COST"
        expected_names = {row["unit"]["name"] for row in selected}
        observed_names = {row["unit"]["name"] for row in actual}
        elapsed = sum(row["wall_seconds"] for row in actual) if actual else None
        evidence = "COMPLETE_LOGGED_FIT_UNIT_COVERAGE" if expected_names <= observed_names else "PARTIAL_OR_MISSING_PROCESS_LOG"
        main_visits = sum(row["sample_presentations"] for row in selected)
        auxiliary_visits = (sum(row["auxiliary_input_presentations"] for row in selected)
                            if all("auxiliary_input_presentations" in row for row in selected) else None)
        costs.append(dict(phase="P3" if arm.startswith("F") else "P1", arm=arm, completed_fits=len(selected),
            successful_updates=sum(row["successful_updates"] for row in selected),
            sample_visits=main_visits, auxiliary_prefix_sample_visits=auxiliary_visits,
            total_training_prefix_sample_visits=main_visits+auxiliary_visits if auxiliary_visits is not None else None,
            sample_visit_scope="sample_visits_counts_main_K100_battery_draws;auxiliary_prefixes_separate;validation_excluded",
            wall_hours=elapsed / 3600. if elapsed is not None else None,
            gpu_hours=elapsed / 3600. if elapsed is not None else None,
            process_attempts=len(actual) if actual else None,
            recorded_process_attempts=len(actual),
            failed_process_attempts=sum(row["returncode"] != 0 for row in actual) if actual else None,
            fit_units_with_logged_attempt=len(expected_names & observed_names),
            fit_units_without_logged_attempt=len(expected_names - observed_names), cost_evidence_status=evidence,
            peak_memory_mib=max(row["peak_gpu_allocated_bytes"] or 0 for row in selected) / 2**20,
            cost_scope="new_registered_fits;recorded_process_attempts_include_recorded_failures;historical_training_and_diagnostics_separate",
            gpu_hour_scope="assigned_process_wall_time_including_IO_and_shared_GPU_contention;unlogged_attempt_time_unknown"))
    return costs


def _curve_diagnostics(binding,spec):
    """Fixed first context and ID-hash source subset, with no target intervention."""
    from . import runtime
    from .model import build
    context=spec["source_inner_contexts"][0]
    pack=data.load(binding,context["name"],context["outer"],"val")
    order=sorted(range(len(pack["ids"])),key=lambda i:hashlib.sha256(str(pack["ids"][i]).encode()).hexdigest())[:8]
    small={key:(value if key=="query_records" else np.asarray(value)[order]) for key,value in pack.items()}
    tensors=runtime.tensor_pack(small,"cuda")
    private=Path(binding["private_root"])
    curves=[]
    for arm in ("R2","F1","F2","F3","F4","F5"):
        unit=next(u for u in spec["development_units"] if u["context"]==context["name"] and u["arm"]==arm)
        model,_=build(arm,2024,runtime.initializer(binding,2024))
        selected=torch.load(private/"fits"/unit["name"]/"selected.pt",map_location="cpu",weights_only=False)
        model.load_state_dict(selected["model"],strict=True)
        model=model.cuda().eval()
        query=np.concatenate(([100],data.QUERY))
        with torch.no_grad():
            out=model(**runtime.inputs(tensors,slice(None)),query_records=query,return_context=True)
        tau=(query-100)/1000.
        curves.append(dict(arm="F0" if arm=="R2" else arm,domain="SOURCE_CONTEXT_HUST",seed=2024,split="source_validation",
            quantity="predicted_SOH",aggregation="source_validation_mean",tau=tau.tolist(),
            values=native_values(out["queries"].cpu().numpy()).mean(0).tolist(),unit="SOH_fraction",cells=len(order)))
        context_out=out["context"]
        if "effective_damage" in context_out:
            state=context_out["effective_damage"].detach().cpu().numpy().mean((0,2))
            quantity="effective_cumulative_increment"
        else:
            state=context_out["future"].detach().cpu().numpy().mean((0,2))
            quantity="latent_state_coordinate_mean"
        curves.append(dict(arm="F0" if arm=="R2" else arm,domain="SOURCE_CONTEXT_HUST",seed=2024,split="source_validation",
            quantity=quantity,aggregation="source_validation_mean",tau=tau.tolist(),values=state.tolist(),
            unit="learned_dimensionless",cells=len(order)))
        del model
        torch.cuda.empty_cache()
    return curves


def run(binding,spec):
    private,public=Path(binding["private_root"]),Path(binding["public_root"])
    seal=data.read(public/"ALL_SOURCE_SELECTIONS_SEALED.json")
    assert seal["status"]=="DONE_WITH_EVIDENCE" and len(seal["new_source_selections"])==108
    output=private/"analysis"
    output.mkdir(parents=True,exist_ok=True)
    candidate_document=data.read(public/"P3_CANDIDATE_LOCK.json")
    candidate=candidate_document["selected_arm"]
    assert candidate_document["source_only"] is True and candidate_document["target_results_used"] is False
    assert data.sha(public/"P3_CANDIDATE_LOCK.json")==seal["P3_candidate_lock_sha256"]
    all_units=spec["development_units"]+spec["fixed_confirmation_units"]+candidate_document["confirmation_units"]
    expected_fits={unit["name"]:unit for unit in all_units}
    assert len(expected_fits)==len(all_units)==108
    bindings=data.read(Path(binding["runtime_root"])/"SOURCE_BINDINGS_FLOW.json")
    original={(row["fold"],row["seed"]):row for row in bindings}
    assert len(original)==len(bindings)==30
    reused_units=[dict(name=f"REUSE__{row['fold']}__R0__{row['seed']}",phase="historical_reuse",
                       context=row["fold"],fold=row["fold"],arm="R0",seed=row["seed"]) for row in bindings]
    expected_targets={unit["name"]:unit for unit in spec["fixed_confirmation_units"]+candidate_document["confirmation_units"]+reused_units}
    expected_inners={unit["name"]:unit for unit in spec["development_units"]}
    evaluations=[data.read(path) for path in sorted((public/"evaluations").glob("*.json"))]
    targets=[r for r in evaluations if r["role"]=="test"]
    inners=[r for r in evaluations if r["role"]=="inner"]
    assert len(targets)==90 and len(inners)==48,(len(targets),len(inners))
    assert {row["unit"]["name"]:row["unit"] for row in targets}==expected_targets, "TARGET_UNIT_MATRIX_IDENTITY_DIFFERS"
    assert {row["unit"]["name"]:row["unit"] for row in inners}==expected_inners, "INNER_UNIT_MATRIX_IDENTITY_DIFFERS"
    assert all(row["status"]=="DONE_WITH_EVIDENCE" and row["lock_sha256"]==seal["lock_sha256"] and
               row["target_used_for_selection"] is False for row in targets+inners)
    fits=[data.read(p) for p in sorted((public/"fits").glob("*.json"))]
    assert len(fits)==108 and all(2500<=row["successful_updates"]<=4000 for row in fits)
    assert {row["unit"]["name"]:row["unit"] for row in fits}==expected_fits, "SOURCE_FIT_UNIT_MATRIX_IDENTITY_DIFFERS"
    fits_by_name={row["unit"]["name"]:row for row in fits}
    sealed_fits={row["name"]:row for row in seal["new_source_selections"]}
    assert len(sealed_fits)==108 and set(sealed_fits)==set(expected_fits)
    for name,fit in fits_by_name.items():
        assert data.sha(public/"fits"/(name+".json"))==sealed_fits[name]["fit_receipt_sha256"]
        assert fit["selected_checkpoint_sha256"]==sealed_fits[name]["selected_checkpoint_sha256"]
    from .forward_replay import run as replay_forward
    forward_replay=replay_forward(binding,spec,all_units,device="cuda")
    assert forward_replay["status"]=="DONE_WITH_EVIDENCE", "SELECTED_SOURCE_FORWARD_REPLAY_INCOMPLETE"
    records=defaultdict(list)
    risks=[]
    independent=[]
    dynamics_support=[]
    anchor_components=[]
    private_anchor_components=[]
    private_trajectories=[]
    for receipt in evaluations:
        unit,role=receipt["unit"],receipt["role"]
        if role not in ("inner","test"):
            continue
        if unit["arm"]=="R0" and role=="test":
            old=original[(unit["fold"],unit["seed"])]
            directory=private/"reused_R0"/old["name"]
            assert receipt["selected_checkpoint_sha256"]==old["selected_checkpoint_sha256"]
        else:
            directory=private/"evaluations"/unit["name"]
            assert receipt["selected_checkpoint_sha256"]==fits_by_name[unit["name"]]["selected_checkpoint_sha256"]
        archive=directory/(role+".npz")
        receipt_path=public/"evaluations"/(unit["name"]+"__"+role+".json")
        replay=replay_archive(archive,receipt_path,directory/(role+"_cells.json"),return_details=True)
        assert replay["status"]=="PASS",(unit["name"],replay["discrepancies"])
        cells=replay.pop("private_cell_metrics")
        for row in cells:
            row.update(seed=str(unit["seed"]),context=unit["context"])
        phase="P3" if unit["arm"].startswith("F") else "P1"
        records[(phase,role,unit["arm"])].extend(cells)
        independent.append(dict(unit=unit,role=role,**replay))
        with np.load(archive,allow_pickle=False) as arrays:
            queries=arrays["queries"]
            increase=np.diff(queries,axis=1)>1e-6
            native_queries=native_values(queries)
            scored_domains=sorted(set(arrays["domains"].astype(str).tolist()))
            dynamics_support.append(dict(phase=phase,split=role,arm=unit["arm"],
                domain=scored_domains[0] if len(scored_domains)==1 else "MULTI_SOURCE",
                context=unit["context"],fold=unit["fold"],seed=unit["seed"],
                cells=len(queries),known_query_edges=increase.size,
                nonmonotonic_edges=int(increase.sum()),nonmonotonic_fraction=float(increase.mean()),
                known_queries=int(native_queries.size),negative_native_queries=int((native_queries<0).sum()),
                native_queries_above_one=int((native_queries>1).sum()),
                above_one_interpretation="descriptive_normalization_level;observed_capacity_recovery_can_exceed_one"))
            if role=="test":
                anchor_valid=arrays["anchor_capacity_state"]==1
                pred_anchor=native_values(arrays["learned_anchor"])
                true_anchor=native_values(arrays["anchor_label_encoded"])
                pred=native_values(arrays["prediction"])
                truth=native_values(arrays["target_encoded"])
                legal=arrays["score_mask"] & (np.arange(5000)[None]>=100) & (truth>.01)
                components=[]
                for cell in range(len(queries)):
                    if not anchor_valid[cell] or not legal[cell].any():
                        continue
                    support=legal[cell]
                    anchor_error=float(pred_anchor[cell]-true_anchor[cell])
                    change_error=pred[cell,support]-pred_anchor[cell]-(truth[cell,support]-true_anchor[cell])
                    error=pred[cell,support]-truth[cell,support]
                    components.append(dict(anchor_MAE=abs(anchor_error),anchor_signed_error=anchor_error,
                        change_MAE=float(np.abs(change_error).mean()),anchor_MSE=anchor_error**2,
                        change_MSE=float(np.square(change_error).mean()),
                        cross_term=float(2*anchor_error*change_error.mean()),
                        total_MSE=float(np.square(error).mean()),level_MSE=float(error.mean()**2),
                        centered_shape_MSE=float(np.square(error-error.mean()).mean())))
                    private_anchor_components.append(dict(battery_id=str(arrays["ids"][cell]),arm=unit["arm"],
                        domain=unit["fold"],seed=unit["seed"],**components[-1]))
                row=dict(arm=unit["arm"],domain=unit["fold"],seed=unit["seed"],cells=len(queries),
                    observed_anchor_cells=int(anchor_valid.sum()),diagnosable_cells=len(components))
                if components:
                    row.update({key:float(np.mean([value[key] for value in components])) for key in components[0]})
                    assert np.isclose(row["total_MSE"],row["anchor_MSE"]+row["change_MSE"]+row["cross_term"],atol=1e-10,rtol=1e-10)
                anchor_components.append(row)
            if role=="test" and unit["seed"]==2024:
                ids=arrays["ids"].astype(str)
                ix=min(range(len(ids)),key=lambda i:hashlib.sha256(ids[i].encode()).hexdigest())
                valid=arrays["score_mask"][ix]
                coordinate=np.arange(101,5001)
                native_truth=native_values(arrays["target_encoded"][ix,100:])
                native_pred=native_values(arrays["prediction"][ix,100:])
                private_trajectories.append(dict(phase=phase,split="target",arm=unit["arm"],domain=unit["fold"],seed=2024,
                    tau=((coordinate-100)/1000.).tolist(),prediction=native_pred.tolist(),
                    truth=np.where(valid[100:],native_truth,0.).tolist(),truth_mask=valid[100:].tolist()))
    for fit in fits:
        archive=private/"fits"/fit["unit"]["name"]/"source_validation.npz"
        receipt_path=public/"fits"/(fit["unit"]["name"]+".json")
        replay=replay_archive(archive,receipt_path)
        assert replay["status"]=="PASS",(fit["unit"]["name"],replay["discrepancies"])
        independent.append(dict(unit=fit["unit"],role="source_selected_validation",**replay))
    means={}
    for (phase,role,arm),cells in list(records.items()):
        expected_seeds = spec["seeds"] if role == "test" else {unit["seed"] for unit in spec["development_units"] if unit["arm"] == arm}
        rows,average=summarize(cells,phase,role,arm,expected_seeds=expected_seeds)
        risks.extend(rows)
        means[(phase,role,arm)]=average
    # F0 is an exact alias of the R2 Flow control, without a new fit or prediction.
    for role in ("inner","test"):
        records[("P3",role,"F0")]=records[("P1",role,"R2")]
        means[("P3",role,"F0")]=means[("P1",role,"R2")]
        risks.extend(dict(r,phase="P3",arm="F0") for r in list(risks) if r["phase"]=="P1" and r["split"]==role and r["arm"]=="R2")
    records[("P3","test","R0")]=records[("P1","test","R0")]
    means[("P3","test","R0")]=means[("P1","test","R0")]
    comparisons=[]
    pairs=[]
    planned=[("P1","inner","R1","R2"),("P1","inner","R2","R4"),
        ("P1","inner","R0","R2"),("P1","inner","R1","R3"),
        ("P1","inner","N1","R2"),("P1","inner","N2","R2"),
        ("P1","test","R0","R2"),("P3","test","F0",candidate),("P3","test","R0",candidate)]
    planned.extend(("P3","inner","F0",arm) for arm in ("F1","F2","F3","F4","F5"))
    planned.extend((("P3","inner","F1","F2"),("P3","inner","F2","F3"),
                    ("P3","inner","F2","F4"),("P3","inner","F5","F2")))
    primary_pairs = {("P1", "test", "R0", "R2"), ("P3", "test", "F0", candidate)}
    for phase,role,control,new in planned:
        result,individual=paired(means[(phase,role,control)],means[(phase,role,new)],phase,role,control,new,
                                 bootstrap=spec["scoring"]["bootstrap"],
                                 primary_comparison=(phase, role, control, new) in primary_pairs)
        comparisons.extend(result)
        pairs.extend(dict(r,phase=phase,split=role) for r in individual)
        comparisons.extend(compare_seeds(records[(phase,role,control)],records[(phase,role,new)],phase,role,control,new))
    csv_write(output/"PER_CELL_PAIRED_GAINS.csv",pairs)
    same_cells=[]
    for phase,role,control,new in planned:
        if role!="test":
            continue
        same_cells.extend(near_tail_comparison(pairs, spec["folds"], phase, control, new))
    leave_one=[]
    for phase,control,new in (("P1","R0","R2"),("P3","F0",candidate)):
        values=[r for r in comparisons if r["phase"]==phase and r["split"]=="test" and r["control"]==control and r["candidate"]==new
                and r["seed"]=="seed_mean" and r["window"]=="full" and r["metric"]=="MAPE" and r["domain"]!="DOMAIN_MACRO"]
        for deleted in spec["folds"]:
            retained=[r for r in values if r["domain"]!=deleted]
            leave_one.append(dict(phase=phase,control=control,candidate=new,descriptively_omitted_domain=deleted,
                remaining_domains=len(retained),MAPE_gain=float(np.mean([r["gain"] for r in retained]))))
    attempts=[]
    attempt_path=public/"PROCESS_ATTEMPTS.jsonl"
    if attempt_path.exists():
        attempts=[json.loads(line) for line in attempt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fit_attempts=[row for row in attempts if row["mode"]=="fit"]
    costs=compute_costs(fits, attempts)
    label_visits=[]
    for fit in fits:
        unit=fit["unit"]
        log=private/"fits"/unit["name"]/"updates.jsonl"
        steps=[json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(steps)==fit["successful_updates"] and [r["update"] for r in steps]==list(range(1,len(steps)+1))
        history=data.read(private/"fits"/unit["name"]/"history.json")
        label_visits.append(dict(unit=unit["name"],arm=unit["arm"],fold=unit["fold"],seed=unit["seed"],
            main_query_supervised_point_visits=sum(r["query_denominator"] for r in steps),
            auxiliary_query_supervised_point_visits=sum(r["query_denominator"] for r in steps),
            main_anchor_supervised_point_visits=sum(r["anchor_denominator"] for r in steps),
            auxiliary_anchor_supervised_point_visits=sum(r["auxiliary_anchor_denominator"] for r in steps),
            logged_validation_legal_point_comparisons=sum(r["source_validation"]["full"]["points"] for r in history),
            count_scope="logged_logical_supervision_and_scoring_visits;array_decoding_and_failed_setup_IO_separate",
            target_gradient_or_selection_label_visits=0))
    p2=data.read(public/"P2_COMPLETE.json")
    mechanism_rows=[]
    gradient_rows=[]
    for path in sorted((public/"P2").glob("DEV*.json")):
        item=data.read(path)
        if item.get("status")!="DONE_WITH_EVIDENCE":
            continue
        unit=item["unit"]
        gradient_rows.append(dict(context=unit["context"],arm=unit["arm"],
            gradient_failures=item["gradient_diagnostics"]["gradient_failures"],
            repeated_gradient_bitwise_equal=item["gradient_diagnostics"]["repeated_gradient_vector_bitwise_equal"]))
        for intervention in item["intervention_receipts"]:
            mechanism_rows.append(dict(context=unit["context"],arm=unit["arm"],
                intervention=intervention["intervention"],cells=intervention["total_cells"],
                diagnosable_cells=intervention["diagnosable_cells"],unpaired_cells=intervention["unpaired_cells"],
                compatible_fraction=intervention["diagnosable_cells"]/intervention["total_cells"],
                **intervention["paired_mean"]))
    association_document=data.read(public/"P2_BEHAVIOR_GAIN_ASSOCIATIONS.json")
    association_rows=[]
    for item in association_document["analyses"]:
        value=item["association"]
        association_rows.append(dict(context=item["context"],control=item["control"],candidate=item["candidate"],
            operator=item["operator"],coefficient=value["coefficient"],status=value["status"],
            rows=value["rows_finite"],positive_gain_cells=item["positive_gain_cells"],negative_gain_cells=item["negative_gain_cells"]))
    reuse_certificate=data.read(public/"R0_SOURCE_CERTIFICATION.json")
    restoration=data.read(Path(binding["runtime_root"])/"INITIALIZATION_RESTORE_AMENDMENT.json")
    source_gates=[]
    gate_rows=[]
    for name in ("P1_SOURCE_GATES.json","P3_SOURCE_GATES.json"):
        path=public/name
        if path.exists():
            gate=data.read(path)
            source_gates.append(gate)
            for row in gate["comparisons"]:
                gate_rows.append(dict(phase=name[:2],name=row["candidate"]+"_versus_"+row["control"],
                    status="DIRECTIONAL_GO" if row["descriptive_directional_conditions_met"] else "DIRECTIONAL_NO_GO",
                    value=row["macro_MAPE_gain"],threshold="positive_macro_gain_and_at_least3_nonworsening_source_contexts",
                    evidence="source_inner_only;execution_continues_in_both_cases"))
            data.write(public/(name[:2]+"_GO_NOGO.json"),dict(status="RECORDED_WITHOUT_EXECUTION_CONTROL",comparisons=[r for r in gate_rows if r["phase"]==name[:2]],
                scientific_significance_claim=False,business_catastrophe_threshold_available=False))
    full_main=[r for r in comparisons if r["split"]=="test" and r["domain"]=="DOMAIN_MACRO" and r["window"]=="full" and r["metric"]=="MAPE" and r["seed"]=="seed_mean"]
    corrected=[row for row in comparisons if "family_two_97p5_ci_low" in row]
    assert (len(corrected)==2 and
            {(row["phase"],row["split"],row["control"],row["candidate"]) for row in corrected}==primary_pairs), \
        "BONFERRONI_FAMILY_MUST_CONTAIN_ONLY_TWO_REGISTERED_PRIMARY_COMPARISONS"
    decisions={}
    for phase,control,new in (("P1","R0","R2"),("P3","F0",candidate)):
        row=next(r for r in full_main if r["phase"]==phase and r["control"]==control and r["candidate"]==new)
        direction="SUPPORTED_CONDITIONAL_MEAN_IMPROVEMENT" if row["gain"]>0 else "NOT_SUPPORTED_IN_THIS_CONFIRMATION"
        domain_results=[r for r in comparisons if r["phase"]==phase and r["split"]=="test" and r["control"]==control and r["candidate"]==new
                        and r["seed"]=="seed_mean" and r["window"]=="full" and r["metric"]=="MAPE" and r["domain"]!="DOMAIN_MACRO"]
        worst=sorted(domain_results,key=lambda r:r["gain"])[:3]
        decisions["P1_R2" if phase=="P1" else "P3_candidate"]=dict(status=direction,
            candidate=new,control=control,MAPE_gain_pp=row["gain"],conditional_CI95=[row["ci_low"],row["ci_high"]],
            family_two_conditional_CI97p5=[row["family_two_97p5_ci_low"],row["family_two_97p5_ci_high"]],
            positive_domains=row["positive_domains"],domains=row["domains"],
            mechanism_entry="requires_source_operator_repeatability_and_independent_external_cells;full_condition_not_established_here",
            decision=f"{new}相对{control}的十域等权MAPE收益为{row['gain']:.6f}个百分点，正向来源{row['positive_domains']}/{row['domains']}。",
            positive=[f"配对条件95%区间为[{row['ci_low']:.6f}, {row['ci_high']:.6f}]个百分点。两项主要比较的Bonferroni条件97.5%区间为[{row['family_two_97p5_ci_low']:.6f}, {row['family_two_97p5_ci_high']:.6f}]个百分点。"],
            negative=[f"{r['domain']}的MAPE收益为{r['gain']:.6f}个百分点。" for r in worst],
            unknown=["增加的确定性特征与参数化存在交互，来源工况和健康状态混杂仍需独立数据。",
                     "算子行为及bootstrap支持范围受已暴露域、固定已拟合种子和状态坐标可辨识性限制。"],
            entry_conditions=[dict(name="十域平均预测收益",status="SATISFIED" if row["gain"]>0 else "UNSATISFIED",evidence=f"gain={row['gain']:.6f}pp"),
                              dict(name="独立物理状态真值和严格物理时轴",status="PENDING",evidence="P0认证缺口保留"),
                              dict(name="未知外部来源独立确认",status="PENDING",evidence="现十域存在历史研发曝光")])
        if phase=="P3":
            practical=next(r for r in full_main if r["phase"]=="P3" and r["control"]=="R0")
            decisions["P3_candidate"]["practical_original_R0_MAPE_gain_pp"]=practical["gain"]
            decisions["P3_candidate"]["decision"]+=f"相对原SR111控制的描述性MAPE收益为{practical['gain']:.6f}个百分点。"
            if practical["gain"]<=0:
                decisions["P3_candidate"]["negative"].append("相对原SR111控制的总体实用收益进入条件未满足。")
    summary=dict(study=spec["study"],status="DONE_WITH_EVIDENCE",target_evaluation_authorized=True,
        plot_selection=dict(P1_split="test",primary_metric="MAPE",near_window="near",far_window="tail"),
        counts=dict(planned_new_fits=108,started_new_fits=108,completed_new_fits=108,
            failed_attempts=sum(row["returncode"]!=0 for row in fit_attempts)
                if all(row["cost_evidence_status"]=="COMPLETE_LOGGED_FIT_UNIT_COVERAGE" for row in costs) else None,
            recorded_failed_process_attempts=sum(row["returncode"]!=0 for row in fit_attempts),
            failed_units_at_closure=0,retained_failed_unit_files=len(list((public/"failures").glob("*.json"))),unfinished_new_fits=0,
            debug_updates=8,successful_updates=sum(r["successful_updates"] for r in fits),
            reused_models=30,target_evaluation_units=90,target_evaluation_completed_units=90,
            development_inner_units=48,unstarted_new_fits=0),
        phases={"P0":dict(status="DONE_WITH_EVIDENCE",evidence="23 raw reconstructions and576 prefix traces"),
                "P1":dict(status="DONE_WITH_EVIDENCE",evidence="28 development fits and30 fixedR2 confirmation fits"),
                "P2":dict(status=p2["status"],evidence=f"{p2['completed_models']}/20 source mechanism diagnostics"),
                "P3":dict(status="DONE_WITH_EVIDENCE",evidence=f"20 development fits and30 {candidate} confirmation fits")},
        risks=risks,comparisons=comparisons,cost=costs,gates=gate_rows,decisions=decisions,
        limitations=["48维属于相同VIQ的确定性重表达，名义参数匹配与标量有效梯度容量需要区分。",
            "结构选择与算子诊断来自四个已暴露source-internal上下文，R4等其余配置的十域三种子效果尚无本轮确认。",
            "P3候选按source-only开发结果从五组选择，无效果门槛控制执行。",
            "十域及三个种子存在历史研发曝光，条件区间不覆盖训练随机性、历史搜索和未知新来源。",
            "加工时间与记录编号未认证真实老化时间或物理循环，当前动力学采用有效记录坐标。",
            "真实SOC、SEI、LLI、LAM和温度全队列校准缺独立观测，物理参数辨识Claim保持待证。",
            "EOL/RUL的物理时间与删失合同仍待认证，本轮完整轨迹误差作为直接预测证据。",
            "上游静态容量阈值phase mask及前100保留记录协议的历史限制继续保留。"],
        source_gate_records=source_gates,
        mechanism_evidence=dict(interventions=mechanism_rows,behavior_gain_associations=association_rows,
                                gradient_repeatability=gradient_rows),
        advantages=["同一冻结队列与合法支持，有限矩阵覆盖普通特征融合、职责路由和动力学对照。",
                    "原始幅值、相对变化与质量mask职责均有明确计算路径和梯度记录。"],
        risks_and_costs=["新增参数化、工况混杂、观测坐标和模型状态可辨识性继续影响归因。",
                        "源门槛未达到的阶段仍执行，结论保持真实方向并保留不利来源。"],
        confidence=dict(engineering="高，须同时满足完整哈希、源预测恢复和独立数组复算验收",prediction="中，条件于已暴露队列和固定已拟合种子",
                        electrochemical_state_identification="低，独立状态标签与真实物理时轴仍缺认证"),
        engineering_recovery=dict(initialization_failure_successful_updates=0,
            archived_registered_initializations=len(restoration["registered_initialization_archives"]),
            successful_fits_restoring_registered_full_state=sum(bool(r["build"].get("registered_full_initialization_restored")) for r in fits),
            reused_selected_models=reuse_certificate["accepted_units"],
            max_source_query_abs_diff=max(r["maximum_encoded_query_difference"] for r in reuse_certificate["records"]),
            source="initialization_amendment_and_real_source_certification_receipts"))
    summary["limitations"].extend([
        "F2/F4/F5采用固定正系数平方根增长族，其累计变化是凹函数。F3增加有界残差，通用时间依赖正速度网络尚待单独验证。",
        "20份历史扩展种子的原执行锁字节未找回，其完整数值合同通过历史锁链、原数据及代码逐项重建。"])
    csv_write(public/"NATIVE_RISKS.csv",risks)
    csv_write(public/"PAIRED_COMPARISONS.csv",comparisons)
    csv_write(public/"SAME_CELL_NEAR_TAIL.csv",same_cells)
    csv_write(public/"DESCRIPTIVE_LEAVE_ONE_DOMAIN.csv",leave_one)
    csv_write(public/"NONMONOTONICITY.csv",dynamics_support)
    csv_write(public/"ANCHOR_AND_CHANGE_ERROR.csv",anchor_components)
    csv_write(output/"PER_CELL_ANCHOR_AND_CHANGE_ERROR.csv",private_anchor_components)
    csv_write(public/"COMPUTE_COST.csv",costs)
    csv_write(public/"LABEL_VISIT_ACCOUNTING.csv",label_visits)
    csv_write(public/"P2_INTERVENTION_EFFECTS.csv",mechanism_rows)
    csv_write(public/"P2_BEHAVIOR_GAIN_ASSOCIATIONS.csv",association_rows)
    csv_write(public/"P2_GRADIENT_REPEATABILITY.csv",gradient_rows)
    data.write(public/"INDEPENDENT_ARRAY_REPLAY.json",dict(status="PASS",archives=len(independent),records=independent))
    data.write(public/"FINAL_SUMMARY.json",summary)
    plotdata=dict(eligibility=[],operators=[],dynamics=_curve_diagnostics(binding,spec),trajectories=private_trajectories)
    eligibility_path=Path(binding["runtime_root"])/"P0_DOMAIN_ELIGIBILITY.csv"
    if eligibility_path.exists():
        with eligibility_path.open(encoding="utf-8-sig",newline="") as stream:
            plotdata["eligibility"]=list(csv.DictReader(stream))
    # Only de-identified aggregate rows are admitted to public operator figures.
    for path in (public/"P2").glob("*.json"):
        value=data.read(path)
        for intervention in value.get("intervention_receipts",[]):
            if intervention["diagnosable_cells"]==0:
                continue
            for quantity in ("kernel_absolute_change","retention_absolute_change","write_absolute_change","readout_absolute_change"):
                change=intervention["paired_mean"][quantity]
                if change is None:
                    continue
                plotdata["operators"].append(dict(arm=value["unit"]["arm"],domain=value["unit"]["context"],
                    split="source_validation",quantity=quantity,unit="learned_operator_units",
                    intervention=intervention["intervention"],delta=change,
                    n_cells=intervention["diagnosable_cells"],out_of_distribution_possible=True))
    data.write(output/"PLOTDATA_PRIVATE.json",plotdata)
    data.write(public/"PLOTDATA_AGGREGATE.json",{k:v for k,v in plotdata.items() if k!="trajectories"})
    from .reporting import generate_reports
    report=generate_reports(summary,plotdata,public/"report",public,output/"private_trajectories")
    from .kernel_figures import render as render_kernels
    kernels=render_kernels(binding,spec,public/"report")
    assert kernels["status"]=="DONE_WITH_EVIDENCE", "REGISTERED_KERNEL_FIGURES_INCOMPLETE"
    with (public/"report/FINAL_RESEARCH_REPORT_ZH.md").open("a",encoding="utf-8") as stream:
        stream.write("\n## 固定source子集的真实局部选择核\n\n")
        for figure in kernels["figures"]:
            stream.write(f"![{figure['context']}]({figure['file']})\n\n")
        stream.write("图中使用固定第100条记录，先在电池内平均合法相位与head，再进行source域内及域等权聚合。每行采用共同颜色尺度，矩阵支持数和signed mean见P2局部核聚合文件。\n")
    from .section_reports import write_reports
    sections=write_reports(summary,p2,public/"report",same_cells)
    data.write(public/"P2_GO_NOGO.json",dict(status="RECORDED_WITHOUT_EXECUTION_CONTROL",
        operator_models_completed=p2["completed_models"],operator_models_failed=p2["failed_models"],
        gradient_diagnostic_failures=p2["gradient_failures"],source_only=True,
        physical_state_identification="BLOCKED_WITH_REASON;no_independent_state_labels_or_certified_physical_aging_axis",
        result_gate_used_to_cancel_P3=False))
    result=dict(status="DONE_WITH_EVIDENCE" if report["status"]=="DONE" else "PENDING_REPORT_VERIFICATION",
                new_fits=108,target_units=90,independent_arrays=len(independent),report=report,sections=sections,
                selected_forward_replay=forward_replay,kernel_figures=kernels)
    data.write(public/"ANALYSIS_COMPLETE.json",result)
    return result
