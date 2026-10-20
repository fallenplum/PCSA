"""New development-only HF/HP/HC fits; old HO is verified and reused.

Importing performs no I/O. All old algorithms/locks remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

import kim_operation_baseline_core as core
import kim_information_features as features
import kim_information_training as training
import run_kim_operation_source_baselines as old

REPO = old.REPO
DEFAULT_PRIVATE = REPO / '.cache/autonomous_research_20261020/kim_information_controls_v1'
DEFAULT_PUBLIC = REPO / 'results/autonomous_research_20261020/kim_information_controls_v1'
PROTOCOL = REPO / 'report/autonomous_research_20261020/kim_information_controls_v1/PROTOCOL.md'
OLD_PRIVATE = REPO / '.cache/autonomous_research_20261020/kim_operation_source_v1/training'
OLD_PUBLIC = REPO / 'results/autonomous_research_20261020/kim_operation_source_v1/training'

sha = old.sha
read_json = old.read_json
new_json = old.new_json
replace_json = old.replace_json
load_inputs = old.load_inputs
load_targets = old.load_targets
safe_product_path = old.safe_product_path
expected_job_tags = old.expected_job_tags
verify_completed = old.verify_completed
_selected_groups_score = old._selected_groups_score


def make_units():
    result = []
    for fold in range(3):
        for information in ('HF', 'HP', 'HC'):
            for family, seed in (('ET', 2024), ('MLP', 42), ('MLP', 3407)):
                result.append(dict(unit=f'U{len(result)+1:03d}', fold=fold,
                                   information=information, family=family, seed=seed,
                                   expected_fits=5 if family == 'ET' else 3))
    assert len(result) == 27 and sum(u['expected_fits'] for u in result) == 99
    return result


def identity():
    names = ('scripts/run_kim_information_controls.py', 'scripts/kim_information_features.py',
             'scripts/kim_information_training.py', 'scripts/orchestrate_kim_information_controls.py',
             'scripts/score_kim_information_controls.py', 'tests/test_kim_information_features.py',
             'tests/test_kim_information_training.py', 'tests/test_kim_information_runner.py',
             'tests/test_kim_information_scorer.py', 'scripts/replay_kim_information_checkpoints.py',
             'tests/test_replay_kim_information_checkpoints.py', 'tests/test_kim_information_controller.py')
    paths = [REPO / name for name in names] + [PROTOCOL]
    return {p.relative_to(REPO).as_posix(): sha(p) for p in paths}


def reused_specs(previous_lock):
    selected = [u for u in previous_lock['units'] if u['information'] == 'H'
                and u['family'] in ('ET', 'MLP')]
    if len(selected) != 9 or Counter(u['family'] for u in selected) != {'ET': 3, 'MLP': 6}:
        raise ValueError('REQUIRE_EXACTLY_NINE_OLD_HO_UNITS')
    return selected


def verified_reuse():
    previous = old.verified_lock(OLD_PRIVATE, OLD_PUBLIC)
    result = []
    for unit in reused_specs(previous):
        receipt = old.verify_completed(unit, OLD_PRIVATE, OLD_PUBLIC)
        result.append(dict(unit_spec=unit, receipt_sha256=sha(OLD_PUBLIC/'units'/f"{unit['unit']}.json"),
                           prediction_sha256=receipt['predictions_sha256']))
    return previous, result


def prepare(private_root, public_root):
    private_root, public_root = Path(private_root).resolve(), Path(public_root).resolve()
    private_root.mkdir(parents=True, exist_ok=True)
    public_root.mkdir(parents=True, exist_ok=True)
    new_json(private_root/'PREPARE_CLAIM.json', dict(single_attempt=True, shared_fits=0))
    try:
        previous, reused = verified_reuse()
        inputs = load_inputs(previous['cases'], Path(previous['product_root']))
        # Common support, not future targets. Missing masks must not be erased silently.
        if not inputs.q_mask.all() or not inputs.di_mask.all():
            raise ValueError('OLD_FULL_INPUT_SUPPORT_DRIFT')
        initializations = {}
        for seed in (42, 3407):
            expected = previous['initializations'][f'MLP_{seed}']
            for information in ('HF', 'HP', 'HC', 'HO'):
                model = features.build_model(seed, information)
                if (core.parameter_count(model) != expected['parameter_count'] or
                    core.state_dict_sha256(model) != expected['complete_initial_state_sha256']):
                    raise ValueError('OLD_COMPLETE_INITIALIZATION_NOT_IDENTICAL')
            initializations[f'MLP_{seed}'] = expected
        lock = dict(schema='KIM_INFORMATION_CONTROLS_LOCK_V1', identity=identity(),
                    old_identity=previous['identity'], old_private_lock_sha256=sha(OLD_PRIVATE/'LOCK.json'),
                    old_public_lock_sha256=sha(OLD_PUBLIC/'EXECUTION_LOCK.json'),
                    old_results_sha256=sha(OLD_PUBLIC/'BASELINE_RESULTS.json'),
                    old_scoring_done_sha256=sha(OLD_PUBLIC/'SCORING_DONE.json'),
                    old_function_freeze_sha256=sha(OLD_PUBLIC/'FUNCTION_PREDICTION_FREEZE.json'),
                    old_prediction_freeze_sha256=sha(OLD_PUBLIC/'PREDICTION_FREEZE.json'),
                    execution_environment=old.execution_environment(),
                    product_root=previous['product_root'], cases=previous['cases'],
                    cases_sha256=previous['cases_sha256'], completion_sha256=previous['completion_sha256'],
                    source_coordinate_contract=previous['source_coordinate_contract'],
                    outer_group_folds=previous['outer_group_folds'], inner_group_folds=previous['inner_group_folds'],
                    initializations=initializations, units=make_units(), reused_ho=reused,
                    shared_fit_budget=99, inner_fit_budget=72, final_fit_budget=27,
                    sklearn_fit_budget=45, neural_training_budget=54, scaler_fit_budget=99,
                    neural_fit_parameters=previous['neural_fit_parameters'],
                    classical_parameters={'ET': previous['classical_parameters']['ET']},
                    real_debug_optimizer_updates=0, target_decodes_during_prepare=0,
                    source_development_labels_previously_exposed=True,
                    synthetic_fixture_optimizer_updates=2, synthetic_fixture_fits=2,
                    synthetic_fixture_scope='one old H and one new HO artificial single-update compatibility check; not formal fits')
        new_json(private_root/'LOCK.json', lock)
        public = {k: v for k, v in lock.items() if k not in
                  ('product_root', 'cases', 'outer_group_folds', 'inner_group_folds')}
        public.update(status='PREPARED_NOT_TRAINED', source_cells=72, source_groups=24,
                      per_outer_held_cells=24, new_final_units=27, reused_final_units=9,
                      private_lock_sha256=sha(private_root/'LOCK.json'))
        new_json(public_root/'EXECUTION_LOCK.json', public)
        return public
    except Exception as exc:
        new_json(private_root/'PREPARE_FAILURE.json', dict(error_class=type(exc).__name__, error=str(exc)))
        raise


def verified_lock(private_root, public_root):
    private_root, public_root = Path(private_root), Path(public_root)
    lock, public = read_json(private_root/'LOCK.json'), read_json(public_root/'EXECUTION_LOCK.json')
    previous, reused = verified_reuse()
    if (public.get('private_lock_sha256') != sha(private_root/'LOCK.json') or
        lock.get('identity') != identity() or lock.get('units') != make_units() or
        lock.get('old_private_lock_sha256') != sha(OLD_PRIVATE/'LOCK.json') or
        lock.get('old_public_lock_sha256') != sha(OLD_PUBLIC/'EXECUTION_LOCK.json') or
        lock.get('old_results_sha256') != sha(OLD_PUBLIC/'BASELINE_RESULTS.json') or
        lock.get('old_scoring_done_sha256') != sha(OLD_PUBLIC/'SCORING_DONE.json') or
        lock.get('old_function_freeze_sha256') != sha(OLD_PUBLIC/'FUNCTION_PREDICTION_FREEZE.json') or
        lock.get('old_prediction_freeze_sha256') != sha(OLD_PUBLIC/'PREDICTION_FREEZE.json') or
        lock.get('reused_ho') != reused or lock.get('cases') != previous['cases'] or
        lock.get('inner_group_folds') != previous['inner_group_folds']):
        raise ValueError('INFORMATION_CONTROL_EXECUTION_IDENTITY_DRIFT')
    environment = old.execution_environment()
    if any(lock['execution_environment'][k] != environment[k] for k in ('python','torch','numpy','sklearn')):
        raise ValueError('SOFTWARE_VERSION_DRIFT')
    return lock


def run_unit(unit_id: str, private_root: Path, public_root: Path, *, published_lock_sha256: str) -> dict[str, Any]:
    private_root, public_root = Path(private_root).resolve(), Path(public_root).resolve()
    if published_lock_sha256 != sha(public_root / "EXECUTION_LOCK.json"):
        raise ValueError("EXPLICIT_PUBLISHED_EXECUTION_LOCK_SHA_REQUIRED")
    lock = verified_lock(private_root, public_root)
    registered = [u for u in lock["units"] if u["unit"] == unit_id]
    if len(registered) != 1:
        raise ValueError("UNREGISTERED_UNIT")
    unit = registered[0]
    directory = private_root / "units" / unit_id
    if (directory / "DONE.json").exists():
        receipt = verify_completed(unit, private_root, public_root)
        return {"status": "VERIFIED_COMPLETION_SKIPPED", "receipt": receipt, "new_fit_attempts": 0}
    directory.mkdir(parents=True, exist_ok=True)
    new_json(directory / "CLAIM.json", {"unit_spec": unit, "private_lock_sha256": sha(private_root / "LOCK.json"),
                                         "automatic_retry": False})
    ledger, stage = [], "ROLE_PARTITION"
    try:
        product_root = Path(lock["product_root"])
        fitting = [c for c in lock["cases"] if c["fold"] != unit["fold"]]
        held = [c for c in lock["cases"] if c["fold"] == unit["fold"]]
        allowed_ids = {c["uid"] for c in fitting}
        if len(fitting) != 48 or len(held) != 24 or allowed_ids.intersection(c["uid"] for c in held):
            raise ValueError("OUTER_SPLIT_IDENTITY_OR_SUPPORT")
        stage = "FITTING_ROLE_TARGET_DECODE"
        y, mask = load_targets(fitting, product_root, allowed_ids=allowed_ids)
        all_inputs = load_inputs(fitting, product_root)
        held_inputs = load_inputs(held, product_root)
        inner = lock["inner_group_folds"][str(unit["fold"])]

        def fit_one(tag: str, train_indices: list[int], prediction_indices: list[int] | None,
                    *, candidate=None, inner_selection=False, fixed_epochs=None):
            nonlocal stage
            stage = "FIT_" + tag
            train_cases = [fitting[i] for i in train_indices]
            kwargs = dict(family=unit["family"], information=unit["information"], seed=unit["seed"],
                          candidate=candidate, train_inputs=all_inputs.subset(train_indices),
                          train_target=y[train_indices], train_mask=mask[train_indices],
                          train_groups=[c["group"] for c in train_cases], train_ids=[c["uid"] for c in train_cases],
                          predict_inputs=held_inputs if prediction_indices is None else all_inputs.subset(prediction_indices),
                          directory=directory / "fits" / tag)
            if inner_selection:
                kwargs.update(validation_inputs=all_inputs.subset(prediction_indices),
                              validation_target=y[prediction_indices], validation_mask=mask[prediction_indices],
                              validation_groups=[fitting[i]["group"] for i in prediction_indices])
            if fixed_epochs is not None:
                kwargs["fixed_epochs"] = fixed_epochs
            ledger.append(dict(job=tag, status="ATTEMPT_STARTED", fitting_cells=len(train_cases),
                               prediction_cells=24 if prediction_indices is None else len(prediction_indices)))
            replace_json(directory / "FIT_LEDGER.json", ledger)
            result, prediction = training.fit_job(**kwargs)
            if result.get("shared_predictor_fit_attempts") != 1 or result.get("completed_shared_predictor_fits") != 1:
                raise ValueError("FIT_JOB_ACCOUNTING_MISMATCH")
            if result.get("scaler_fits") != 1:
                raise ValueError("ONE_SCALER_FIT_PER_JOB_REQUIRED")
            if result.get("exact_checkpoint_replay") is not True:
                raise ValueError("FIT_JOB_REPLAY_REQUIRED")
            if unit["family"] in ("MLP", "GRU"):
                expected = lock["initializations"][f"{unit['family']}_{unit['seed']}"]
                if (result.get("parameter_count") != expected["parameter_count"]
                        or result.get("initial_state_sha256") != expected["complete_initial_state_sha256"]):
                    raise ValueError("COMPLETE_NEURAL_INITIALIZATION_DRIFT")
            ledger[-1].update(status="COMPLETE", result=result,
                              fit_done_sha256=sha(directory / "fits" / tag / "FIT_DONE.json"))
            replace_json(directory / "FIT_LEDGER.json", ledger)
            return result, np.asarray(prediction, dtype=np.float64)

        splits = []
        for inner_fold in range(2):
            ti = [i for i, c in enumerate(fitting) if inner[c["group"]] != inner_fold]
            vi = [i for i, c in enumerate(fitting) if inner[c["group"]] == inner_fold]
            if len(ti) != 24 or len(vi) != 24:
                raise ValueError("FIXED_INNER_SPLIT_NOT_24_AND_24")
            splits.append((ti, vi))
        if unit["family"] in ("RIDGE", "ET"):
            candidates = [0.01, 1.0, 100.0] if unit["family"] == "RIDGE" else [3, 10]
            scores = []
            for ci, candidate in enumerate(candidates):
                by_group = {}
                for inf, (ti, vi) in enumerate(splits):
                    _, prediction = fit_one(f"C{ci}_I{inf}", ti, vi, candidate=candidate)
                    groups = _selected_groups_score(prediction, y[vi], mask[vi], [fitting[i] for i in vi])
                    if set(by_group).intersection(groups):
                        raise ValueError("INNER_GROUP_REPEATED")
                    by_group.update(groups)
                if len(by_group) != 16:
                    raise ValueError("INNER_GROUP_COUNT_DRIFT")
                scores.append(float(np.mean(list(by_group.values()))))
            best = min(range(len(candidates)), key=lambda i: (scores[i], i))
            selection = dict(candidate=candidates[best], candidate_group_mae_Ah=scores,
                             tie_break="registered_candidate_order", selected_epochs=None)
            final_result, prediction = fit_one("FINAL", list(range(48)), None, candidate=candidates[best])
        else:
            epochs = []
            inner_mae = []
            for inf, (ti, vi) in enumerate(splits):
                result, _ = fit_one(f"I{inf}", ti, vi, inner_selection=True)
                epoch = result.get("best_epoch")
                if type(epoch) is not int or not 1 <= epoch <= 300:
                    raise ValueError("INVALID_INNER_SELECTED_EPOCH")
                epochs.append(epoch)
                history = read_json(directory / "fits" / f"I{inf}" / "HISTORY.json")
                selected = [row for row in history if row.get("epoch") == epoch]
                if len(selected) != 1 or not np.isfinite(selected[0].get("source_validation_mae_Ah", np.nan)):
                    raise ValueError("SELECTED_INNER_VALIDATION_HISTORY_REQUIRED")
                inner_mae.append(float(selected[0]["source_validation_mae_Ah"]))
            fixed_epochs = math.ceil(sum(epochs) / 2)
            selection = dict(candidate=None, inner_best_epochs=epochs, selected_epochs=fixed_epochs,
                             inner_source_validation_mae_Ah=inner_mae,
                             selection_rule="ceil_mean_of_two_inner_best_epochs")
            final_result, prediction = fit_one("FINAL", list(range(48)), None, fixed_epochs=fixed_epochs)
        stage = "FINAL_PREDICTION_FREEZE"
        if prediction.shape != (24, 20) or not np.isfinite(prediction).all():
            raise ValueError("FINAL_GRID_SHAPE_OR_NONFINITE")
        if ([j["job"] for j in ledger] != expected_job_tags(unit["family"])
                or len(ledger) != unit["expected_fits"] or any(j["status"] != "COMPLETE" for j in ledger)):
            raise ValueError("UNIT_SHARED_FIT_BUDGET_MISMATCH")
        new_json(directory / "SELECTION.json", selection)
        new_json(directory / "HELDOUT_CASES.json", [{k: c[k] for k in
                  ("uid", "group", "first_category", "fold", "rep", "order")} for c in held])
        np.savez_compressed(directory / "PREDICTIONS.npz", prediction_Ah=prediction)
        artifacts = {str(p.relative_to(directory)).replace("\\", "/"): sha(p)
                     for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "DONE.json"}
        done = dict(status="COMPLETE", unit_spec=unit, private_lock_sha256=sha(private_root / "LOCK.json"),
                    completed_shared_fits=len(ledger), attempted_shared_fits=len(ledger),
                    scaler_fits=sum(j["result"].get("scaler_fits", 0) for j in ledger),
                    optimizer_updates=sum(j["result"].get("optimizer_updates", 0) for j in ledger),
                    completed_epochs=sum(j["result"].get("completed_epochs", 0) for j in ledger),
                    final_model_parameter_count=final_result.get("parameter_count"),
                    initial_state_sha256=final_result.get("initial_state_sha256"),
                    heldout_target_decodes=0, prediction_cells=24, prediction_slots=20,
                    artifacts=artifacts)
        new_json(directory / "DONE.json", done)
        receipt = {k: done[k] for k in ("status", "completed_shared_fits", "attempted_shared_fits", "scaler_fits",
                    "optimizer_updates", "completed_epochs", "final_model_parameter_count", "initial_state_sha256",
                    "heldout_target_decodes", "prediction_cells", "prediction_slots")}
        receipt.update(unit_spec=unit, selected_candidate=selection["candidate"],
                       selected_epochs=selection["selected_epochs"],
                       selected_source_validation_mae_Ah=(scores[best] if unit["family"] in ("RIDGE", "ET")
                                                         else float(np.mean(inner_mae))),
                       private_done_sha256=sha(directory / "DONE.json"),
                       predictions_sha256=sha(directory / "PREDICTIONS.npz"),
                       private_lock_sha256=done["private_lock_sha256"])
        new_json(public_root / "units" / f"{unit_id}.json", receipt)
        return receipt
    except Exception as exc:
        failure = {"status": "HALT_NO_AUTOMATIC_RETRY", "stage": stage,
                   "error_class": type(exc).__name__, "error": str(exc),
                   "attempted_fit_jobs": len(ledger), "completed_fit_jobs": sum(j["status"] == "COMPLETE" for j in ledger)}
        new_json(directory / "FAILURE.json", failure)
        new_json(public_root / "failures" / f"{unit_id}.json", {k: failure[k] for k in
                  ("status", "stage", "error_class", "attempted_fit_jobs", "completed_fit_jobs")})
        raise


def verify_complete(private_root, public_root):
    private_root, public_root = Path(private_root), Path(public_root)
    lock = verified_lock(private_root, public_root)
    receipts = [verify_completed(u, private_root, public_root) for u in lock['units']]
    if sum(r['completed_shared_fits'] for r in receipts) != 99:
        raise ValueError('REGISTERED_99_FIT_BUDGET_MISMATCH')
    result = dict(schema='KIM_INFORMATION_PREDICTION_FREEZE_V1',
                  status='ALL_27_NEW_AND_9_REUSED_GRIDS_FROZEN_NOT_SCORED',
                  completed_shared_fits=99, completed_final_units=27, reused_final_units=9,
                  heldout_target_decodes_for_scoring=0, outer_test_evaluations=0,
                  development_labels_previously_exposed=True,
                  private_lock_sha256=sha(private_root/'LOCK.json'),
                  public_execution_lock_sha256=sha(public_root/'EXECUTION_LOCK.json'),
                  unit_receipt_sha256={u['unit']: sha(public_root/'units'/f"{u['unit']}.json") for u in lock['units']},
                  grid_sha256={u['unit']: r['predictions_sha256'] for u,r in zip(lock['units'],receipts)},
                  reused_ho=lock['reused_ho'])
    path = public_root/'PREDICTION_FREEZE.json'
    if path.exists():
        if read_json(path) != result:
            raise ValueError('EXISTING_FREEZE_DRIFT')
    else:
        new_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare', action='store_true')
    modes.add_argument('--run-unit')
    modes.add_argument('--verify-complete', action='store_true')
    modes.add_argument('--plan-only', action='store_true')
    parser.add_argument('--private-root', type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument('--public-root', type=Path, default=DEFAULT_PUBLIC)
    parser.add_argument('--published-lock-sha256')
    args = parser.parse_args()
    if args.plan_only:
        result = dict(units=make_units(), new_formal_fit_budget=99, reused_ho_fits=0)
    elif args.prepare:
        result = prepare(args.private_root, args.public_root)
    elif args.verify_complete:
        result = verify_complete(args.private_root, args.public_root)
    else:
        result = run_unit(args.run_unit, args.private_root, args.public_root,
                          published_lock_sha256=args.published_lock_sha256)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
