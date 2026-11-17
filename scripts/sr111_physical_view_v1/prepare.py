"""Authenticate fresh untrained initializers and seal the finite experiment."""
from pathlib import Path
import hashlib
import platform

import numpy as np
import torch

from . import common as c
from .model import build
from scripts.common_flow_state_encoder_factorial.model import build as original_build
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo.model import parameter_hash


def initialize():
    torch.set_num_threads(2)
    result = dict(status='AUTHENTICATED_FRESH_UNTRAINED_PM16_AND_SIX_MATCHED_ARMS',
        selected_weights_used=False, base_archives={}, initializations={}, first_batches={})
    root = c.PRIVATE / 'initializations'
    root.mkdir(parents=True, exist_ok=True)
    for seed in c.SEEDS:
        model, metadata = original_build('PM16', seed, require_canonical=False)
        assert sum(p.numel() for p in model.parameters()) == 100525
        state_hash = parameter_hash(model)
        path = root / f'PM16_seed{seed}.pt'
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            assert saved['untrained'] and saved['seed'] == seed
            model.load_state_dict(saved['model'], strict=True)
            assert parameter_hash(model) == state_hash
        else:
            temporary = path.with_name(path.name + '.tmp')
            torch.save(dict(model=model.state_dict(), untrained=True, seed=seed,
                            arm='PM16', initial_state_sha256=state_hash), temporary)
            temporary.replace(path)
        result['base_archives'][str(seed)] = dict(filename=path.name, sha256=c.sha(path),
            initial_state_sha256=state_hash, parameters=100525)
        for arm in c.ARMS:
            candidate, entry = build(arm, seed, base_state=model.state_dict())
            assert entry['original_PM16_initial_state_sha256'] == state_hash
            result['initializations'][arm + '/' + str(seed)] = entry
    registered = c.bindings()
    for seed in c.SEEDS:
        for fold in c.FOLDS:
            names = registered['folds'][fold]['source_train_ids']
            order = fair.epoch_order(len(names), seed, 1)
            result['first_batches'][fold + '/' + str(seed)] = [
                hashlib.sha256('\n'.join(names[index] for index in order[start:start + 32]).encode()).hexdigest()
                for start in range(0, min(5 * 32, len(names)), 32)]
    result['environment'] = dict(python=platform.python_version(), torch=torch.__version__,
        numpy=np.__version__, os=platform.system(), initializer_device='cpu', dtype='FP32')
    c.write(c.REPORT / 'INITIALIZER_AUTHENTICATION.json', result)
    return result


def freeze():
    p0 = c.read(c.REPORT / 'P0_SOURCE_SUPPORT.json')
    assert p0['status'] == 'P0_SOURCE_SUPPORT_PASS'
    assert c.read(c.REPORT / 'MODEL_ACCEPTANCE.json')['status'] == 'PASS'
    assert c.read(c.REPORT / 'LOSS_REDUCTION_ACCEPTANCE.json')['status'] == 'PASS'
    assert c.read(c.REPORT / 'SOURCE_TRAINING_OBJECTIVE_ACCEPTANCE.json')['status'] == 'PASS'
    assert c.read(c.REPORT / 'SOURCE_DATA_CERTIFICATION.json')['status'] == 'ALL_EIGHT_SOURCE_ROLE_PACKS_AUTHENTICATED'
    initial = initialize()
    units = c.units()
    assert len(units) == 72 and len({unit['name'] for unit in units}) == 72
    c.write(c.CONFIG / 'UNITS.json', units)
    specification = c.read(c.CONFIG / 'SPEC.json')
    specification.update(status='FORMAL_EXECUTION_LOCKED', units=units,
        initializations='INITIALIZER_AUTHENTICATION.json',
        evaluation=dict(primary_arm='R_D', seed_aggregation='mean_cell_risk_not_prediction_ensemble',
            outer_aggregation='four_fixed_domains_equal_weight',
            primary_metric='native_cell_MAPE_then_domain_then_seed_then_domain_macro',
            target_labels_available_only_after_all_72_source_selections_sealed=True,
            uncertainty='seed_standard_deviation_only_no_confidence_interval',
            next_stage_entry=dict(vs_O_relative=.02, vs_O_D_relative=.01, vs_F_D_relative=.01,
                vs_R_relative=.01, improved_domains_minimum=3, all_seed_macro_improves=True,
                domain_degradation_maximum='max(0.25_MAPE_pp,0.05*O_domain_MAPE)',
                source_standardized_diag_vs_zero_and_OLS_relative=.05)))
    c.write(c.CONFIG / 'SPEC.json', specification)
    historical = c.read(c.REPORT / 'HISTORICAL_SOURCE_AUTHENTICATION.json')
    code = {row['path']: row['sha256'] for row in historical['files']}
    code.update({path.relative_to(c.ROOT).as_posix(): c.sha(path)
                 for path in (c.ROOT / 'scripts/sr111_physical_view_v1').glob('*.py')})
    paths = [c.CONFIG / 'SPEC.json', c.CONFIG / 'UNITS.json',
        c.REPORT / 'INITIALIZER_AUTHENTICATION.json', c.REPORT / 'P0_INPUT_LOCK.json',
        c.REPORT / 'P0_SOURCE_SUPPORT.json', c.REPORT / 'MODEL_ACCEPTANCE.json',
        c.REPORT / 'LOSS_REDUCTION_ACCEPTANCE.json', c.REPORT / 'SOURCE_TRAINING_OBJECTIVE_ACCEPTANCE.json',
        c.REPORT / 'SOURCE_DATA_CERTIFICATION.json']
    paths.extend((c.PRIVATE / 'data').glob('*/*.npz'))
    paths.extend((c.PRIVATE / 'data').glob('*/*.json'))
    paths.extend((c.PRIVATE / 'scalers').glob('*/*.json'))
    paths.extend((c.PRIVATE / 'initializations').glob('*.pt'))
    lock = dict(status='LOCKED_BEFORE_FORMAL_OPTIMIZER_UPDATES', new_fits=72,
        max_new_successful_updates=288000, units=units, primary_arm='R_D',
        base_commit=c.BASE_COMMIT, branch=c.BRANCH,
        code_sha256=code, artifact_sha256={path.relative_to(c.ROOT).as_posix(): c.sha(path) for path in paths},
        binding_identity_sha256=c.binding_identity(),
        initializations=initial['initializations'],
        formal_optimizer_updates_before_freeze=0, target_SOH_label_array_decodes_before_freeze=0,
        scope='provided_record100;historically_exposed_domains;fixed_legal_label_support')
    path = c.REPORT / 'EXPERIMENT_LOCK.json'
    if path.exists():
        assert c.read(path) == lock, 'EXISTING_FORMAL_LOCK_MUST_NOT_BE_REPLACED'
    else:
        c.write(path, lock)
    c.verify_lock()
    print('ALL_72_FORMAL_UNITS_LOCKED', flush=True)
    return lock


if __name__ == '__main__':
    freeze()
