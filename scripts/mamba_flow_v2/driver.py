"""Finite GRU-B and true-SSM experiments; source-validation-only P3 entry."""
from __future__ import annotations
from pathlib import Path
import time
import traceback
import torch
from . import common as c, data, train, readout, decision
from .model import build
from .publication import publish

TRAINING = {'max_successful_updates': 800, 'max_attempts': 1000, 'eval_every': 25,
            'minimum_updates': 200, 'patience': 6, 'batch_size': 32, 'evaluation_batch_size': 32,
            'lr': .0003, 'weight_decay': .0001, 'clip_norm': 1.,
            'loss': 'original_masked_query_MSE_encoded_V1.1',
            'precision': 'CUDA_BF16_training_scan_flow_FP32_FP32_evaluation',
            'effective_total': 12800, 'physical_total_including_recovery': 13200,
            'per_phase_effective_total': 6400, 'per_phase_physical_total': 6600,
            'numerical_backend_policy': {'cuda_matmul_allow_tf32': False, 'cudnn_allow_tf32': False,
                                         'float32_matmul_precision': 'highest'}}
READOUT_ARMS = {
    'P1': ('HierGRU_Direct_B', 'HierGRU_Flow_B', 'HierMamba_Direct_B', 'HierMamba_Flow_B',
           'HierMamba_Direct_A', 'HierMamba_Flow_A'),
    'P2': ('Mamba_SSMCarry_A', 'Mamba_SSMBypass_A', 'HierMamba_Flow_A', 'HierGRU_Flow_A'),
    'P3': ('Mamba_SSMCarry_A', 'Mamba_SSMBypass_A', 'HierMamba_Flow_A')}
BASELINES = {'P1': ('Ridge_RAW_A', 'Ridge_S_A', 'Ridge_RAW_B', 'Ridge_S_B'),
             'P2': ('Ridge_RAW_A', 'Ridge_S_A'), 'P3': ('Ridge_RAW_A', 'Ridge_S_A')}
DOCS = ('BASELINE_AND_PROVENANCE.json', 'P0_PROBE_LOCK.json', 'SOURCE_SUPPORT_VS_FAILURE.md',
        'FLOW_STATE_ROLE.md', 'METHOD_AND_PRIOR_ART.md', 'SSM_MECHANISM_AND_LAYER_MAP.md')
ACCEPTANCE = ('P0_EVIDENCE.json', 'SOURCE_TRAIN_INTERFACE_CHECK.json', 'MODEL_ACCEPTANCE_AND_PROFILE.json', 'SYNTHETIC_TESTS.json')


def frozen_paths():
    paths = list((c.ROOT / 'scripts/mamba_flow_v2').glob('*.py'))
    paths += list((c.ROOT / 'src/models/mamba_flow_v2').glob('*.py'))
    paths += list((c.ROOT / 'tests').glob('test_mamba_flow_v2*.py'))
    paths += [c.ROOT / 'scripts/run_mamba_flow_v2.py']
    paths += [c.ROOT / rel for rel in c.read(c.V1_LOCK)['code_sha256']]
    return sorted(set(paths))


def unit(split, arm, seed, phase):
    metadata_dim = 3 if phase == 'P3' else 2
    net, identity = build(arm, seed, 'cpu', metadata_dim=metadata_dim)
    del net
    return dict(identity, unit_id=f'{split}__{arm}__seed{seed}', split=split, arm=arm, model=arm,
                source='MATR' if phase == 'P3' else 'ISU_ILCC', budget=arm.rsplit('_', 1)[-1],
                seed=seed, phase=phase, stage=phase, metadata_dim=metadata_dim)


def prepare():
    train.configure_numerics()
    if c.LOCK.exists():
        lock = c.read(c.LOCK)
        for path, digest in lock['code_sha256'].items():
            c.require(c.sha(c.ROOT / path) == digest, 'FROZEN_SOURCE_CHANGED_' + path)
        c.require(c.sha(c.CONFIG) == lock['config_sha256'], 'FROZEN_CONFIG_CHANGED')
        c.require(c.sha(c.PRIVATE / 'DATA_MANIFEST.json') == lock['data_manifest_sha256'], 'FROZEN_DATA_REFERENCE_CHANGED')
        for name, digest in lock['pretraining_document_sha256'].items():
            c.require(c.sha(c.REPORT / name) == digest, 'PRETRAINING_DOCUMENT_CHANGED_' + name)
        for name, digest in lock['acceptance_sha256'].items():
            c.require(c.sha(c.PUBLIC / name) == digest, 'ACCEPTANCE_CHANGED_' + name)
        c.require(c.sha(c.PUBLIC / 'P0_DELIVERY_MANIFEST.json') == lock['P0_delivery_manifest_sha256'], 'P0_DELIVERY_MANIFEST_CHANGED')
        for name, digest in lock['P0_artifact_sha256'].items():
            c.require(c.sha(c.ROOT / name) == digest, 'P0_ARTIFACT_CHANGED_' + name)
        data.prepare()  # also compare dynamic old lineage with the frozen reference manifest
        return lock
    data.prepare()
    c.require(torch.cuda.is_available(), 'REGISTERED_CUDA_BACKEND_NOT_AVAILABLE')
    for name in DOCS:
        c.require((c.REPORT / name).exists(), 'REQUIRED_PRETRAINING_DOCUMENT_MISSING_' + name)
    for name in ACCEPTANCE:
        value = c.read(c.PUBLIC / name)
        c.require(value.get('status') in ('PASS', 'COMPLETE'), 'ACCEPTANCE_NOT_COMPLETE_' + name)
    units = [unit(s, a, k, phase) for phase, arms in (('P1', c.P1_ARMS), ('P2', c.P2_ARMS))
             for s in c.SPLITS for a in arms for k in c.SEEDS]
    p3 = [unit(s, a, k, 'P3') for s in ('MG1', 'MG2') for a in c.P2_ARMS for k in c.SEEDS]
    for values in (units[:8], units[8:], p3):
        for split in {u['split'] for u in values}:
            for seed in c.SEEDS:
                at = [u for u in values if u['split'] == split and u['seed'] == seed]
                for key in ('initial_state_sha256', 'encoder_initial_sha256', 'head_initial_sha256', 'registered_parameters'):
                    c.require(len({u[key] for u in at}) == 1, 'MATCHED_ARMS_INITIALIZATION_MISMATCH_' + key)
    config = {'base_commit': c.BASE, 'branch': c.BRANCH, 'units': units, 'p3_unit_templates': p3,
              'training': TRAINING, 'seeds': list(c.SEEDS), 'readout_arms': READOUT_ARMS, 'readout_baselines': BASELINES,
              'maximum_new_neural_fits': 24, 'new_Ridge_fits': 0,
              'real_data_debug_optimizer_updates': 0, 'new_full_model_synthetic_optimizer_updates': 0,
              'P3_entry': 'task_section5_source_validation_only_Carry_vs_Bypass_AND_old_pooled_Flow_each_G_full_positive_near_worsening_le_5pct',
              'P3_gate_seed_aggregation': 'paired seed risks averaged within G; per-seed risks retained',
              'P3_entry_not_test_routed': True, 'all_new_test_scoring_after_P1_P2_and_approved_P3_selections_sealed': True,
              'development_resource_rule_section6': {'relative_gain_min': .02, 'absolute_gain_min': .0005,
                  'both_split_and_seed_overall_positive': True, 'improved_protocol_group_fraction_min': .60,
                  'near_worsening_max': .05, 'CI_is_gate': False},
              'strongest_reference_rule': 'minimum full risk in preregistered same-budget comparator family; benchmark comparison only, never training selection',
              'resource_vs_P3_entry': 'section6 resource gate is reported separately; section5 source-validation entry controls P3',
              'bootstrap': {'resamples': 2000, 'seed': 20261029, 'unit': 'protocol_group_within_G', 'average_paired_seeds_first': True},
              'P2_rank': 1, 'P2_added_driver_parameters': 19240,
              'P2_state_shape': [8, 16, 16], 'P2_future_observable_dimension': 128, 'P2_future_exponential_modes_max': 8,
              'P2_spectrum_scale_not_physically_identifiable': True, 'missing_recurrence_update_semantics_changed': False,
              'dense_SSD_complexity': 'O(L^2)_not_official_fused_efficiency',
              'old_query_grid_failure_preserved': True, 'outer_evaluation_authorized': False,
              'historical_development_exposure_retained': True, 'stop_after_finite_matrix': True}
    c.write(c.CONFIG, config)
    lock = dict(config, status='FROZEN_BEFORE_NEW_NEURAL_TRAINING', device='cuda',
                config_sha256=c.sha(c.CONFIG), data_manifest_sha256=c.sha(c.PRIVATE / 'DATA_MANIFEST.json'),
                code_sha256={p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in frozen_paths()},
                pretraining_document_sha256={name: c.sha(c.REPORT / name) for name in DOCS},
                acceptance_sha256={name: c.sha(c.PUBLIC / name) for name in ACCEPTANCE},
                P0_delivery_manifest_sha256=c.sha(c.PUBLIC / 'P0_DELIVERY_MANIFEST.json'),
                P0_artifact_sha256=c.read(c.PUBLIC / 'P0_DELIVERY_MANIFEST.json')['files'],
                task_sha256=c.sha(c.ROOT.parent / 'CODEX_TASK_PCSA_MAMBA_FLOW_MECHANISM_NEXT_20261029.md'),
                frozen_time_unix=time.time())
    c.write(c.LOCK, lock, exclusive=True)
    return lock


def public_receipt(receipt):
    out = {k: v for k, v in receipt.items() if k not in ('validation', 'source_validation')}
    for key in ('validation', 'source_validation'):
        if isinstance(receipt.get(key), dict):
            out[key] = {w: {k: v for k, v in values.items() if not isinstance(v, (dict, list))}
                        for w, values in receipt[key].items()}
    c.public_guard(out)
    return out


def fit_phase(lock, units, phase):
    seal_path = c.PUBLIC / (phase + '_SELECTION_COMPLETE.json')
    ledger_path = c.PRIVATE / (phase + '_TRAINING_RECEIPTS.json')
    if seal_path.exists():
        seal = c.read(seal_path)
        receipts = c.read(ledger_path)
        c.require(seal['lock_sha256'] == c.sha(c.LOCK)
                  and seal['training_receipts_sha256'] == c.sha(ledger_path), 'SEALED_TRAINING_LEDGER_CHANGED')
        c.require({r['unit_id'] for r in receipts} == {u['unit_id'] for u in units}
                  and len(receipts) == len(units), 'SEALED_TRAINING_ROSTER_CHANGED')
        c.require(seal['readout_units'] == phase_selection_rows(receipts, phase), 'SEALED_SELECTION_CHANGED')
        for r in receipts:
            if r['status'] == 'COMPLETE':
                directory = c.PRIVATE / 'runs' / r['unit_id']
                c.require(all(c.sha(directory / n) == h for n, h in r['private_artifact_sha256'].items()), 'SEALED_TRAINING_ARTIFACT_CHANGED')
        return receipts
    previous = {r['unit_id']: r for r in c.read(ledger_path)} if ledger_path.exists() else {}
    budget = train.UpdateBudget(c.PRIVATE / ('optimizer_updates_' + phase + '.jsonl'), c.sha(c.LOCK), [u['unit_id'] for u in units])
    receipts = []
    for u in units:
        try:
            if u['unit_id'] in previous and previous[u['unit_id']]['status'] != 'COMPLETE':
                receipt = previous[u['unit_id']]  # preserve terminal negative/failed units, never rescue-fit
            else:
                receipt = train.fit(u, lock, resume=True, budget=budget)
        except Exception as error:
            c.write(c.PRIVATE / 'failures' / (u['unit_id'] + '.json'), {'error': str(error), 'traceback': traceback.format_exc()})
            counts = budget.unit_counts(u['unit_id'])
            receipt = {**{k: u[k] for k in ('unit_id', 'split', 'arm', 'model', 'source', 'budget', 'seed', 'phase')},
                       'status': 'FAILED', 'error_type': type(error).__name__, 'lock_sha256': c.sha(c.LOCK),
                       'physical_step_attempts': counts['attempted'], 'physical_charged_updates': counts['charged_updates'],
                       'physical_successful_updates': counts['successful'], 'physical_amp_skips': counts['amp_skipped'],
                       'physical_uncertain_or_abandoned_updates': counts['uncertain_or_abandoned']}
        receipt = dict(receipt, phase=phase, budget=u['budget'], model=u['model'], source=u['source'])
        receipts.append(receipt)
        c.write(c.PRIVATE / (phase + '_TRAINING_RECEIPTS.json'), receipts)
        public = [public_receipt(r) for r in receipts]
        c.write(c.PUBLIC / (phase + '_TRAINING_LEDGER.json'), {'registered': 8, 'units': public,
                'complete': sum(r['status'] == 'COMPLETE' for r in receipts),
                'failed': sum(r['status'] != 'COMPLETE' for r in receipts), 'not_started': 8 - len(receipts)})
        readout.csv_write(c.PUBLIC / (phase + '_TRAINING_LEDGER.csv'), [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in public])
        publish('save ' + phase + ' ' + u['unit_id'])
        print('NEURAL_UNIT', phase, len(receipts), '/ 8', u['unit_id'], receipt['status'], flush=True)
    return receipts


def old_specs(phase):
    source_phase = 'MATR' if phase == 'P3' else 'ISU'
    manifest = c.read(c.V1_PRIVATE / (source_phase + '_TEST_ARCHIVE_MANIFEST.json'))
    wanted = set(READOUT_ARMS[phase]) | set(BASELINES[phase])
    new_arms = set(c.P1_ARMS if phase == 'P1' else c.P2_ARMS)
    specs = []
    for value in manifest:
        if value['model'] not in wanted or value['model'] in new_arms:
            continue
        c.require(value.get('status') != 'READOUT_FAILED' and c.sha(value['path']) == value['sha256'], 'FROZEN_REFERENCE_ARCHIVE_CHANGED')
        specs.append(dict(value, status='REUSED'))
    return specs


def phase_selection_rows(receipts, phase):
    rows = [{k: r.get(k) for k in ('source', 'split', 'model', 'seed', 'budget', 'status', 'unit_id',
                                   'selected_checkpoint_sha256', 'selected_state_sha256', 'best_step')} for r in receipts]
    rows.extend({**{k: s.get(k) for k in ('source', 'split', 'model', 'seed', 'budget', 'status')},
                 'frozen_reference_archive_sha256': s['sha256']} for s in old_specs(phase))
    return rows


def seal_phase(receipts, phase):
    path = c.PUBLIC / (phase + '_SELECTION_COMPLETE.json')
    rows = phase_selection_rows(receipts, phase)
    splits = ('MG1', 'MG2') if phase == 'P3' else c.SPLITS
    expected = {(s, a, k) for s in splits for a in READOUT_ARMS[phase] for k in c.SEEDS}
    expected |= {(s, a, None) for s in splits for a in BASELINES[phase]}
    actual = [(r['split'], r['model'], r.get('seed')) for r in rows]
    c.require(len(receipts) == 8 and len(actual) == len(set(actual)) and set(actual) == expected, 'EXACT_SELECTION_ROSTER_REQUIRED')
    value = {'status': 'COMPLETE', 'phase': phase, 'lock_sha256': c.sha(c.LOCK), 'readout_units': rows,
             'training_receipts_sha256': c.sha(c.PRIVATE / (phase + '_TRAINING_RECEIPTS.json')),
             'source_validation_only': True, 'all_registered_selections_terminal': True,
             'new_test_scoring_before_all_source_selections': False, 'cross_split_source_exposure_disclosed': True}
    if path.exists():
        c.require(c.read(path) == value, 'SEALED_SELECTION_CHANGED')
    else:
        c.write(path, value, exclusive=True)
        publish('seal ' + phase + ' source selections')
    return path


def source_val_gate(lock, receipts):
    path = c.PUBLIC / 'P3_GATE.json'
    if path.exists():
        gate = c.read(path)
        c.require(gate['lock_sha256'] == c.sha(c.LOCK), 'P3_GATE_PARENT_CHANGED')
        c.require(gate['P2_selection_sha256'] == c.sha(c.PUBLIC / 'P2_SELECTION_COMPLETE.json'), 'P3_GATE_SOURCE_SELECTION_CHANGED')
        expected_inputs = {(r['split'], r['model'], r['seed']) for r in receipts if r['status'] == 'COMPLETE'}
        expected_inputs |= {(s, 'HierMamba_Flow_A', k) for s in c.SPLITS for k in c.SEEDS}
        actual_inputs = [(v['split'], v['model'], v['seed']) for v in gate['source_validation_inputs']]
        c.require(len(actual_inputs) == len(set(actual_inputs)) and set(actual_inputs) == expected_inputs, 'P3_GATE_SOURCE_VAL_ROSTER_CHANGED')
        for value in gate['source_validation_inputs']:
            root = c.PRIVATE if value['model'] in c.P2_ARMS else c.V1_PRIVATE
            archived = root / 'runs' / f"{value['split']}__{value['model']}__seed{value['seed']}" / 'source_val.npz'
            c.require(c.sha(archived) == value['sha256'], 'P3_GATE_SOURCE_VAL_ARCHIVE_CHANGED')
        c.require((gate['status'] == 'APPROVED') == all(gate['gates'].values()), 'P3_GATE_DECISION_CHANGED')
        selected = gate['selected_units']
        c.require(gate['selected_units_sha256'] == c.canonical_sha(selected), 'P3_GATE_ROSTER_CHANGED')
        c.require(selected == (lock['p3_unit_templates'] if gate['status'] == 'APPROVED' else []), 'P3_GATE_NOT_FROZEN_TEMPLATE')
        return gate
    rows, supports, inputs = [], {}, []
    def add_validation(path, spec, expected_sha):
        c.require(c.sha(path) == expected_sha, 'SOURCE_VALIDATION_ARCHIVE_CHANGED')
        values = c.load_npz(path)
        signature = c.canonical_sha({'support': readout.archive_api.support_identity(values),
                     'anchor': c.array_sha({'anchor': values['anchor']})})
        c.require(supports.setdefault(spec['split'], signature) == signature, 'SOURCE_VALIDATION_PAIRED_SUPPORT_CHANGED')
        inputs.append({'split': spec['split'], 'model': spec['model'], 'seed': spec['seed'], 'sha256': expected_sha})
        rows.extend(readout.score_archive(values, spec, 'ISU_ILCC'))
    for receipt in receipts:
        if receipt['status'] != 'COMPLETE':
            continue
        p = c.PRIVATE / 'runs' / receipt['unit_id'] / 'source_val.npz'
        add_validation(p, receipt, receipt['private_artifact_sha256']['source_val.npz'])
    for split in c.SPLITS:
        for seed in c.SEEDS:
            p = c.V1_PRIVATE / 'runs' / f'{split}__HierMamba_Flow_A__seed{seed}' / 'source_val.npz'
            receipt = c.read(p.parent / 'receipt.json')
            spec = {'source': 'ISU_ILCC', 'split': split, 'model': 'HierMamba_Flow_A', 'seed': seed, 'budget': 'A'}
            add_validation(p, spec, receipt['private_artifact_sha256']['source_val.npz'])
    contract = readout.contract_for('ISU_ILCC', c.SPLITS, (*c.P2_ARMS, 'HierMamba_Flow_A'), ())
    pairs, group_pairs = readout.paired_contrasts(rows, contract)
    value = decision.source_val_entry(pairs, c.SPLITS)
    selected = lock['p3_unit_templates'] if value['status'] == 'APPROVED' else []
    value.update(lock_sha256=c.sha(c.LOCK), P2_selection_sha256=c.sha(c.PUBLIC / 'P2_SELECTION_COMPLETE.json'),
                 selected_units=selected, selected_units_sha256=c.canonical_sha(selected),
                 source_validation_inputs=inputs, paired_source_validation_support=supports,
                 new_neural_units_authorized=len(selected), source_validation_only=True, created_unix=time.time())
    readout.csv_write(c.PUBLIC / 'SOURCE_VALIDATION_PAIRS.csv', pairs)
    readout.csv_write(c.PUBLIC / 'SOURCE_VALIDATION_GROUP_PAIRS.csv', group_pairs)
    c.write(c.PRIVATE / 'SOURCE_VALIDATION_GATE_CELL_RISKS.json', rows)
    c.write(path, value, exclusive=True)
    publish('record source validation only P3 gate')
    print('P3_GATE', value['status'], 'new_units', len(selected), flush=True)
    return value


def run_readout(lock, units, receipts, phase):
    seal = seal_phase(receipts, phase)
    specs = old_specs(phase)
    for unit_value in units:
        r = next(v for v in receipts if v['unit_id'] == unit_value['unit_id'])
        spec = {k: unit_value[k] for k in ('source', 'split', 'model', 'seed', 'budget')}
        if r['status'] != 'COMPLETE':
            specs.append(dict(spec, status='READOUT_FAILED', failure_reason=r['status'])); continue
        path = c.PRIVATE / 'test_predictions' / unit_value['split'] / (unit_value['model'] + '__' + str(unit_value['seed']) + '.npz')
        side = path.with_suffix('.identity.json')
        identity = {'lock_sha256': c.sha(c.LOCK), 'phase_selection_sha256': c.sha(seal),
                    'unit': unit_value, 'selected_checkpoint_sha256': r['selected_checkpoint_sha256']}
        spec['selected_checkpoint_sha256'] = r['selected_checkpoint_sha256']
        try:
            c.require(c.sha(c.PRIVATE / 'runs' / unit_value['unit_id'] / 'selected.pt') == r['selected_checkpoint_sha256'], 'SELECTED_CHECKPOINT_CHANGED')
            if path.exists():
                previous = c.read(side)
                c.require(previous['identity'] == identity and previous['sha256'] == c.sha(path), 'NEW_TEST_ARCHIVE_CHANGED')
            else:
                pack = data.load_pack(unit_value['split'], 'test', phase=phase)
                net, _ = train.load_selected(unit_value, lock)
                queries, dense, _, _ = train.evaluate_model(net, pack, torch.device(lock['device']))
                del net
                train.save_evaluation(path, queries, dense, pack)
                c.write(side, {'identity': identity, 'sha256': c.sha(path)})
            specs.append(dict(spec, path=str(path), sha256=c.sha(path), status='COMPLETE', target_support='V1.1'))
        except Exception as error:
            c.write(c.PRIVATE / 'failures' / ('readout_' + unit_value['unit_id'] + '.json'), {'error': str(error), 'traceback': traceback.format_exc()})
            specs.append(dict(spec, status='READOUT_FAILED', failure_reason=type(error).__name__))
    c.write(c.PRIVATE / (phase + '_TEST_ARCHIVE_MANIFEST.json'), specs)
    return readout.run_readout(specs, phase=phase, selection_path=seal, output_dir=c.PUBLIC / phase,
            private_dir=c.PRIVATE / 'readout' / phase, source='MATR' if phase == 'P3' else 'ISU_ILCC',
            splits=('MG1', 'MG2') if phase == 'P3' else c.SPLITS, arms=READOUT_ARMS[phase],
            baseline_models=BASELINES[phase], execution_flags={'new_neural_units': len(units),
                'complete_units': sum(r['status'] == 'COMPLETE' for r in receipts),
                'real_data_debug_updates': 0, 'effective_successful_updates': sum(r.get('effective_successful_updates', 0) for r in receipts)},
            scope={'historically_exposed_development': True, 'same_V1_1_and_population': True,
                   'P3_gate_source_validation_only': True, 'frozen_weights_reused_only_same_split_and_seed': True})


def run_all():
    train.configure_numerics(); torch.set_num_threads(4)
    lock = prepare()
    publish('freeze finite true SSM continuation and GRU B experiments')
    ledgers = {}
    for phase in ('P1', 'P2'):
        units = [u for u in lock['units'] if u['phase'] == phase]
        ledgers[phase] = fit_phase(lock, units, phase)
        seal_phase(ledgers[phase], phase)
    gate = source_val_gate(lock, ledgers['P2'])
    if gate['status'] == 'APPROVED':
        ledgers['P3'] = fit_phase(lock, gate['selected_units'], 'P3')
        seal_phase(ledgers['P3'], 'P3')
    readouts = {}
    for phase, receipts in ledgers.items():
        units = gate['selected_units'] if phase == 'P3' else [u for u in lock['units'] if u['phase'] == phase]
        readouts[phase] = run_readout(lock, units, receipts, phase)
        publish('complete unified ' + phase + ' readout')
    from .report import generate
    generate(lock, ledgers, readouts, gate)
    all_receipts = [r for v in ledgers.values() for r in v]
    c.write(c.PUBLIC / 'COMPLETE.json', {'status': 'COMPLETE', 'lock_sha256': c.sha(c.LOCK),
            'new_neural_units_started': len(all_receipts), 'complete': sum(r['status'] == 'COMPLETE' for r in all_receipts),
            'failed': sum(r['status'] != 'COMPLETE' for r in all_receipts),
            'conditional_not_started': 0 if gate['status'] == 'APPROVED' else 8,
            'P3_status': 'COMPLETE' if 'P3' in ledgers else 'NOT_STARTED_SOURCE_VALIDATION_GATE',
            'effective_successful_updates': sum(r.get('effective_successful_updates', 0) for r in all_receipts),
            'real_data_debug_optimizer_updates': 0, 'new_Ridge_fits': 0,
            'outer_evaluations': 0, 'additional_training_started': False})
    publish('complete true SSM mechanism research and final decision')
    print('STUDY_COMPLETE', len(all_receipts), 'P3', gate['status'], flush=True)
