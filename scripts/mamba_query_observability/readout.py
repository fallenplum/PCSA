"""Fixed native metrics and paired-group comparisons; no fitting or routing."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from . import common as c
from scripts.battery_mamba_prefix_future import readout as v1
from scripts.condition_generalization import metrics as m
from scripts.condition_generalization import readout as archive_api

SEEDS = (42, 3407)
ARMS = tuple('QSR_'+mode+'_'+b for b in ('A','B') for mode in ('FULL','PROJECTED','BYPASS','FULL_CFIX')) + ('HierMamba_Flow_A','HierGRU_Flow_A','Mamba_SSMCarry_A','HierMamba_Flow_B','HierGRU_Flow_B')
BASELINES = ('Ridge_RAW_A','Ridge_S_A','Ridge_RAW_B','Ridge_S_B')
CONTRASTS = []
for budget in ('A','B'):
    full,projected,bypass,cfixed=('QSR_'+x+'_'+budget for x in ('FULL','PROJECTED','BYPASS','FULL_CFIX'))
    CONTRASTS.extend(((full,projected),(full,bypass),(projected,bypass),(full,cfixed)))
    references=['HierMamba_Flow_'+budget,'HierGRU_Flow_'+budget,'Ridge_RAW_'+budget,'Ridge_S_'+budget]
    if budget=='A':references.append('Mamba_SSMCarry_A')
    for candidate in (full,projected,bypass):
        CONTRASTS.extend((candidate,baseline) for baseline in references)
CONTRASTS.append(('QSR_FULL_B','HierMamba_Flow_A'))  # explicitly lower-information MATR context
CONTRASTS=tuple(CONTRASTS)

# These helpers are stateless with respect to any workspace path. Original
# metric definitions, risk hierarchy, interpolation and pairing stay unchanged.
csv_write = v1.csv_write
aggregate_rows = v1.aggregate_rows
overall_rows = v1.overall_rows
one_contrast = v1.one_contrast
bootstrap_pairs = v1.bootstrap_pairs
score_archive = v1.score_archive


def contract_for(source, splits, arms, baselines):
    c.require(source in ('ISU_ILCC', 'MATR') and len(splits) == 2, 'FIXED_SOURCE_SPLITS_REQUIRED')
    c.require(len(arms) > 0 and len(set(arms)) == len(arms) and set(arms) <= set(ARMS), 'REGISTERED_NEURAL_ARMS_REQUIRED')
    c.require(len(set(baselines)) == len(baselines) and set(baselines) <= set(BASELINES), 'REGISTERED_BASELINES_REQUIRED')
    models = set(arms) | set(baselines)
    return {'source': source, 'splits': tuple(splits), 'arms': tuple(arms),
            'baselines': tuple(baselines), 'contrasts': tuple(p for p in CONTRASTS if set(p) <= models)}


def identity(value):
    model, seed = value.get('model', value.get('arm')), value.get('seed')
    c.require(model in (*ARMS, *BASELINES), 'UNKNOWN_READOUT_MODEL')
    c.require(seed in SEEDS if model in ARMS else seed is None, 'SEED_IDENTITY_CHANGED')
    c.require(value.get('budget', model.rsplit('_', 1)[-1]) == model.rsplit('_', 1)[-1], 'BUDGET_CHANGED')
    return value.get('source'), value['split'], model, seed


def validate_selection(path, digest, specs, contract):
    c.require(c.sha(path) == digest, 'SELECTION_BYTES_CHANGED')
    seal = c.read(path)
    c.require(seal.get('status') == 'COMPLETE' and seal.get('lock_sha256') == c.sha(c.LOCK), 'SELECTION_NOT_SEALED')
    expected = {(contract['source'], s, a, k) for s in contract['splits'] for a in contract['arms'] for k in SEEDS}
    expected |= {(contract['source'], s, a, None) for s in contract['splits'] for a in contract['baselines']}
    declared, actual = [identity(u) for u in seal['readout_units']], [identity(s) for s in specs]
    c.require(len(declared) == len(set(declared)) and set(declared) == expected, 'SEALED_ROSTER_CHANGED')
    c.require(len(actual) == len(set(actual)) and set(actual) == expected, 'READOUT_ROSTER_CHANGED')
    lookup = {identity(u): u for u in seal['readout_units']}
    for spec in specs:
        value = lookup[identity(spec)]
        c.require(value['status'] in ('COMPLETE', 'REUSED', 'FAILED', 'EXECUTION_LIMITED', 'NO_QUERY_SUPERVISION'), 'NONTERMINAL_SELECTION')
        if spec.get('status') == 'READOUT_FAILED':
            c.require(bool(spec.get('failure_reason')), 'FAILURE_REASON_REQUIRED')
        else:
            c.require(value['status'] in ('COMPLETE', 'REUSED'), 'FAILED_SELECTION_WITH_SUCCESS_ARCHIVE')
            if value.get('frozen_reference_archive_sha256'):
                c.require(spec.get('sha256') == value['frozen_reference_archive_sha256'], 'FROZEN_REFERENCE_DIFFERS_FROM_SEAL')
            if value.get('selected_checkpoint_sha256'):
                c.require(spec.get('selected_checkpoint_sha256') == value['selected_checkpoint_sha256'], 'NEW_SELECTED_CHECKPOINT_DIFFERS_FROM_SEAL')
            if '_FULL_CFIX_' in spec['model']:
                parent='QSR_FULL_'+spec['model'].rsplit('_',1)[-1]
                parent_row=lookup[(spec['source'],spec['split'],parent,spec['seed'])]
                c.require(value.get('kind')==spec.get('kind')=='FROZEN_INTERVENTION'
                          and value.get('parent_model')==spec.get('parent_model')==parent
                          and value.get('selected_checkpoint_sha256')==parent_row.get('selected_checkpoint_sha256'),
                          'CFIX_MUST_SHARE_ITS_FULL_PARENT_SELECTED_WEIGHTS')
    return seal


def paired_contrasts(rows, contract):
    pairs, groups = [], []
    for candidate, baseline in contract['contrasts']:
        for population in ('all', 'B_joint'):
            for window in m.WINDOWS:
                a, b = one_contrast(rows, candidate, baseline, population=population, window=window, contract=contract)
                if a.get('status') == 'COMPLETE' and any(a['by_split'].get(s) is None for s in contract['splits']):
                    a.update(status='INSUFFICIENT_WINDOW_SUPPORT'); b = []
                a['information_budget_match']=candidate.rsplit('_',1)[-1]==baseline.rsplit('_',1)[-1]
                a['frozen_intervention_comparison']='_CFIX_' in candidate or '_CFIX_' in baseline
                pairs.append(a); groups.extend(b)
    return pairs, groups


def head_interaction(rows, contract, budget='B'):
    needed = {f'{kind}_{head}_{budget}' for kind in ('HierMamba', 'HierGRU') for head in ('Direct', 'Flow')}
    if not needed <= set(contract['arms']):
        return [], []
    results, group_rows = [], []
    rng = np.random.default_rng(20261029)
    for population in ('all', 'B_joint'):
        for window in m.WINDOWS:
            a, ga = one_contrast(rows, f'HierMamba_Flow_{budget}', f'HierMamba_Direct_{budget}', population=population, window=window, contract=contract)
            b, gb = one_contrast(rows, f'HierGRU_Flow_{budget}', f'HierGRU_Direct_{budget}', population=population, window=window, contract=contract)
            meta = {'budget': budget, 'population': population, 'window': window,
                    'definition': '(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)',
                    'causal_or_pure_capacity_claim': False, 'source': contract['source']}
            if any(x['status'] != 'COMPLETE' for x in (a, b)):
                results.append(dict(meta, status='EXECUTION_LIMITED')); continue
            bm = {(g['split'], g['source_dataset'], g['split_group_id']): g for g in gb}
            grouped = defaultdict(list)
            for g in ga:
                key = g['split'], g['source_dataset'], g['split_group_id']
                h = bm[key]
                c.require(g['batteries'] == h['batteries'] and g['points'] == h['points'], 'INTERACTION_SUPPORT_CHANGED')
                value = g['gain_abs'] - h['gain_abs']; grouped[g['split']].append(value)
                group_rows.append(dict(meta, split=g['split'], source_dataset=g['source_dataset'], split_group_id=g['split_group_id'],
                                       mamba_head_gain=g['gain_abs'], gru_head_gain=h['gain_abs'], interaction=value,
                                       batteries=g['batteries'], points=g['points']))
            if set(grouped) != set(contract['splits']):
                results.append(dict(meta, status='INSUFFICIENT_WINDOW_SUPPORT')); continue
            samples = []
            for split in contract['splits']:
                x = np.asarray(grouped[split], np.float64)
                samples.append(x[rng.integers(0, len(x), size=(2000, len(x)))].mean(1))
            bs = np.stack(samples).mean(0)
            results.append(dict(meta, status='COMPLETE', interaction=a['gain_abs'] - b['gain_abs'],
                                by_split={s: a['by_split'][s]['gain_abs'] - b['by_split'][s]['gain_abs'] for s in contract['splits']},
                                by_seed={str(k): a['by_seed'][str(k)]['gain_abs'] - b['by_seed'][str(k)]['gain_abs'] for k in SEEDS},
                                bootstrap_ci95=np.quantile(bs, (.025, .975)).tolist(), resamples=2000, seed=20261029,
                                paired_batteries=a['paired_batteries'], tested_groups=a['tested_groups'], points=a['points'],
                                seeds_paired_and_averaged_before_resampling=True))
    return results, group_rows


def run_readout(specs, *, phase, selection_path, output_dir, private_dir, source, splits, arms, baseline_models,
                execution_flags=None, scope=None):
    contract = contract_for(source, splits, arms, baseline_models)
    digest = c.sha(selection_path)
    validate_selection(selection_path, digest, specs, contract)
    output_dir, private_dir = Path(output_dir), Path(private_dir)
    identity_hash = c.canonical_sha({'phase': phase, 'contract': contract,
        'specs': [{k: s.get(k) for k in ('source', 'split', 'model', 'seed', 'budget', 'sha256', 'status', 'failure_reason')} for s in specs]})
    marker = output_dir / 'READOUT_COMPLETE.json'
    if marker.exists():
        done = c.read(marker)
        c.require(done['selection_sha256'] == digest and done['readout_identity_sha256'] == identity_hash, 'READOUT_IDENTITY_CHANGED')
        for spec in specs:
            if spec.get('status') != 'READOUT_FAILED':
                c.require(c.sha(spec['path']) == spec['sha256'], 'PREDICTION_ARCHIVE_CHANGED')
        c.require(all(c.sha(output_dir / n) == h for n, h in done['public_sha256'].items()), 'READOUT_CHANGED')
        c.require(all(c.sha(private_dir / n) == h for n, h in done['private_sha256'].items()), 'PRIVATE_READOUT_CHANGED')
        return done
    rows, failures, supports = [], [], {}
    for spec in specs:
        if spec.get('status') == 'READOUT_FAILED':
            failures.append({k: spec.get(k) for k in ('source', 'split', 'model', 'seed', 'failure_reason')}); continue
        c.require(c.sha(spec['path']) == spec['sha256'], 'PREDICTION_ARCHIVE_CHANGED')
        z = c.load_npz(spec['path'])
        c.require('anchor' in z and np.isfinite(z['anchor']).all(), 'OWN_ANCHOR_REQUIRED')
        support = c.canonical_sha({'support': archive_api.support_identity(z), 'anchor': c.array_sha({'anchor': np.asarray(z['anchor'], np.float64)})})
        c.require(supports.setdefault(spec['split'], support) == support, 'PAIRED_TARGET_OR_MASK_CHANGED')
        rows.extend(score_archive(z, spec, source))
    sources, groups, units = aggregate_rows(rows)
    overall = overall_rows(units, contract)
    paired, group_pairs = paired_contrasts(rows, contract)
    bootstrap = bootstrap_pairs(group_pairs)
    interactions, interaction_groups = [], []
    from .decision import decide
    decision = decide(paired, bootstrap, phase=phase, source=source, splits=splits, interaction=interactions,
                      execution_flags=dict(execution_flags or {}, readout_failures=failures), scope=scope, group_rows=groups)
    decision = v1.anonymous(decision)
    c.public_guard(decision)
    private_dir.mkdir(parents=True, exist_ok=True)
    cellpath = private_dir / 'TEST_CELL_RISKS.jsonl'
    with cellpath.open('w', encoding='utf8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')
    tables = {'TEST_BY_SOURCE_SPLIT_SEED.csv': sources, 'TEST_BY_GROUP.csv': groups,
              'TEST_BY_SPLIT_SEED.csv': units, 'TEST_OVERALL.csv': overall,
              'PAIRED_CONTRASTS.csv': paired, 'PAIRED_PROTOCOL_GROUPS.csv': group_pairs,
              'HEAD_GAIN_INTERACTION.csv': interactions, 'HEAD_GAIN_INTERACTION_BY_GROUP.csv': interaction_groups}
    for name, table in tables.items():
        csv_write(output_dir / name, table)
    c.write(output_dir / 'BOOTSTRAP.json', {'status': 'COMPLETE', 'intervals': bootstrap, 'resamples': 2000,
            'seed': 20261029, 'confidence_interval_is_resource_gate': False, 'seeds_are_not_independent_batteries': True})
    c.write(output_dir / 'RESEARCH_DECISION.json', decision)
    names = [*tables, 'BOOTSTRAP.json', 'RESEARCH_DECISION.json']
    done = {'status': 'COMPLETE', 'phase': phase, 'readout_status': 'PARTIAL' if failures else 'COMPLETE',
            'source': source, 'selection_sha256': digest, 'readout_identity_sha256': identity_hash,
            'registered_units': len(specs), 'scored_archives': len(specs) - len(failures), 'readout_failures': failures,
            'cell_risk_rows': len(rows), 'support_identity_by_split': supports,
            'public_sha256': {n: c.sha(output_dir / n) for n in names},
            'private_sha256': {cellpath.name: c.sha(cellpath)}, 'new_test_driven_selection': False}
    c.write(marker, done)
    return done
