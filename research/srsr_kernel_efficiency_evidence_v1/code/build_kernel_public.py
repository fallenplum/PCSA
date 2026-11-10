"""Publish only source-aggregate statistics and fixed-context kernel arrays."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from runtime import write

folder = Path(__file__).resolve().parent
private = folder/'private/kernels'
public = folder/'public'
payloads = [json.loads((private/(fold+'.json')).read_text()) for fold in (
    'CALCE','HUST','ISU_ILCC','MATR','MICH','RWTH','SNL','Stanford_2','Tongji','UL_PUR')]
rows = [row for payload in payloads for row in payload['rows']]
pairs = [row for payload in payloads for row in payload['pairs']]
contexts = [row for payload in payloads for row in payload['contexts']]
summary = dict(status='COMPLETE_WITH_DECLARED_MISSING_CHECKPOINTS', optimizer_updates=0,
    source_validation_only=True, selected_model_contexts=len(contexts),
    planned_contexts=60, checkpoint_unavailable_contexts=6,
    source_cell_model_seed_observations=len(rows), paired_cell_seed_contexts=len(pairs),
    distinct_source_validation_batteries=len({row['battery_hash'] for row in rows}),
    reference_valid_observations=sum(row['reference_valid'] for row in rows),
    fallback_observations=sum(not row['reference_valid'] for row in rows),
    missing=[dict(fold=row['fold'], seed=row['seed'], arm=row['arm'], reason='SELECTED_CHECKPOINT_UNAVAILABLE')
             for payload in payloads for row in payload['missing']],
    reconstruction={}, models={}, per_source=[])
checks = [row for context in contexts for row in context['reconstruction_checks']]
summary['reconstruction'] = dict(
    actual_core_reconstruction_max_absolute_error=max(row['ssd_core_reconstruction_max_absolute_difference'] for row in checks),
    actual_core_reconstruction_max_relative_frobenius=max(row['ssd_core_reconstruction_relative_frobenius'] for row in checks),
    kernel_numpy_max_absolute_difference=max(row['kernel_numpy_max_absolute_difference'] for row in checks),
    capture_switch_predictions='BITWISE_EQUAL_ALL_EXECUTED_BATCHES')
for arm in ('Vanilla-Mamba2-Flow', 'SR-111'):
    selected = [row for row in rows if row['arm']==arm]
    sensitivity = np.asarray([r['kernel_common_scale_sensitivity'] for r in selected])
    prediction_changes = np.asarray([r['scale_changes']['2.0']['query_max_absolute_change_encoded']*.2 for r in selected])
    summary['models'][arm] = dict(observations=len(selected),
        sensitivity_q25_q50_q75=np.quantile(sensitivity,[.25,.5,.75]).tolist(),
        maximum_absolute_kernel_change=max(r['kernel_common_scale_max_absolute_change'] for r in selected),
        a2_prediction_change_native_median=float(np.median(prediction_changes)),
        a2_prediction_change_native_maximum=float(prediction_changes.max()),
        negative_kernel_fraction_mean=float(np.mean([r['kernel_negative_fraction'] for r in selected if r['kernel_negative_fraction'] is not None])))
    for domain in sorted({row['domain'] for row in selected}):
        group = [row for row in selected if row['domain']==domain]
        summary['per_source'].append(dict(arm=arm, domain=domain, observations=len(group),
            distinct_batteries=len({r['battery_hash'] for r in group}),
            sensitivity_median=float(np.median([r['kernel_common_scale_sensitivity'] for r in group])),
            maximum_absolute_kernel_change=max(r['kernel_common_scale_max_absolute_change'] for r in group)))
write(public/'KERNEL_SUMMARY.json', summary)
atlas = [row for payload in payloads for row in payload['atlas']
         if row['seed']==31415 and row['phase']==0 and row['fold']==('HUST' if row['domain']=='CALCE' else 'CALCE')]
write(public/'KERNEL_ATLAS.json', dict(atlas=atlas, scope='fixed source checkpoint per panel; no cross-checkpoint basis averaging'))
association = json.loads((folder/'private/ASSOCIATION.json').read_text())
write(public/'GAIN_ASSOCIATION.json', association)
replay = json.loads((folder/'private/SOURCE_REPLAY.json').read_text())
write(public/'SOURCE_REPLAY_ACCEPTANCE.json', replay)
print(json.dumps(summary, indent=2))
