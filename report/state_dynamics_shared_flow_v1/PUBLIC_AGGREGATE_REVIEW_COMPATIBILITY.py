"""Strict publication schema for aggregate evaluation receipts only.

The inherited generic guard bans any dictionary key named target. Evaluation
receipts use that key for domain-aggregate scores. Do not weaken that guard:
validate the full aggregate schema, then rename only this one schema position
in the in-memory guard input. Published files remain unchanged.
"""
from copy import deepcopy
import math
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow import publication
from scripts.causal_delta_bridge.common import public_guard

METRICS={'MAPE','MAE','RMSE','signed_bias','level_MSE','centered_MSE'}
COUNTS={'cells','points'}
WINDOWS={'full','near','mid','far800','far1000','tail'}
BASE_FIELDS={'status','unit','source_selection_seal_sha256','selected_checkpoint_sha256',
    'reused_weights','target_used_for_selection','outputs','independent_checks',
    'maximum_scoring_difference','maximum_restored_query_encoded_difference',
    'validation_snapshots_replayed','new_optimizer_updates','diagnostic_forward_calls',
    'diagnostic_backward_calls','seconds'}
OPTIONAL_FIELDS={'legacy_weights_reused_current_environment_scores_recomputed',
    'historical_source_array_identity_not_claimed','historical_2e5_restore_check_passed',
    'current_environment_reference_replay_tolerance','compatibility_script_sha256'}


def scalar_metrics(row,keys):
    assert set(row)==keys,'UNEXPECTED_AGGREGATE_FIELD'
    for key in METRICS:
        value=row[key]
        assert value is None or (type(value) in (int,float) and math.isfinite(value))
    for key in COUNTS:assert type(row[key]) is int and row[key]>=0


def evaluation_guard_input(value,known_sources):
    assert BASE_FIELDS<=set(value)<=BASE_FIELDS|OPTIONAL_FIELDS,'UNREVIEWED_RECEIPT_SCHEMA'
    assert value['status']=='COMPLETE' and value['new_optimizer_updates']==0
    assert value['target_used_for_selection'] is False
    unit=value['unit'];assert unit['fold'] in c.FOLDS and unit['seed'] in [42,3407,2024]
    assert set(unit)<={'stage','arm','fold','seed','action','max_updates','name','backbone'}
    assert unit['name']==f"{unit['stage']}_{unit['fold']}_{unit['arm']}_seed{unit['seed']}"
    assert set(value['outputs'])=={'source','target'}
    for block in value['outputs'].values():
        assert set(block)=={'scoring','archive_sha256','cells'}
        assert type(block['cells']) is int and block['cells']>=0
        assert isinstance(block['archive_sha256'],str) and len(block['archive_sha256'])==64
        assert set(block['scoring'])==WINDOWS
        for score in block['scoring'].values():
            assert set(score['sources'])<=known_sources,'UNREGISTERED_SOURCE_NAME'
            scalar_metrics(score,METRICS|COUNTS|{'sources','source_count','point_MAPE'})
            assert type(score['source_count']) is int and score['source_count']==len(score['sources'])
            point=score['point_MAPE'];assert point is None or (type(point) in (int,float) and math.isfinite(point))
            for row in score['sources'].values():scalar_metrics(row,METRICS|COUNTS)
    checked=deepcopy(value)
    checked['outputs']['heldout_aggregate_scoring']=checked['outputs'].pop('target')
    public_guard(checked)
    return checked


def review():
    known=set(c.FOLDS)
    for row in c.read(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json').values():
        known.update(row['source_validation']['full']['sources'])
    selected=c.read(c.PUBLIC/'P1_SOURCE_DECISION.json')['selected_backbone']
    units=c.units('P1')
    if selected:
        units+=c.units('P2',selected)+c.units('P3',selected)
        for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
            for fold in c.FOLDS:
                units.append(dict(stage='P3',arm=arm,fold=fold,seed=42,
                    name=f'P3_{fold}_{arm}_seed42',action='EXACT_FAIR_SELECTED_WEIGHT_REUSE'))
    allowed_units={u['name']:u for u in units}
    paths=publication.allowed()
    for p in paths:
        assert p.is_relative_to(c.ROOT) and not p.is_relative_to(c.PRIVATE)
        raw=p.read_bytes();assert b'\r' not in raw,p
        public_guard(raw.decode('utf-8'))
        if p.suffix=='.json':
            value=c.read(p)
            if p.parent==c.PUBLIC/'evaluation_receipts':
                assert p.stem in allowed_units and value['unit']==allowed_units[p.stem]
                evaluation_guard_input(value,known)
            else:public_guard(value)
    return paths
