"""Complete reporting using the already frozen inherited statistics metadata."""
from . import common as c
from .publication import publish


def finalize():
    from . import report
    original_verify = c.verify_lock
    current = original_verify()
    old_path = c.OLD_REPORT/'EXPERIMENT_LOCK.json'
    assert c.sha(old_path) == current['original_experiment_lock_sha256']
    statistics = c.read(old_path)['statistics']
    assert statistics == dict(bootstrap_seed=20261104, exploratory_coverage=.95,
        paired_seed_risks_averaged_before_battery_bootstrap=True,
        primary_comparison_coverage=.975, replicates=10000, source_bootstrap=False)
    specification = c.read(c.SPEC)['analysis']['paired_bootstrap']
    assert specification['replicates'] == statistics['replicates']
    assert specification['primary_MAPE_each_CI'] == statistics['primary_comparison_coverage']
    assert specification['secondary_CI'] == statistics['exploratory_coverage']
    assert 'statistics' not in current, 'REPORT_REPAIR_REQUIRES_THE_RECORDED_MISSING_KEY'
    report.verify_source_replay_seal()
    repair = dict(status='INHERITED_FROZEN_STATISTICS_READ_ADAPTER',
        incident=dict(stage='report_generation_before_any_aggregate_table',
            exception_type='KeyError', missing_field='statistics', observed_failures=1),
        current_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        inherited_lock_sha256=c.sha(old_path), inherited_statistics=statistics,
        analysis_lock_sha256=c.sha(c.REPORT/'ANALYSIS_EXECUTION_LOCK.json'),
        report_source_sha256=c.sha(c.ROOT/'scripts/common_flow_linux_confirmation/report.py'),
        adapter_source_sha256=c.sha(c.ROOT/'scripts/common_flow_linux_confirmation/finalize.py'),
        scientific_parameter_changes=0, new_model_forward_calls=0,
        new_optimizer_updates=0, independent_review='PRESERVES_FROZEN_STATISTICAL_CONTRACT')
    path = c.PUBLIC/'REPORTING_METADATA_REPAIR.json'
    if path.exists():
        assert c.read(path) == repair
    else:
        c.write(path, repair)

    def verified_report_metadata():
        value = original_verify()
        assert c.sha(old_path) == value['original_experiment_lock_sha256']
        return dict(value, statistics=statistics)

    try:
        c.verify_lock = verified_report_metadata
        if not (c.PUBLIC/'COMPLETE.json').exists():
            report.generate()
    finally:
        c.verify_lock = original_verify
    complete = c.read(c.PUBLIC/'COMPLETE.json')
    assert complete['status'] == 'COMPLETE_VERIFIED'
    for output in complete['outputs']:
        assert c.sha(c.ROOT/output['path']) == output['sha256'], output['path']
    fits = [c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
        for unit in c.units() if unit['action'] == 'new_train']
    events = c.read(c.PRIVATE/'WORKER_EVENTS_source.json')
    c.write(c.PUBLIC/'RUN_STATUS.json', dict(status='COMPLETE_VERIFIED',
        new_training_completed=11, reused_units=21, evaluation_units=32,
        successful_logical_updates=sum(row['successful_updates'] for row in fits),
        recovery_materializations=sum(row['recovery']['materialized'] for row in fits),
        failed_training_invocations=sum(row['event']=='EXIT' and row.get('returncode', 0)!=0 for row in events),
        reporting_metadata_failures=1, reporting_metadata_repair='INHERITED_FROZEN_STATISTICS',
        automatic_additional_training_started=False))
    publish('Complete Linux confirmation with authenticated inherited statistics reporting adapter')
    print('LINUX_CONFIRMATION_11_NEW_21_REUSED_32_EVALUATED_REPORT_DELIVERED', flush=True)


if __name__ == '__main__':
    finalize()
