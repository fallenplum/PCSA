"""Supplement the frozen report with actual execution and validation origins."""
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import re

from . import common as c

SCHEMA = 'execution_platform_v1'
ORIGIN_KINDS = {'normal', 'historical_training', 'materialized_local_INTENT'}
REVIEW_NAME = 'EXECUTION_RUNTIME_REVIEW.md'
MANIFEST_NAME = 'EXECUTION_PLATFORM_MANIFEST.json'
TRANSACTION_NAME = 'RUNTIME_REPORT_TRANSACTION.json'
MARKER = '<!-- EXECUTION_RUNTIME_SUPPLEMENT -->'


def selected_origin_for_update(unit_record, selected_update):
    """Return the recorded source-validation origin used to select this weight."""
    origins = unit_record.get('validation_origins', unit_record.get('source_validation_origins', {}))
    key = str(int(selected_update))
    if key not in origins:
        raise ValueError('MISSING_EXACT_SOURCE_VALIDATION_ORIGIN_'+unit_record['name']+'_'+key)
    origin = origins[key]
    if isinstance(origin, dict):
        origin = origin['host_alias']
    return origin


def read_source_costs(unit_name, fit_roots=None):
    """Read source step/recovery metadata, counting each logical attempt once.

    fit_roots optionally contains {host_alias, path} private bindings. The
    returned object contains hashes and counts, with private paths omitted.
    """
    units = {row['name']: row for row in c.units()}
    if unit_name not in units:
        raise ValueError('UNREGISTERED_UNIT_NAME')
    unit = units[unit_name]
    roots = fit_roots or [dict(host_alias='current_binding', path=c.PRIVATE/'fits'/unit_name)]
    reuse_binding = None
    if unit['action'] == 'reuse':
        reuse_binding = c.read(c.PRIVATE/'REUSE_BINDINGS.json')[unit_name]
        if fit_roots is None:
            roots = [dict(host_alias='historical_binding', path=reuse_binding['fit_root'])]
    committed = {}
    duplicate_records = 0
    conflicts = []
    recovery_records = []
    pending_intent_files = 0
    for binding in roots:
        root = Path(binding['path'])
        for path in sorted((root/'steps').glob('*.json')):
            row = c.read(path)
            attempt = int(row['attempt'])
            # Archive-specific serialization hashes can differ after transport.
            comparable = {key: value for key, value in row.items() if key != 'gradient_intent_sha256'}
            if attempt in committed:
                duplicate_records += 1
                if committed[attempt] != comparable:
                    conflicts.append(attempt)
            else:
                committed[attempt] = comparable
        pending_intent_files += len(list((root/'journal').glob('*.pt')))
        recovery_path = root/'RECOVERY_ACCOUNTING.json'
        if recovery_path.exists():
            raw = c.read(recovery_path)
            recovery_records.append(dict(host_alias=binding['host_alias'], sha256=c.sha(recovery_path),
                materialized=raw.get('materialized'), original_pending=raw.get('original_pending'),
                physical_pending_step_state=raw.get('physical_pending_step_state')))
    receipt_path = c.PUBLIC/'fits'/(unit_name+'.json')
    if unit['action'] == 'reuse':
        receipt_path = Path(reuse_binding['fit_receipt_path'])
    receipt = c.read(receipt_path) if receipt_path.exists() else None
    if receipt and receipt.get('recovery'):
        raw = receipt['recovery']
        recovery_records.append(dict(host_alias='completed_source_receipt', sha256=c.sha(receipt_path),
            materialized=raw.get('materialized'), original_pending=raw.get('original_pending'),
            physical_pending_step_state=raw.get('physical_pending_step_state')))
    rows = list(committed.values())
    totals = dict(
        committed_unique_attempts=len(rows), duplicate_step_records=duplicate_records,
        conflicting_duplicate_attempts=sorted(set(conflicts)),
        committed_successful_updates=max((row['update'] for row in rows), default=None),
        current_journal_files_across_bindings=pending_intent_files,
        committed_cuda_event_seconds=sum(row.get('cuda_event_seconds', 0.) for row in rows),
        committed_main_forward_microbatches=sum(row.get('main_forward_microbatches', 0) for row in rows),
        committed_auxiliary_forward_microbatches=sum(row.get('auxiliary_forward_microbatches', 0) for row in rows),
        committed_main_future_label_visits=sum(row['query_denominator'] for row in rows),
        committed_main_anchor_label_visits=sum(row['anchor_denominator'] for row in rows),
        committed_auxiliary_future_label_visits=sum(row.get('auxiliary_query_denominator', 0) for row in rows),
        committed_auxiliary_anchor_label_visits=sum(row.get('auxiliary_anchor_denominator', 0) for row in rows))
    known_materializations = [row['materialized'] for row in recovery_records if row['materialized'] is not None]
    known_pending = [row['original_pending'] for row in recovery_records if row['original_pending'] is not None]
    totals.update(
        maximum_reported_cumulative_materializations=max(known_materializations) if known_materializations else None,
        maximum_reported_original_pending=max(known_pending) if known_pending else None,
        failed_uncommitted_partial_backward_count=None,
        failed_uncommitted_wall_seconds=None,
        unknown_costs_preserved=True,
        cuda_event_scope='forward_backward_and_clip_interval_including_host_queue_gaps_and_shared_GPU_contention_not_exclusive_SM_time',
        journal_file_count_is_snapshot_not_historical_replay_count=True,
        recovery_records=recovery_records)
    result = dict(unit=unit_name, action=unit['action'], source_only=True,
        status='CONFLICTING_STEP_RECORDS' if conflicts else 'COMPLETED_SOURCE_RECEIPT' if receipt else 'PARTIAL_SOURCE_METADATA',
        totals=totals, source_receipt_sha256=c.sha(receipt_path) if receipt else None)
    if receipt:
        result['receipt_counts'] = {key: receipt.get(key) for key in (
            'successful_updates', 'attempts', 'amp_skips', 'sample_presentations',
            'successful_sample_presentations', 'auxiliary_input_presentations',
            'training_seconds', 'validation_seconds', 'cuda_event_seconds',
            'training_main_forward_microbatches', 'training_auxiliary_forward_microbatches',
            'main_future_label_presentations', 'main_anchor_label_presentations',
            'auxiliary_future_label_presentations', 'auxiliary_anchor_label_presentations')}
        result['step_coverage_matches_completed_receipt'] = len(rows) == receipt['attempts']
        result['step_successful_updates_match_completed_receipt'] = totals['committed_successful_updates'] == receipt['successful_updates']
        result['source_step_records_complete'] = (
            result['step_coverage_matches_completed_receipt']
            and result['step_successful_updates_match_completed_receipt']
            and set(committed) == set(range(1, receipt['attempts']+1)))
    else:
        result['step_coverage_matches_completed_receipt'] = None
        result['step_successful_updates_match_completed_receipt'] = None
        result['source_step_records_complete'] = None
    return result


def _public_metadata_only(value):
    forbidden_keys = {'password', 'token', 'secret', 'credentials', 'private_path',
        'checkpoint_path', 'fit_root', 'hostname', 'ip_address', 'ssh_address'}
    if isinstance(value, dict):
        for key, item in value.items():
            assert str(key).lower() not in forbidden_keys, 'PRIVATE_FIELD_IN_RUNTIME_MANIFEST'
            _public_metadata_only(item)
    elif isinstance(value, list):
        for item in value:
            _public_metadata_only(item)
    elif isinstance(value, str):
        assert not re.search(r'[A-Za-z]:[\\/]|/(?:home|root|Users|mnt)/|(?:\d{1,3}\.){3}\d{1,3}', value), 'PRIVATE_LOCATION_IN_RUNTIME_MANIFEST'


def _environment(manifest, host_alias):
    host = manifest['hosts'][host_alias]
    environment_id = host if isinstance(host, str) else host['environment_id']
    environment = manifest['environments'][environment_id]
    return environment_id, environment


def _platform(manifest, host_alias):
    _, environment = _environment(manifest, host_alias)
    value = environment.get('os', environment.get('platform', '')).lower()
    if value.startswith('windows'):
        return 'Windows'
    if value.startswith('linux'):
        return 'Linux'
    raise ValueError('UNRECOGNIZED_PLATFORM_CLASS_'+host_alias)


def validate_manifest(manifest, final=False):
    assert manifest['schema'] == SCHEMA
    assert manifest['scientific_lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    _public_metadata_only(manifest)
    expected = {row['name']: row for row in c.units()}
    assert len(manifest['units']) == len(expected) == 32
    assert {row['name'] for row in manifest['units']} == set(expected)
    for alias in manifest['hosts']:
        assert re.fullmatch(r'(local|server|historical_server)_[A-Za-z0-9_-]+', alias), 'ANONYMOUS_HOST_ALIAS_REQUIRED'
        _platform(manifest, alias)
    lock = c.read(c.REPORT/'EXPERIMENT_LOCK.json')
    for row in manifest['units']:
        registered = expected[row['name']]
        assert row['action'] == registered['action']
        assert row['initial_state_sha256'] == lock['initializations'][registered['arm']+'/'+str(registered['seed'])]['initial_state_sha256']
        last = 0
        for segment in row['training_segments']:
            assert segment['host_alias'] in manifest['hosts']
            assert segment['origin_kind'] in ORIGIN_KINDS
            assert segment['first_successful_update'] == last+1
            assert segment['last_successful_update'] >= segment['first_successful_update']
            if segment['origin_kind'] == 'materialized_local_INTENT':
                assert segment['first_successful_update'] == segment['last_successful_update']
            last = segment['last_successful_update']
        if final:
            assert manifest['status'] == 'COMPLETE'
            assert 0 < last == row['successful_updates'] <= 4000
            assert row['successful_updates'] % 100 == 0
            origins = row.get('validation_origins', row.get('source_validation_origins', {}))
            assert set(origins) == {str(value) for value in range(100, last+1, 100)}
            for update in origins:
                assert selected_origin_for_update(row, int(update)) in manifest['hosts']
            selected_host = selected_origin_for_update(row, row['selected_update'])
            assert selected_host == row['selected_validation_origin_host']
            evaluation = row['evaluation']
            assert evaluation['host_alias'] in manifest['hosts']
            assert evaluation['tolerance'] == 1e-10
            if row['action'] == 'reuse':
                assert evaluation['mode'] == 'archive_reuse'
                assert evaluation['max_abs_difference'] is None
                assert evaluation['restore_status'] == 'BYTE_IDENTICAL_ARCHIVE_REUSE'
            else:
                assert evaluation['mode'] == 'selected_checkpoint_forward'
                assert evaluation['restore_status'] == 'PASS'
                assert _environment(manifest, selected_host)[0] == _environment(manifest, evaluation['host_alias'])[0]
                assert 0 <= evaluation['max_abs_difference'] <= 1e-10
    return expected


def _counts(manifest):
    result = dict(new_local_only=0, new_server_only=0, new_cross_platform=0,
        historical_reused=0, selected_origins={}, evaluation_origins={})
    for unit in manifest['units']:
        classes = {_platform(manifest, segment['host_alias']) for segment in unit['training_segments']}
        if unit['action'] == 'reuse':
            result['historical_reused'] += 1
        elif classes == {'Windows'}:
            result['new_local_only'] += 1
        elif classes == {'Linux'}:
            result['new_server_only'] += 1
        else:
            result['new_cross_platform'] += 1
        selected = unit['selected_validation_origin_host']
        evaluated = unit['evaluation']['host_alias']
        result['selected_origins'][selected] = result['selected_origins'].get(selected, 0)+1
        result['evaluation_origins'][evaluated] = result['evaluation_origins'].get(evaluated, 0)+1
    assert result['new_local_only']+result['new_server_only']+result['new_cross_platform'] == 24
    assert result['historical_reused'] == 8
    return result


def _host_description(manifest, alias):
    _, environment = _environment(manifest, alias)
    device = environment.get('device', environment.get('gpu', 'device_unspecified'))
    return alias+'('+_platform(manifest, alias)+'/'+device+'/'+environment['torch']+')'


def render_runtime_review(manifest, source_costs):
    counts = _counts(manifest)
    text = ['## 实际执行平台与selected来源', '',
        f"24条新增训练中，完整Windows轨迹{counts['new_local_only']}条，完整Linux轨迹{counts['new_server_only']}条，跨平台续训轨迹{counts['new_cross_platform']}条。8个OM16单元沿历史认证归档复用。", '',
        '训练轨迹按实际成功更新区间记录。selected来源按实际source验证产生的origin记录，评价运行位置另列。', '',
        '|单元|训练轨迹及逻辑更新区间|selected update|selected验证来源|评价方式与来源|',
        '|---|---|---:|---|---|']
    for unit in manifest['units']:
        segments = ['{} [{}..{}] {}'.format(_host_description(manifest, row['host_alias']),
            row['first_successful_update'], row['last_successful_update'], row['origin_kind'])
            for row in unit['training_segments']]
        text.append('|{}|{}|{}|{}|{} {}|'.format(unit['name'], ' → '.join(segments),
            unit['selected_update'], _host_description(manifest, unit['selected_validation_origin_host']),
            unit['evaluation']['mode'], _host_description(manifest, unit['evaluation']['host_alias'])))
    text += ['', '## 故障恢复与成本', '',
        '|单元|可见唯一已提交attempt数|重复step记录数|step归档完整|收据成功更新|累计materialization记录最大值|原pending记录最大值|物理pending状态|',
        '|---|---:|---:|---|---:|---:|---:|---|']
    for cost in source_costs:
        totals = cost['totals']
        states = sorted({str(row['physical_pending_step_state']) for row in totals['recovery_records'] if row['physical_pending_step_state'] is not None})
        receipt_updates = cost.get('receipt_counts', {}).get('successful_updates')
        text.append('|{}|{}|{}|{}|{}|{}|{}|{}|'.format(cost['unit'], totals['committed_unique_attempts'],
            totals['duplicate_step_records'], cost['source_step_records_complete'], receipt_updates,
            totals['maximum_reported_cumulative_materializations'], totals['maximum_reported_original_pending'],
            '/'.join(states) if states else 'NA'))
    text += ['', '可见唯一attempt与成功更新按已提交记录去重。step归档不完整时，可见计数仅代表现存记录覆盖范围，完整成本仍参考source完成收据。materialization计数沿恢复收据的累计口径，跨快照取已报告最大值。CUDA event跨度包含主机排队及共享GPU争用。失败的未提交partial backward次数和耗时继续使用NA，显式恢复事件另见manifest的recovery_events。',
        'RWTH_OA16_seed3407的本机完整checkpoint为update100，update101的本机INTENT在服务器materialize，后续成功更新从102继续。selected验证若来自100则使用本机origin，后续验证使用其实际服务器origin。HUST_PM16_seed3407既有恢复计数及seed2024早期未知partial backward成本一并保留。', '',
        '## 四个研究问题的执行范围', '',
        '1. D_M比较历史服务器OM16与本轮本机PM16，观察器增量同时伴随训练平台路径差异。D_A的HUST比较本机OA16与服务器PA16，其余三域双方的后续训练在服务器，RWTH3407仍含本机前段及INTENT恢复。',
        '2. BACKBONE_O的HUST包含跨平台差异，其余三域为服务器类平台并保留历史节点、新节点及RWTH3407轨迹来源。BACKBONE_P四域均为本机PM16与服务器PA16。I同时带有这些执行路径变化。',
        '3. 每域与近远端风险按该单元的完整训练轨迹和selected验证origin解释。selected所在平台、最后训练平台及完整训练路径分别保留。',
        '4. observer公共初值由原canonical恢复，跨CPU的P分支还通过认证的未训练Windows CPU四张量projection归档恢复，并核对八项原锁完整初值hash。实际训练平台与恢复路径仍随部分结构比较共同变化。结构贡献的解释限定在本次记录的执行条件下。', '']
    return '\n'.join(text), counts


def _revise_frozen_template(original, manifest, review):
    counts = _counts(manifest)
    old_scope = 'I描述状态推断增量随条件骨干变化的差值，其解释结合四臂绝对风险、两个D和source方向。某个控制较弱也可能放大I。OM16的8条历史训练来自Linux/A6000，其余24条来自本轮Windows/4060。D_M、观察器下M/A比较BACKBONE_O及I同时包含这一平台路径差异，D_A及pooling下M/A比较BACKBONE_P的双方均在本轮本机训练。跨记录M/A比较的范围限于固定局部Mamba前端和共同未来Flow的本矩阵。'
    new_scope = 'I描述状态推断增量随条件骨干变化的差值，其解释结合四臂绝对风险、两个D和source方向。某个控制较弱也可能放大I。OM16的8条历史训练来自Linux/A6000，PM16的8条来自本轮Windows/4060。OA16的HUST两条在本机完成，其余三域迁移至服务器，其中RWTH3407含本机前100更新及跨平台INTENT恢复。PA16的8条在服务器训练。D_M、BACKBONE_P和I包含平台路径混杂，D_A与BACKBONE_O在HUST也含该差异，RWTH3407另保留混合轨迹。跨记录M/A比较的范围限于固定局部Mamba前端和共同未来Flow的本矩阵。'
    old_canonical = '本机build恢复canonical state，P初态映射继续使用固定独立key的本机初始化。'
    new_canonical = '各新增训练环境恢复同一observer canonical state。P分支另通过认证的未训练Windows CPU四张量projection归档恢复跨CPU初值，并核对原8项完整初值hash。'
    old_count = 'canonical恢复支持公共初值逐位匹配。8条旧OM16训练与24条新增训练仍分别来自Linux/A6000/cu128和Windows/4060/cu126，初始化认证与训练环境范围分别保留。'
    new_count = f"canonical恢复支持公共初值逐位匹配。24条新增轨迹的实际构成为Windows完整轨迹{counts['new_local_only']}条、Linux完整轨迹{counts['new_server_only']}条、跨平台续训{counts['new_cross_platform']}条，8条OM16沿历史认证归档复用。训练轨迹和selected验证来源见执行平台补充。"
    replacements = [(old_scope, new_scope), (old_canonical, new_canonical), (old_count, new_count)]
    revised = original
    for old, new in replacements:
        assert revised.count(old) == 1, 'FROZEN_REPORT_RUNTIME_TEXT_CHANGED_REQUIRES_REVIEW'
        revised = revised.replace(old, new, 1)
    assert [line for line in original.splitlines() if line.startswith('|')] == [line for line in revised.splitlines() if line.startswith('|')]
    restored = revised
    for old, new in replacements:
        restored = restored.replace(new, old, 1)
    assert restored == original, 'STATISTICAL_REPORT_CONTENT_CHANGED'
    return revised.rstrip()+'\n\n'+MARKER+'\n\n'+review


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(text, encoding='utf-8', newline='\n')
    temporary.replace(path)


def _resume_transaction(path):
    transaction = c.read(path)
    for output in transaction['files']:
        target = c.ROOT/output['path']
        expected = hashlib.sha256(output['text'].encode('utf-8')).hexdigest()
        if target.exists() and c.sha(target) == expected:
            continue
        assert (c.sha(target) if target.exists() else None) == output['original_sha256'], 'RUNTIME_REPORT_CONCURRENT_CHANGE'
        _atomic_text(target, output['text'])
    complete_path = c.PUBLIC/'COMPLETE.json'
    current = c.sha(complete_path)
    expected = hashlib.sha256(transaction['complete_text'].encode('utf-8')).hexdigest()
    assert current in (transaction['original_complete_sha256'], expected), 'CORE_COMPLETE_CONCURRENT_CHANGE'
    if current != expected:
        _atomic_text(complete_path, transaction['complete_text'])
    transaction['status'] = 'COMPLETE'
    c.write(path, transaction)
    return dict(status='RUNTIME_REPORT_POSTPROCESS_COMPLETE', counts=transaction['counts'],
        manifest_sha256=c.sha(c.PUBLIC/MANIFEST_NAME), final_report_sha256=c.sha(c.REPORT/'FINAL_RESEARCH_ANSWER.md'))


def postprocess(manifest_path=None, source_bindings=None):
    """Apply runtime facts after core completion, leaving all statistical tables intact."""
    transaction_path = c.PRIVATE/TRANSACTION_NAME
    if transaction_path.exists():
        c.verify_lock()
        c.verify_source_seal()
        transaction = c.read(transaction_path)
        assert transaction['scientific_lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        assert transaction['postprocessor_sha256'] == c.sha(Path(__file__))
        return _resume_transaction(transaction_path)
    complete_path = c.PUBLIC/'COMPLETE.json'
    if not complete_path.exists():
        raise RuntimeError('CORE_COMPLETE_REQUIRED_FOR_RUNTIME_REPORT')
    complete = c.read(complete_path)
    assert complete['status'] == 'COMPLETE_VERIFIED' and complete['core_evaluation_units'] == 32
    assert complete['new_training_completed'] == 24 and complete['reused_units'] == 8
    c.verify_lock()
    c.verify_source_seal()
    manifest = c.read(manifest_path or c.PRIVATE/'RUNTIME_EXECUTION_MANIFEST.json')
    registered = validate_manifest(manifest, final=True)
    for row in manifest['units']:
        receipt = c.read(c.PUBLIC/'evaluation_receipts'/(row['name']+'.json'))
        assert receipt['selected_checkpoint_sha256'] == row['selected_checkpoint_sha256']
        assert receipt['reused_archives'] == (row['action'] == 'reuse')
        if row['action'] == 'new_train':
            fit = c.read(c.PUBLIC/'fits'/(row['name']+'.json'))
            assert fit['selected_update'] == row['selected_update'] and fit['successful_updates'] == row['successful_updates']
            assert fit['build']['initial_state_sha256'] == row['initial_state_sha256']
            assert receipt['maximum_restored_all_prediction_encoded_difference'] == row['evaluation']['max_abs_difference']
        else:
            binding = c.read(c.PRIVATE/'REUSE_BINDINGS.json')[row['name']]
            fit = c.read(binding['fit_receipt_path'])
            assert fit['selected_update'] == row['selected_update'] and fit['successful_updates'] == row['successful_updates']
            assert fit['build']['initial_state_sha256'] == row['initial_state_sha256']
    source_costs = [read_source_costs(name, (source_bindings or {}).get(name)) for name in registered]
    assert all(row['status'] != 'CONFLICTING_STEP_RECORDS' for row in source_costs)
    public_manifest = deepcopy(manifest)
    public_manifest['source_cost_accounting'] = source_costs
    public_manifest['postprocessor_sha256'] = c.sha(Path(__file__))
    public_manifest['scientific_statistics_modified'] = False
    _public_metadata_only(public_manifest)
    review, counts = render_runtime_review(public_manifest, source_costs)
    report_path = c.REPORT/'FINAL_RESEARCH_ANSWER.md'
    core_report = next(row for row in complete['outputs'] if row['path'] == report_path.relative_to(c.ROOT).as_posix())
    assert c.sha(report_path) == core_report['sha256'], 'CORE_REPORT_IDENTITY_CHANGED'
    original_report = report_path.read_text(encoding='utf-8')
    assert MARKER not in original_report
    revised = _revise_frozen_template(original_report, public_manifest, review)
    manifest_text = json.dumps(public_manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n'
    proposed = [(report_path, revised), (c.PUBLIC/MANIFEST_NAME, manifest_text), (c.REPORT/REVIEW_NAME, '# 实际运行平台补充\n\n'+review)]
    allowed = {path.relative_to(c.ROOT).as_posix() for path, _ in proposed}
    for output in complete['outputs']:
        path = c.ROOT/output['path']
        if output['path'] not in allowed:
            assert c.sha(path) == output['sha256'], 'CORE_OUTPUT_CHANGED_'+output['path']
    updates = {path.relative_to(c.ROOT).as_posix(): hashlib.sha256(text.encode('utf-8')).hexdigest() for path, text in proposed}
    updated_complete = deepcopy(complete)
    updated_complete['outputs'] = [dict(path=row['path'], sha256=updates.pop(row['path'], row['sha256'])) for row in complete['outputs']]
    updated_complete['outputs'].extend(dict(path=name, sha256=digest) for name, digest in updates.items())
    updated_complete['runtime_reporting_supplement'] = dict(status='APPLIED',
        original_complete_sha256=c.sha(complete_path), original_report_sha256=c.sha(report_path),
        postprocessor_sha256=c.sha(Path(__file__)), statistical_tables_preserved=True)
    transaction = dict(status='PREPARED', counts=counts,
        scientific_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        postprocessor_sha256=c.sha(Path(__file__)),
        original_complete_sha256=c.sha(complete_path),
        complete_text=json.dumps(updated_complete, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n',
        files=[dict(path=path.relative_to(c.ROOT).as_posix(), original_sha256=c.sha(path) if path.exists() else None, text=text) for path, text in proposed])
    c.write(transaction_path, transaction)
    return _resume_transaction(transaction_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    print(json.dumps(postprocess(args.manifest), ensure_ascii=False))
