"""Bounded audit of one registered relocation and final local delivery.

Check only the retained 40 backup files, 1936 preregistered COMMIT hashes and
36 saved INTENT payloads of the affected source fit. No model or optimizer is
constructed; no optimizer replay, prediction or RAW array decoding is run.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multiprefix_loss_attribution import common as c
from scripts.causal_delta_bridge.common import public_guard

UNIT = 'MATR_O-AUX-ANCHOR_seed3407'
torch.set_num_threads(2)


def require(value, code):
    if not value:
        raise AssertionError(code)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def relative_file(root, relative):
    path = PurePosixPath(relative)
    require(not path.is_absolute() and '..' not in path.parts
            and relative == path.as_posix() and '\\' not in relative and ':' not in relative,
            'REGISTERED_RELATIVE_PATH_INVALID')
    resolved = (Path(root) / Path(path.as_posix())).resolve()
    require(resolved.is_relative_to(Path(root).resolve()) and resolved.is_file(),
            'REGISTERED_ENTITY_MISSING_OR_OUTSIDE_SCOPE')
    return resolved


def check_saved_recovery(lock, lock_sha):
    root = c.PRIVATE / 'fits' / UNIT
    operation_path = c.PRIVATE / 'operations/PLANNED_RELOCATION.json'
    operation = c.read(operation_path)
    unit = next(row for row in c.units() if row['name'] == UNIT)
    require(operation['unit'] == unit and operation['status'] == 'SAME_TRAJECTORY_RECOVERY_COMPLETED'
            and operation['lock_sha256'] == lock_sha and operation['last_committed_attempt'] == 1936,
            'PLANNED_RELOCATION_IDENTITY')
    require(operation['old_gpu'] == 6 and operation['new_gpu'] == 7
            and operation['new_initialization_training'] is False
            and operation['new_successful_updates'] == operation['new_unique_training_trajectories'] == 0
            and operation['maximum_unpersisted_training_batch_recomputation'] == 1
            and operation['maximum_incomplete_validation_recomputation'] == 1,
            'PLANNED_RELOCATION_BUDGET_OR_FLAGS')
    files = operation['copied_files']
    snapshots = {'last.pt', 'selected.pt', 'history.json', 'BEGIN.json'}
    expected_backups = {'planned_relocation_backup/snapshot/' + name for name in snapshots}
    expected_backups |= {f'planned_relocation_backup/journal/{number:07d}.pt' for number in range(1901, 1937)}
    require(len(files) == 40 and {row['backup'] for row in files} == expected_backups,
            'PRE_RELOCATION_BACKUP_MANIFEST')
    copies = {}
    for row in files:
        require(set(row) == {'backup', 'original', 'sha256'}, 'BACKUP_MANIFEST_ENTRY_SCHEMA')
        backup = relative_file(root, row['backup'])
        require(c.sha(backup) == row['sha256'], 'PERSISTED_BACKUP_SHA_MISMATCH')
        expected_original = (row['backup'].removeprefix('planned_relocation_backup/snapshot/')
            if '/snapshot/' in row['backup'] else row['backup'].removeprefix('planned_relocation_backup/'))
        require(row['original'] == expected_original, 'BACKUP_TO_ORIGINAL_BINDING')
        copies[row['original']] = backup
    require(c.sha(copies['last.pt']) == operation['last_checkpoint_sha256'], 'BACKUP_LAST_CHECKPOINT_SHA')
    pause_path = root / 'planned_relocation_backup/operation_at_pause.json'
    pause = c.read(pause_path)
    require(pause['unit'] == unit and pause['lock_sha256'] == lock_sha
            and pause['copied_files'] == files
            and pause['pre_relocation_commit_sha256'] == operation['pre_relocation_commit_sha256']
            and pause['last_checkpoint_sha256'] == operation['last_checkpoint_sha256']
            and pause['last_committed_attempt'] == 1936, 'PAUSE_RECORD_BINDING')
    commits = operation['pre_relocation_commit_sha256']
    require(set(commits) == {f'{number:07d}.json' for number in range(1, 1937)},
            'PRE_RELOCATION_COMMIT_PREFIX_RANGE')
    # Only this explicitly registered source unit's prefix is hashed.
    for name, expected in commits.items():
        require(c.sha(relative_file(root / 'steps', name)) == expected,
                'PRE_RELOCATION_COMMIT_PREFIX_SHA_CHANGED')
    checkpoint = torch.load(copies['last.pt'], map_location='cpu', weights_only=False)
    initial = lock['initializations']['3407']['initial_state_sha256']
    require(checkpoint['unit'] == unit and checkpoint['lock_sha256'] == lock_sha
            and checkpoint['initial_state_sha256'] == initial, 'BACKUP_CHECKPOINT_EXECUTION_IDENTITY')
    state = checkpoint['state']
    require(state['update'] == state['attempt'] == state['last_validated'] == 1900
            and checkpoint['scaler'] == {} and len(state['history']) == 19,
            'BACKUP_CHECKPOINT_1900')
    optimizer_steps = [float(value['step']) for value in checkpoint['optimizer']['state'].values() if 'step' in value]
    require(optimizer_steps and max(optimizer_steps) == 1900
            and all(0 <= value <= 1900 for value in optimizer_steps), 'BACKUP_OPTIMIZER_COUNTER_SCHEMA')
    require(set(checkpoint['rng']) == {'python', 'numpy', 'torch', 'cuda'}, 'BACKUP_RNG_SCHEMA')
    history = c.read(copies['history.json'])
    begin = c.read(copies['BEGIN.json'])
    require(state['history'] == history and len(history) == 19
            and begin['unit'] == unit and begin['lock_sha256'] == lock_sha
            and begin['build']['initial_state_sha256'] == initial,
            'BACKUP_HISTORY_BEGIN_AND_INITIALIZATION')
    require(c.sha(root / 'BEGIN.json') == c.sha(copies['BEGIN.json']), 'BEGIN_CHANGED_DURING_RECOVERY')
    gradient_names = None
    previous_attempt, previous_update = 1900, 1900
    for number in range(1901, 1937):
        saved = copies[f'journal/{number:07d}.pt']
        payload = torch.load(saved, map_location='cpu', weights_only=False)
        nxt, record = payload['next_state'], payload['record']
        require(payload['previous_attempt'] == previous_attempt and payload['finite'] is True
                and nxt['attempt'] == nxt['update'] == number
                and record['attempt'] == record['update'] == number
                and record['gradient_finite'] is True, 'SAVED_INTENT_CONTINUOUS_UPDATE_CHAIN')
        require(nxt['last_validated'] == 1900 and nxt['history'] == history
                and nxt['update'] == previous_update + 1,
                'SAVED_INTENT_NO_HIDDEN_VALIDATION_OR_EXTRA_UPDATE')
        require(record['auxiliary_cutoff'] == (40, 60, 80)[previous_update % 3],
                'SAVED_INTENT_ORIGINAL_CUTOFF_SCHEDULE')
        commit = c.read(root / 'steps' / f'{number:07d}.json')
        require(commit['gradient_intent_sha256'] == c.sha(saved), 'SAVED_INTENT_TO_COMMIT_SHA')
        require({key: value for key, value in commit.items() if key != 'gradient_intent_sha256'} == record,
                'SAVED_INTENT_TO_ORIGINAL_COMMIT_CONTENT')
        names = [name for name, _ in payload['gradients']]
        require(bool(names) and len(names) == len(set(names))
                and set(names) <= set(checkpoint['model']), 'SAVED_GRADIENT_PARAMETER_NAMES')
        if gradient_names is None:
            gradient_names = names
        require(names == gradient_names, 'SAVED_GRADIENT_PARAMETER_ORDER')
        previous_attempt, previous_update = number, number
        del payload
    require(previous_attempt == previous_update == 1936, 'SAVED_INTENT_CHAIN_END')
    del checkpoint
    expected_recovery = dict(materialized=36, original_pending=0, physical_pending_step_state='NOT_APPLICABLE')
    recovery_path = root / 'RECOVERY_ACCOUNTING.json'
    receipt_path = c.PUBLIC / 'fits' / (UNIT + '.json')
    receipt = c.read(receipt_path)
    require(c.read(recovery_path) == operation['recovery'] == receipt['recovery'] == expected_recovery,
            'FINAL_RECOVERY_ACCOUNTING')
    require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
            and receipt['successful_updates'] == receipt['attempts'] == 2900
            and receipt['selected_update'] == 1900 and receipt['lock_sha256'] == lock_sha
            and receipt['build']['initial_state_sha256'] == initial
            and c.sha(receipt_path) == operation['source_receipt_sha256'], 'FINAL_SOURCE_FIT_IDENTITY')
    for filename, field in (('selected.pt', 'selected_checkpoint_sha256'),
                            ('last.pt', 'resume_checkpoint_sha256'),
                            ('history.json', 'history_sha256'),
                            ('source_validation.npz', 'validation_archive_sha256')):
        require(c.sha(root / filename) == receipt[field], 'FINAL_SOURCE_CORE_SHA')
    require(c.sha(root / 'selected.pt') == c.sha(copies['selected.pt']),
            'REGISTERED_SELECTED_1900_WEIGHT_CHANGED')
    final_history = c.read(root / 'history.json')
    require(final_history[:19] == history and len(final_history) == 29,
            'FINAL_HISTORY_PRESERVES_PRE_RELOCATION_PREFIX')
    progress_path = c.PUBLIC / 'LOCAL_SOURCE_DELIVERY_PROGRESS.json'
    progress = c.read(progress_path)
    checked = progress['units'][UNIT]
    require(progress['status'] == 'PASS_ALL24_NEW_SOURCE_CORE_ARTIFACTS'
            and progress['new_source_fits_verified'] == len(progress['units']) == 24
            and progress['lock_sha256'] == lock_sha
            and checked['status'] == 'PASS_CORE_ARTIFACTS_AND_RECEIPT_ACCOUNTING'
            and checked['source_receipt_sha256'] == c.sha(receipt_path)
            and checked['successful_updates'] == 2900 and checked['selected_update'] == 1900,
            'LOCAL_CORE_AUDIT_PASS_IDENTITY')
    return dict(operation=operation, initial=initial, backup_manifest_sha256=canonical_sha(files),
        commit_manifest_sha256=canonical_sha(commits), private_operation_sha256=c.sha(operation_path),
        pause_record_sha256=c.sha(pause_path), recovery_sha256=c.sha(recovery_path),
        source_receipt_sha256=c.sha(receipt_path), source_progress_sha256=c.sha(progress_path))


def check_controller_resolution(operation):
    failed_path = c.PUBLIC / 'resolved_incidents/PLANNED_RELOCATION_DRIVER_EXIT.json'
    resolution_path = c.PUBLIC / 'resolved_incidents/PLANNED_RELOCATION_RESOLUTION.json'
    failed, resolution = c.read(failed_path), c.read(resolution_path)
    require(failed['status'] == 'FAILED_RETAINED' and failed['exception_type'] == 'RuntimeError'
            and c.sha(failed_path) == operation['original_driver_failure_sha256'],
            'ORIGINAL_CONTROLLER_FAILURE_NOT_RETAINED')
    require(resolution['status'] == 'SAME_TRAJECTORY_RECOVERY_COMPLETED'
            and resolution['unit'] == operation['unit']
            and resolution['original_driver_failure_sha256'] == c.sha(failed_path)
            and resolution['private_operation_sha256'] == c.sha(c.PRIVATE / 'operations/PLANNED_RELOCATION.json')
            and resolution['planned_training_interruptions'] == 1
            and resolution['new_successful_updates'] == resolution['new_unique_training_trajectories'] == 0
            and resolution['physical_optimizer_replay_steps'] == 36
            and resolution['recovery'] == operation['recovery']
            and resolution['pre_relocation_commit_hashes_retained'] == 1936
            and resolution['pre_relocation_complete_checkpoint_and_INTENT_copies_retained'] is True
            and resolution['all24_source_receipts_present_before_pipeline_continuation'] is True
            and resolution['cross_gpu_bitwise_training_trajectory_independently_proven'] is False,
            'PLANNED_CONTROLLER_RESOLUTION_IDENTITY')
    require(not (c.PUBLIC / 'PIPELINE_FAILURE.json').exists()
            and not list((c.PUBLIC / 'failures').glob('*.json')), 'UNRESOLVED_CURRENT_PIPELINE_FAILURE')
    events_path = c.PRIVATE / 'SCHEDULER_EVENTS_train.json'
    events = c.read(events_path)
    starts = [event for event in events if event.get('unit') == UNIT and event['event'] == 'START']
    exits = [event for event in events if event['event'] == 'EXIT' and event['returncode'] != 0]
    require(len(starts) == len(exits) == 1 and starts[0]['pid'] == operation['old_pid']
            and starts[0]['gpu'] == exits[0]['gpu'] == operation['old_gpu']
            and exits[0]['unit'] == UNIT and exits[0]['returncode'] == -15
            and starts[0]['unix'] <= operation['started_unix'] <= exits[0]['unix'],
            'ONE_PLANNED_SIGTERM_IN_ORIGINAL_SCHEDULER')
    continuation = c.read(c.PRIVATE / 'operations/PIPELINE_CONTINUATION.json')
    require(continuation['status'] == 'STARTED_AFTER_ALL24_SOURCE_FITS', 'SOURCE_SEALED_PIPELINE_CONTINUATION')
    return dict(original_controller_failure_sha256=c.sha(failed_path),
        controller_resolution_sha256=c.sha(resolution_path), scheduler_events_sha256=c.sha(events_path))


def check_final_delivery(lock_sha):
    c.verify_source_seal()
    complete_path = c.PUBLIC / 'COMPLETE.json'
    complete = c.read(complete_path)
    require(complete['status'] == 'COMPLETE_VERIFIED' and complete['new_training_completed'] == 24
            and complete['reused_units'] == 16 and complete['core_evaluation_units'] == 40
            and complete['failed_training'] == complete['unstarted_authorized_training'] == 0
            and complete['lock_sha256'] == lock_sha and complete['target_used_for_selection'] is False,
            'FINAL_COMPLETE_IDENTITY')
    seen = set()
    for row in complete['outputs']:
        require(set(row) == {'path', 'sha256'} and row['path'] not in seen, 'COMPLETE_OUTPUT_MANIFEST')
        path = relative_file(c.ROOT, row['path'])
        require(path.is_relative_to(c.PUBLIC.resolve()) or path.is_relative_to(c.REPORT.resolve()),
                'COMPLETE_OUTPUT_OUTSIDE_PUBLIC_REPORT_SCOPE')
        require(c.sha(path) == row['sha256'], 'COMPLETE_OUTPUT_SHA_CHANGED')
        seen.add(row['path'])
    require(bool(seen), 'EMPTY_COMPLETE_OUTPUT_MANIFEST')
    delivery_path = c.PUBLIC / 'LOCAL_DELIVERY_VERIFICATION.json'
    delivery = c.read(delivery_path)
    require(delivery['status'] == 'PASS' and delivery['lock_sha256'] == lock_sha
            and delivery['new_source_fits_verified'] == 24 and delivery['reused_core_units'] == 16
            and delivery['core_evaluation_units'] == 40
            and delivery['new_core_prediction_archives_SHA_verified'] == 80
            and delivery['new_prediction_archives_with_embedded_scaler_query'] == 48
            and delivery['byte_identical_reused_prediction_archives'] == 32
            and delivery['server_COMPLETE_sha256'] == c.sha(complete_path)
            and delivery['verifier_sha256'] == c.sha(c.REPORT / 'LOCAL_DELIVERY_CHECK.py')
            and delivery['new_model_forwards'] == delivery['new_optimizer_calls'] == 0,
            'FINAL_LOCAL_DELIVERY_PASS_IDENTITY')
    require(c.sha(c.PRIVATE / 'LOCAL_CORE_FILE_INDEX.json') == delivery['private_core_file_index_sha256'],
            'FINAL_LOCAL_CORE_INDEX_SHA')
    bridge_path = c.PRIVATE / 'LOCAL_BRIDGE_COMPLETE.json'
    bridge = c.read(bridge_path)
    require(bridge['status'] == 'ALL_COMPLETED_UNIT_ARCHIVES_LOCAL'
            and bridge['fits'] == 24 and bridge['evaluations'] == 40
            and bridge['private_fit_and_evaluation_entities_retained'] is True
            and bridge['diagnostics_or_cutoff_transfers'] == 0
            and bridge['complete_receipt_sha256'] == c.sha(complete_path),
            'FINAL_LOCAL_BRIDGE_COMPLETE_IDENTITY')
    return dict(complete_receipt_sha256=c.sha(complete_path), complete_output_files_SHA_verified=len(seen),
        complete_outputs_view='immutable_server_original;not_a_sanitized_publication_view',
        public_view_sanitization_verified_by_this_check=False,
        local_delivery_verification_sha256=c.sha(delivery_path), local_bridge_complete_sha256=c.sha(bridge_path),
        local_core_index_sha256=delivery['private_core_file_index_sha256'],
        successful_updates=complete['successful_updates'])


def main():
    lock = c.verify_lock()
    lock_sha = c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    # All new source fits must already be sealed before any completion receipt.
    c.verify_source_seal()
    recovery = check_saved_recovery(lock, lock_sha)
    resolution = check_controller_resolution(recovery.pop('operation'))
    delivery = check_final_delivery(lock_sha)
    result = dict(status='PASS', lock_sha256=lock_sha,
        planned_relocations=1, resolved_controller_RuntimeErrors=1, unresolved_current_failures=0,
        new_unique_training_trajectories_from_relocation=0, new_logical_optimizer_updates_from_relocation=0,
        additional_physical_optimizer_replay_steps=36, source_fit_successful_updates=2900,
        source_fit_selected_update=1900, copied_backup_files_SHA_verified=40,
        retained_pre_relocation_COMMIT_files_SHA_verified=1936,
        retained_pre_relocation_gradient_INTENT_files_SHA_verified=36,
        saved_INTENT_payload_links_checked=36, backup_checkpoint_update=1900,
        original_pending_INTENTs=0, maximum_unpersisted_training_batch_recomputation=1,
        maximum_incomplete_validation_recomputation=1,
        cross_gpu_bitwise_full_training_trajectory_independently_proven=False,
        optimizer_replay_executed_by_this_check=False, checkpoint_payloads_decoded_by_this_check=1,
        model_forwards=0, optimizer_constructors=0, optimizer_steps=0,
        prediction_arrays_decoded=0, RAW_cache_archives_decoded=0,
        scope='one_registered_source_fit_and_finite_COMPLETE_outputs;no_matrix_wide_step_reaudit',
        verifier_sha256=c.sha(Path(__file__)), **recovery, **resolution, **delivery)
    public_guard(result)
    c.write(c.PUBLIC / 'FINAL_EXECUTION_VERIFICATION.json', result)
    lines = [
        '# 最终执行与迁移恢复复核', '',
        '**结论：本轮执行交付核验通过。** 24次新增训练、16个复用单元和40个核心评价均已完成；本地80份预测档案的身份与支持验收、完整桥接和服务器COMPLETE有限输出清单均已通过。该结论是执行与工件完整性结论，置信度高；模型收益及机制解释另见研究主报告。', '',
        '## 有界迁移证据', '',
        '仅检查MATR的A-only、seed3407这一登记单元。计划迁移前保留的40个文件全部匹配登记SHA，包括update1900的完整last/selected快照、历史、BEGIN及36个1901–1936梯度INTENT。该单元迁移前1–1936的1936份COMMIT逐文件SHA均匹配登记；36个INTENT的previous_attempt、next_state、COMMIT内容及梯度参数顺序连续，且原初始化和执行锁一致。此处未将单元检查扩展到全矩阵逐步日志。', '',
        '最终receipt与本地核心验收均确认：该单元完成2900次正式成功更新，选择update1900；恢复账为materialized=36、original_pending=0。备份选中权重与最终选中权重SHA一致，原历史前缀和BEGIN得到保留。', '',
        '## 异常与计算成本', '',
        '1次计划SIGTERM导致原controller记录RuntimeError；原始失败文件保留于resolved_incidents，SHA与迁移操作及resolution一致。调度事件保留恰1次对应的非零退出（-15）；全部24份source训练receipt到齐后继续原流程。当前未解决的pipeline/训练失败为0。', '',
        '**迁移额外新增逻辑更新为0，额外物理优化器重放为36次。** 这36次恢复已有梯度INTENT，不计为新增独立训练轨迹；正式训练总更新仍按40单元主账中的24个新增训练统计。未持久化训练batch与未完成验证的可能重新计算上界各为1，本报告不把该上界解释为已测得的实际次数。', '',
        '完整快照、INTENT与COMMIT的保存和哈希链加强了恢复身份与连续性证据，但本检查未执行优化器重放、未重建模型或梯度前向，也没有证明跨GPU的完整数值轨迹逐位相同。', '',
        '## 最终交付凭据', '',
        f"- 正式新增成功更新合计：{delivery['successful_updates']}，预算上限96000。",
        f"- COMPLETE有限输出列表：{delivery['complete_output_files_SHA_verified']}个文件，全部SHA匹配。",
        '- LOCAL_DELIVERY_VERIFICATION：PASS；24个新fit、16个复用、40个eval及80个预测档案。',
        '- LOCAL_BRIDGE_COMPLETE：完成；24个fit和40个eval实体已保存本地，诊断/cutoff传输为0。',
        f"- 执行锁SHA：`{lock_sha}`。",
        f"- COMPLETE SHA：`{delivery['complete_receipt_sha256']}`。",
        f"- 本地交付验收SHA：`{delivery['local_delivery_verification_sha256']}`。",
        f"- 本地桥完成凭据SHA：`{delivery['local_bridge_complete_sha256']}`。",
        f"- 私有迁移操作SHA：`{recovery['private_operation_sha256']}`。",
        f"- 原controller失败SHA：`{resolution['original_controller_failure_sha256']}`。",
        f"- 原异常解决凭据SHA：`{resolution['controller_resolution_sha256']}`。", '',
        '## 原始执行视图与公开视图', '',
        '上述COMPLETE哈希核验针对服务器原始执行视图。原P0执行日志包含私人执行路径，因此原始P0与其COMPLETE绑定文件须原样保留；完整性通过不代表该原始视图已满足公开脱敏要求。若后续生成公开脱敏视图，应另存原始文件到公开文件的映射收据，不能改写科学锁、原P0、原COMPLETE或训练评价数值。本检查未验收后续脱敏视图。', '',
        '完整权重、optimizer/RNG、标签、mask和梯度INTENT保留于授权本地。本补充报告及其聚合验收JSON仅含计数、哈希和检查范围。本检查新增训练0、模型前向0、优化器构建/更新0、预测或RAW数组解码0。', '']
    text = '\n'.join(lines)
    public_guard(text)
    (c.REPORT / 'FINAL_EXECUTION_REVIEW.md').write_text(text, encoding='utf-8', newline='\n')
    print('FINAL_EXECUTION_PASS BACKUPS40 COMMITS1936 INTENTS36 LOGICAL_EXTRA0 PHYSICAL_REPLAY36', flush=True)
    return result


if __name__ == '__main__':
    main()
