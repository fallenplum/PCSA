"""Prepare a separate E02 interface amendment; preserve original registrations.

No fitting, commits, pushes or mutation of old experiment artifacts occurs.
The original N46 lock is immutable.  Completed original core fits retain their
original lock identity and can only be accepted through the explicit registry.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import prepare_n46 as p
import n46_common as c

OLD_COMMIT = 'f1b88af1e265cdd304048c89f69c4dbd3fdf77eb'
OLD_LOCK = ROOT / 'configs/N46_EXECUTION_LOCK.json'
OLD_RECEIPT = ROOT / 'report/n46/EXECUTION_REMOTE_RECEIPT.json'
NEW_LOCK = ROOT / 'configs/N46_E02_EXECUTION_LOCK.json'
AMENDMENT = ROOT / 'report/n46/N46_E02_ENGINEERING_AMENDMENT.json'
EQUIVALENCE = ROOT / 'report/n46/N46_E02_EQUIVALENCE.json'
ALLOWED_CHANGED = {
    'scripts/n46_common.py', 'scripts/run_n46.py',
    'scripts/finalize_n46.py', 'scripts/verify_n46_delivery.py',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def blob(path):
    return p.git('show', f'{OLD_COMMIT}:{path}').stdout


def node(tree, name):
    return next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)


def equal(a, b):
    return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)


def unchanged_core(parent):
    changes = [path for path, h in parent['source_sha256'].items() if p.sha(ROOT / path) != h]
    assert set(changes) <= ALLOWED_CHANGED, ('UNEXPECTED_E02_REGISTERED_SOURCE_CHANGE', changes)
    old_common = ast.parse(blob('scripts/n46_common.py').decode('utf-8-sig'))
    new_common = ast.parse((ROOT / 'scripts/n46_common.py').read_text(encoding='utf-8-sig'))
    names = ('seed', 'load_task', 'TensorSplit', 'ControlArm', 'build', 'query_grid',
             'metric_rows', 'summarize', 'diagnostics', 'evaluate', 'verify_task_lock')
    checks = {f'common.{name}': equal(node(old_common, name), node(new_common, name)) for name in names}
    old_forward, new_forward = copy.deepcopy(node(old_common, 'forward')), copy.deepcopy(node(new_common, 'forward'))
    assert isinstance(old_forward.body[0], ast.If) and isinstance(new_forward.body[0], ast.If)
    # Only the first SOH-only dispatch branch is amended.  All FE and eight
    # core dispatch expressions must remain exactly identical as ASTs.
    old_forward.body = old_forward.body[1:]
    new_forward.body = new_forward.body[1:]
    checks['common.forward_except_SOH_only_dispatch'] = equal(old_forward, new_forward)
    old_soh = node(old_common, 'SOHMLP')
    new_soh = node(new_common, 'SOHMLP')
    checks['SOHMLP.initialization'] = equal(node(old_soh, '__init__'), node(new_soh, '__init__'))
    new_signature = [x.arg for x in node(new_soh, 'forward').args.args]
    assert new_signature == ['self', 'physical', 'encoded_soh_prefix'], ('UNEXPECTED_PREFIX_SIGNATURE', new_signature)
    old_runner = ast.parse(blob('scripts/run_n46.py').decode('utf-8-sig'))
    new_runner = ast.parse((ROOT / 'scripts/run_n46.py').read_text(encoding='utf-8-sig'))
    for name in ('rng_state', 'restore_rng', 'atomic_torch', 'cpu_state', 'parameter_groups', 'optimize_losses'):
        checks[f'runner.{name}'] = equal(node(old_runner, name), node(new_runner, name))
    def epoch_loop(tree):
        fit = node(tree, 'fit')
        return next(n for n in ast.walk(fit) if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == 'epoch')
    checks['runner.training_epoch_loop'] = equal(epoch_loop(old_runner), epoch_loop(new_runner))
    for path, h in parent['source_sha256'].items():
        if path.startswith('src/models/n46_prefix_response/'):
            checks[path] = p.sha(ROOT / path) == h
    assert all(checks.values()), ('E02_MUST_NOT_CHANGE_CORE_MATHEMATICS_OR_TRAINING', checks)
    return {'status': 'PASS', 'registered_sources_changed': sorted(changes),
            'allowed_source_changes': sorted(ALLOWED_CHANGED), 'AST_or_bytes_checks': checks,
            'prefix_only_signature': new_signature,
            'limitation': 'Unchanged AST/bytes proves unchanged inspected implementation, not a prediction/generalization guarantee.'}


def source_diff(parent):
    chunks = []
    source_paths = set(parent['source_sha256'])
    source_paths.update(q.relative_to(ROOT).as_posix() for q in (ROOT / 'scripts').glob('*n46*.py'))
    source_paths.update(q.relative_to(ROOT).as_posix() for q in (ROOT / 'tests').glob('*n46*.py'))
    changed = []
    for path in sorted(source_paths):
        before = p.git('show', f'{OLD_COMMIT}:{path}', check=False)
        old_bytes = before.stdout if before.returncode == 0 else b''
        new_bytes = (ROOT / path).read_bytes()
        if old_bytes == new_bytes:
            continue
        old = old_bytes.decode('utf-8-sig')
        new = new_bytes.decode('utf-8-sig')
        changed.append(path)
        chunks.append(''.join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                      fromfile=('a/' + path) if before.returncode == 0 else '/dev/null', tofile='b/' + path)))
    text = '\n'.join(chunks)
    return {'base_git_commit': OLD_COMMIT, 'scope': 'Source/config files only; no result/score diffs',
            'changed_paths': changed, 'utf8_bytes': len(text.encode('utf-8')),
            'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(), 'patch': text}


def prior_completed(parent_hash, variants):
    rows = []
    for path in sorted((ROOT / 'results/n46/S').glob('*/*/seed2024/DONE.json')):
        done = read(path)
        if done['lock_sha256'] != parent_hash:
            continue
        variant = path.parents[2].name
        assert variant in variants, ('OLD_LOCK_NONCORE_RESULT_NOT_ACCEPTED', str(path))
        manifest = read(path.parent / 'run_manifest.json')
        assert manifest['status'] == 'COMPLETE'
        for name, h in done['artifact_sha256'].items():
            assert p.sha(path.parent / name) == h, ('OLD_COMPLETION_ARTIFACT_CHANGED', str(path), name)
        rows.append({'variant': variant, 'task': manifest['task'], 'seed': manifest['seed'],
                     'run_manifest': (path.parent / 'run_manifest.json').relative_to(ROOT).as_posix(),
                     'manifest_sha256': p.sha(path.parent / 'run_manifest.json'),
                     'done': path.relative_to(ROOT).as_posix(), 'done_sha256': p.sha(path),
                     'original_lock_sha256': parent_hash,
                     'selected_state_sha': done.get('selected_state_sha'),
                     'new_fit_or_relabelled_as_E02': False})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-before-e02-training', action='store_true')
    args = parser.parse_args()
    parent_hash = p.sha(OLD_LOCK)
    assert p.git('branch', '--show-current').stdout.decode().strip() == p.BRANCH, 'WRONG_EXPERIMENT_BRANCH'
    assert blob('configs/N46_EXECUTION_LOCK.json') == OLD_LOCK.read_bytes(), 'ORIGINAL_LOCK_MUTATED'
    old_receipt = read(OLD_RECEIPT)
    assert old_receipt['remote_verified'] is True and old_receipt['lock_sha256'] == parent_hash
    assert old_receipt['registration_commit'] == OLD_COMMIT
    assert c.LOCK == NEW_LOCK, 'COMMON_MUST_SELECT_SEPARATE_E02_LOCK'
    assert not list((ROOT / 'results/n46/S/SOH_MLP').rglob('run_manifest.json')), 'SOH_MLP_ALREADY_FORMALLY_STARTED'
    if NEW_LOCK.exists() and not args.refresh_before_e02_training:
        raise RuntimeError('E02 lock already exists; original lock is never overwritten. Use refresh only before any E02 formal run.')
    for path in (ROOT / 'results/n46/S').glob('*/*/seed2024/run_manifest.json'):
        manifest = read(path)
        assert manifest.get('status') != 'RUNNING', ('WAIT_FOR_NATURAL_FIT_BOUNDARY', str(path))
        assert manifest['lock_sha256'] == parent_hash, ('E02_RUN_ALREADY_STARTED', str(path))
    equivalence = read(EQUIVALENCE)
    assert equivalence['status'] == 'PASS', 'E02_EQUIVALENCE_NOT_PASSED'
    assert equivalence['formal_fits'] == 0 and equivalence['inner_evaluated'] is False
    assert equivalence['new_common_sha256'] == p.sha(ROOT / 'scripts/n46_common.py'), 'E02_EQUIVALENCE_COMMON_CHANGED'
    assert equivalence['test_script_sha256'] == p.sha(ROOT / 'scripts/check_n46_e02_equivalence.py'), 'E02_EQUIVALENCE_SCRIPT_CHANGED'
    assert equivalence['constructor_parameters_and_rng_exact'] is True
    assert len(equivalence['steps']) == 2
    for step in equivalence['steps']:
        assert step['forward_outputs_bitwise_equal'] and step['loss_bitwise_equal']
        assert step['all_parameter_gradients_bitwise_equal'] and step['post_forward_dropout_rng_bitwise_equal']
        assert step['post_AdamW_state_sha256_old'] == step['post_AdamW_state_sha256_new']
        assert step['network_forward_receives_future_objects'] is False
    parent = read(OLD_LOCK)
    variants = list(parent['variants'])
    preserved = prior_completed(parent_hash, variants)
    unchanged = unchanged_core(parent)
    source_hashes = p.source_dependencies()
    source_hashes.update({q.relative_to(ROOT).as_posix(): p.sha(q)
                          for q in (ROOT / 'tests').glob('*n46*.py')})
    diff = source_diff(parent)
    details = {
        'status': 'LOCKED_PENDING_REMOTE_REGISTRATION', 'id': 'N46-E02',
        'implementation_revision': 'N46_PRFA_v0.1-E02',
        'design_version': parent['design_version'],
        'category': 'prefix_only_forward_interface_and_registration_identity',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'original_observation': 'SOH-only MLP previously received a batch dictionary containing future-label objects, although its function body read only physical and soh_prefix. No future-label computation/gradient flow was found; the transport violated the package explicit forward-input contract.',
        'repair': 'Only pass physical and encoded_soh_prefix tensors to SOHMLP.forward; preserve network parameters, initialization, computation, RNG, losses, optimizer and training budget.',
        'scientific_formula_or_parameter_changes': False,
        'parent_lock': {'path': OLD_LOCK.relative_to(ROOT).as_posix(), 'sha256': parent_hash,
                        'registered_commit': OLD_COMMIT, 'original_receipt_sha256': p.sha(OLD_RECEIPT)},
        'equivalence': {'path': EQUIVALENCE.relative_to(ROOT).as_posix(), 'sha256': p.sha(EQUIVALENCE),
                        'status': 'PASS', 'scope': 'CPU real-prefix two-batch output/gradient/AdamW equivalence; no formal training or new efficacy finding'},
        'unchanged_core_implementation': unchanged,
        'source_diff_from_original_registration': diff,
        'preserved_prior_completed_core_fits': preserved,
        'preserved_prior_completed_core_count': len(preserved),
        'SOH_MLP_formal_fits_before_amendment': 0,
        'identity_policy': 'Old completed core runs retain old lock/code/manifest/state hashes and are not relabelled, rerun or counted as new. Subsequent fits use the E02 lock. Both registry entries must be explicit in summaries.',
        'registration': 'Must commit/push and verify EXECUTION_E02_REMOTE_RECEIPT.json before further formal fitting.',
    }
    p.jwrite(AMENDMENT, details)
    payload = copy.deepcopy(parent)
    payload.update({
        'status': 'LOCKED_PENDING_REMOTE_REGISTRATION',
        'implementation_revision': 'N46_PRFA_v0.1-E02',
        'created_utc': details['created_utc'],
        'registration_rule': 'Subsequent formal fits forbidden until separate E02 commit/push and EXECUTION_E02_REMOTE_RECEIPT.json verify this exact lock SHA. Original registered core completions retain old identity.',
        'source_sha256': dict(sorted(source_hashes.items())),
        'parent_registration': {'lock_path': OLD_LOCK.relative_to(ROOT).as_posix(),
                                'lock_sha256': parent_hash, 'registered_commit': OLD_COMMIT,
                                'original_payload': parent, 'remote_receipt': old_receipt},
        'parent_lock_sha256': parent_hash,
        'accepted_prior_locks': {parent_hash: {'path': 'configs/N46_EXECUTION_LOCK.json',
                                             'registered_commit': OLD_COMMIT,
                                             'allowed_variants': variants}},
        'E02_amendment': {'path': AMENDMENT.relative_to(ROOT).as_posix(), 'sha256': p.sha(AMENDMENT),
                          'scope': details['category'], 'equivalence_receipt_sha256': p.sha(EQUIVALENCE),
                          'source_diff_sha256': diff['sha256']},
        'environment': p.environment(),
        'git': {'required_parent': OLD_COMMIT, 'branch': p.git('branch', '--show-current').stdout.decode().strip(),
                'head_before_E02_lock': p.git('rev-parse', 'HEAD').stdout.decode().strip(),
                'remote_pcsa': p.git('remote', 'get-url', 'pcsa').stdout.decode().strip(),
                'source_diff_from_original_registration_sha256': diff['sha256'],
                'source_patch_embedded_at': 'report/n46/N46_E02_ENGINEERING_AMENDMENT.json#/source_diff_from_original_registration/patch'},
    })
    payload['P0']['E02_interface_equivalence'] = details['equivalence']
    payload['budget']['completed_formal_fits_at_lock'] = len(preserved)
    payload['budget']['preserved_prior_completed_core_fits_at_E02'] = len(preserved)
    payload['budget']['new_E02_formal_fits_at_registration'] = 0
    payload['budget']['remaining_new_screen_neural_fits'] = 52 - len(preserved)
    payload['execution']['receipt_filename'] = 'EXECUTION_E02_REMOTE_RECEIPT.json'
    payload['execution']['old_completed_core_identity_policy'] = details['identity_policy']
    p.jwrite(NEW_LOCK, payload)
    text = '\n'.join([
        '# N46-E02：SOH-only MLP 前缀接口合同修复', '',
        '**状态：执行锁已生成，等待独立提交、推送和远端登记；尚未以E02启动正式fit。**', '',
        '原SOH-only MLP接收完整batch，但函数体只读取前缀SOH与physical。未发现未来标签参与计算或梯度；这是接口合同偏差，不能误称为已证实的标签泄漏。', '',
        '修复只把forward改成显式的physical、encoded_soh_prefix两张量输入。网络参数、初始化、数值函数、损失、优化器、训练预算与主候选均不变。', '',
        f'CPU真实前缀两批输出、梯度及AdamW等价检查：PASS。证据：`{EQUIVALENCE.name}`。', '',
        f'原锁SHA256：`{parent_hash}`；原登记提交：`{OLD_COMMIT}`。原锁与原登记回执保持原件。', '',
        f'补锁时保留原身份的已完成核心fit：**{len(preserved)}**。不重跑、不改manifest、不回填为E02、不重复计数。', '',
        '后续fit使用独立`N46_E02_EXECUTION_LOCK.json`与`EXECUTION_E02_REMOTE_RECEIPT.json`。汇总显式支持双登记锁；原核心源码可从原登记Git提交复核。', '',
        f'与原登记提交相比的源码补丁SHA256：`{diff["sha256"]}`，完整源码补丁及核心AST/字节一致检查保存在同名JSON；不包含结果差异。', '',
        '**优势：** 收紧模型输入边界，保留已完成实验的真实身份；无需因无数值变化的接口修复重做核心训练。', '',
        '**风险：** 两版本身份管理增加交付核验复杂度；等价检查只证明所测函数/更新，不能证明预测增益。不得将修复包装为新机制。', '',
        '**判断：** 接口修复与既有结果保留结论置信度高；预测性能和机制结论仍由预定S阶段实验决定。', '',
    ])
    (AMENDMENT.with_suffix('.md')).write_text(text, encoding='utf-8')
    print(json.dumps({'status': payload['status'], 'new_lock': str(NEW_LOCK),
                      'sha256': p.sha(NEW_LOCK), 'source_files': len(source_hashes),
                      'accepted_prior_lock': parent_hash, 'preserved_core_fits': len(preserved),
                      'new_E02_formal_fits': 0, 'original_lock_unchanged': p.sha(OLD_LOCK) == parent_hash,
                      'next': 'root commit/push then E02 remote SHA receipt; never overwrite original registration'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
