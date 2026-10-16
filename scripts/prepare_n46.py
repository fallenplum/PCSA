"""Create the N46 execution lock before any formal fit; never commit or train.

The original package remains immutable.  ``--refresh-pretraining`` only permits
replacing a lock while no formal run has ever reached RUNNING or COMPLETE.
The caller must commit, push and separately verify the remote lock receipt.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import n46_common as c

PARENT = '462a4e153acab05b17b33b09c8a1cb8aeba6cf83'
BRANCH = 'codex/n46-prefix-response-function-adapter'
PACKAGE = ROOT / 'experiment_packages/n46_v0_1'
ZIP = ROOT.parent / 'PCSA_N46_Codex_Package_v0.1.zip'
REQUIRED = [
    'scripts/prepare_n46.py', 'scripts/audit_n46.py', 'scripts/n46_common.py',
    'scripts/run_n46.py', 'scripts/finalize_n46.py', 'scripts/verify_n46_delivery.py',
    'scripts/smoke_n46_training.py',
    'src/models/n46_prefix_response/__init__.py',
    'src/models/n46_prefix_response/model.py',
    'src/models/n46_prefix_response/control_heads.py',
    'src/models/n46_prefix_response/time_fe_baseline.py',
    'tests/test_n46_contracts.py',
]
IMPORT_CONFIGS = [
    'configs/N1_CANDIDATE_CONFIG.json',
    'configs/N13_TREND_CONDITIONED_CORRECTION_LOCK.json',
    'configs/N14_SOURCE_HOLDOUT_COORDINATE_LOCK.json',
    'configs/N32_LOCAL_CYCLE_ATTRIBUTION_LOCK.json',
    'configs/N35_DUAL_AXIS_LOCK.json',
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def jwrite(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def git(*args, check=True):
    return subprocess.run([shutil.which('git') or 'git', *args], cwd=ROOT,
                          capture_output=True, check=check)


def formal_receipts():
    """Fail closed, including attempts saved using a differently named receipt."""
    found = []
    for path in (ROOT / 'results/n46').rglob('*.json'):
        try:
            value = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            continue
        if not isinstance(value, dict):
            continue
        phase = str(value.get('phase', value.get('stage', ''))).upper()
        smoke = value.get('smoke_only') is True or phase in ('P0', 'SMOKE', 'SMOKE_ONLY')
        status = str(value.get('status', '')).upper()
        if not smoke and status in ('RUNNING', 'COMPLETE', 'COMPLETED'):
            found.append({'path': path.relative_to(ROOT).as_posix(), 'status': status})
    return found


def check_package():
    manifest = json.loads((PACKAGE / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    assert ZIP.is_file(), 'ORIGINAL_PACKAGE_ZIP_REQUIRED'
    rows = []
    with zipfile.ZipFile(ZIP) as archive:
        members = archive.namelist()
        for entry in manifest['files']:
            name = entry['path']
            path = (PACKAGE / name).resolve()
            assert path.is_relative_to(PACKAGE.resolve()), ('UNSAFE_PACKAGE_PATH', name)
            assert path.is_file() and path.stat().st_size == entry['bytes']
            assert sha(path) == entry['sha256'], ('PACKAGE_HASH_MISMATCH', name)
            hits = [m for m in members if m == name or m.endswith('/' + name)]
            assert len(hits) == 1, ('AMBIGUOUS_ZIP_MEMBER', name, hits)
            payload = archive.read(hits[0])
            assert hashlib.sha256(payload).hexdigest() == entry['sha256']
            rows.append(entry)
        manifest_hits = [m for m in members if m == 'PACKAGE_MANIFEST.json'
                         or m.endswith('/PACKAGE_MANIFEST.json')]
        assert len(manifest_hits) == 1
        assert archive.read(manifest_hits[0]) == (PACKAGE / 'PACKAGE_MANIFEST.json').read_bytes()
    return {'original_zip_path': str(ZIP), 'zip_bytes': ZIP.stat().st_size,
            'zip_sha256': sha(ZIP), 'manifest_sha256': sha(PACKAGE / 'PACKAGE_MANIFEST.json'),
            'all_manifest_files_match_original_zip': True, 'files': rows}


def source_dependencies():
    missing = [p for p in REQUIRED + IMPORT_CONFIGS if not (ROOT / p).is_file()]
    if missing:
        raise RuntimeError(f'N46 source files are not final/ready: {missing}')
    sources = set(REQUIRED + IMPORT_CONFIGS)
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.is_relative_to(ROOT) and path.suffix == '.py':
            sources.add(path.relative_to(ROOT).as_posix())
    # Include every N46 entrypoint present, so diagnostic/statistical additions
    # cannot evade the lock merely because they have not yet been imported.
    sources.update(p.relative_to(ROOT).as_posix() for p in (ROOT / 'scripts').glob('*n46*.py'))
    sources.update(p.relative_to(ROOT).as_posix()
                   for p in (ROOT / 'src/models/n46_prefix_response').glob('*.py'))
    return {p: sha(ROOT / p) for p in sorted(sources)}


def dirty_snapshot():
    # Diff includes tracked binary changes and UTF-8 untracked research files.
    # Exclude this lock and its diff output to avoid a self-referential hash.
    excluded = {'configs/N46_EXECUTION_LOCK.json', 'report/n46/EXECUTION_DIRTY_DIFF.patch'}
    tracked = git('diff', '--binary', 'HEAD', '--', '.',
                  ':(exclude)configs/N46_EXECUTION_LOCK.json',
                  ':(exclude)report/n46/EXECUTION_DIRTY_DIFF.patch').stdout
    chunks = [tracked]
    untracked = []
    listing = git('ls-files', '--others', '--exclude-standard', '-z').stdout
    for raw in listing.split(b'\0'):
        if not raw:
            continue
        relative = raw.decode('utf-8')
        if relative in excluded:
            continue
        path = ROOT / relative
        if not path.is_file():
            continue
        content = path.read_bytes()
        untracked.append({'path': relative, 'bytes': len(content),
                          'sha256': hashlib.sha256(content).hexdigest()})
        try:
            text = content.decode('utf-8-sig')
        except UnicodeDecodeError:
            chunks.append((f'\n# UNTRACKED BINARY {relative} sha256={sha(path)}\n').encode())
            continue
        diff = ''.join(difflib.unified_diff([], text.splitlines(keepends=True),
                                            fromfile='/dev/null', tofile='b/' + relative))
        chunks.append(diff.encode('utf-8'))
    patch = b'\n'.join(chunks)
    path = ROOT / 'report/n46/EXECUTION_DIRTY_DIFF.patch'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(patch)
    return {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path),
            'bytes': len(patch), 'untracked_files': untracked,
            'status_porcelain': git('status', '--short').stdout.decode('utf-8', errors='replace'),
            'excludes_self_referential_outputs': sorted(excluded)}


def environment():
    assert torch.cuda.is_available(), 'P0_PASSED_CUDA_REQUIRED_FOR_THIS_LOCK'
    c.seed(2024)
    torch.set_num_threads(4)
    driver = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                             '--format=csv,noheader'], capture_output=True, text=True,
                            timeout=30, check=False)
    versions = {}
    for name in ('torch', 'numpy', 'scipy', 'scikit-learn', 'pytest', 'threadpoolctl'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'python_executable': sys.executable, 'python_version': sys.version,
            'platform': platform.platform(), 'packages': versions,
            'pytorch': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'nvidia_smi_exit_code': driver.returncode,
            'gpu_driver_memory': driver.stdout.strip(), 'nvidia_smi_stderr': driver.stderr.strip(),
            'gpu_name': torch.cuda.get_device_name(0),
            'gpu_total_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
            'torch_num_threads': torch.get_num_threads(),
            'torch_num_interop_threads': torch.get_num_interop_threads(),
            'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'torch_deterministic_algorithms_enabled': torch.are_deterministic_algorithms_enabled()}


def source_contracts(design):
    review_path = ROOT / 'report/n46/N46_DATA_PROTOCOL_REVIEW.json'
    review = json.loads(review_path.read_text(encoding='utf-8'))
    contracts = {}
    for task in design['screen']['tasks']:
        sets, audit, path, stats = c.load_task(task)
        name = c.taskname(task)
        original = next(t for t in review['tasks'] if t['task'] == task)
        stat_hash = hashlib.sha256(b''.join(v.tobytes() for _, v in sorted(stats.items()))).hexdigest()
        assert sha(path) == original['corpus_sha256']
        assert stat_hash == original['stats_sha256_n36_compatible']
        roles = {}
        for role in ('train', 'val', 'inner'):
            ids = sorted(sets[role].ids)
            digest = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
            assert digest == original['roles'][role]['id_sha256']
            assert audit[role + '_id_sha256'] == digest
            assert audit['counts'][role] == len(ids)
            roles[role] = {'count': len(ids), 'ids': ids, 'id_sha256': digest,
                           'domain_counts': dict(sorted(__import__('collections').Counter(sets[role].domains).items()))}
        split = ROOT / 'data/paper_canonical_data_v1/splits/li_lodo' / (task['outer_fold'] + '.json')
        contracts[name] = {
            'task': task, 'corpus_path': str(path.resolve()), 'corpus_bytes': path.stat().st_size,
            'corpus_sha256': sha(path), 'split_path': str(split), 'split_sha256': sha(split),
            'split_audit': audit, 'roles': roles, 'stats_sha256': stat_hash,
            'stats_hash_rule': 'SHA256 of concatenated native float32 arrays sorted by key, without names (N36-compatible)',
            'source_train_statistics': {k: v.tolist() for k, v in stats.items()},
            'statistic_fit_role': 'train only, excluding complete inner domain and outer test domain',
            'array_headers': original['array_headers'],
            'latest_observable_SOH100': True,
            'OS_IO_boundary': 'Compressed NPZ can decode an entire member before hard row pruning; only pruned source arrays enter Dataset/scaler/graph. No assertion of zero OS reads of target bytes.'}
    return contracts, {'path': review_path.relative_to(ROOT).as_posix(), 'sha256': sha(review_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-pretraining', action='store_true')
    args = parser.parse_args()
    existing = formal_receipts()
    assert not existing, ('FORMAL_RUN_ALREADY_STARTED_LOCK_IMMUTABLE', existing)
    if c.LOCK.exists() and not args.refresh_pretraining:
        raise RuntimeError('Lock already exists. No overwrite; --refresh-pretraining is only legal before any formal RUNNING/COMPLETE fit.')
    assert git('branch', '--show-current').stdout.decode().strip() == BRANCH, 'WRONG_EXPERIMENT_BRANCH'
    assert git('merge-base', '--is-ancestor', PARENT, 'HEAD', check=False).returncode == 0, 'PARENT_NOT_ANCESTOR'
    design = c.contract()
    p0path = ROOT / 'report/n46/P0_ENGINEERING_AUDIT.json'
    p0 = json.loads(p0path.read_text(encoding='utf-8'))
    assert p0['status'] == 'PASS' and p0['formal_fits'] == 0
    assert p0['real_contracts']['device'] == 'cuda'
    assert p0['shared_base_short_trajectory']['status'] == 'PASS'
    integration_path = ROOT / 'report/n46/P0_RUNNER_INTEGRATION.json'
    integration = json.loads(integration_path.read_text(encoding='utf-8'))
    assert integration['status'] == 'PASS' and integration['formal_fits'] == 0
    assert integration['scope'] == 'SMOKE_ONLY' and integration['inner_evaluated'] is False
    assert integration['shared_base_common_step_contract']['status'] == 'PASS'
    amendment_path = ROOT / 'report/n46/N46_ENGINEERING_AMENDMENTS.json'
    amendment = json.loads(amendment_path.read_text(encoding='utf-8'))
    assert amendment['implementation_revision'] == 'N46_PRFA_v0.1-E01'
    assert amendment['scientific_formula_or_parameter_changes'] is False
    sources = source_dependencies()
    package = check_package()
    data, review = source_contracts(design)
    env = environment()
    qi = np.rint(np.linspace(100, 4999, 128)).astype(np.int64)
    assert np.array_equal(qi, c.old.n6.QUERY_INDICES)
    grid = torch.linspace(100., 4999., 128, dtype=torch.float32)
    canonical = ROOT.parent / 'battery-tsfm-bdtf-paper/data/paper_canonical_data_v1'
    canonical_manifest = json.loads((canonical / 'MANIFEST.json').read_text(encoding='utf-8'))
    assert sha(canonical / 'corpus.npz') == canonical_manifest['corpus_sha256']
    raw = ROOT.parent.parent / 'BatteryLife/dataset'
    assert raw.is_dir(), ('RAW_PROVENANCE_ENTRY_MISSING', str(raw))
    dirty = dirty_snapshot()
    payload = {
        'status': 'LOCKED_PENDING_REMOTE_REGISTRATION',
        'design_version': design['design_version'],
        'implementation_revision': amendment['implementation_revision'],
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'project_timezone': 'Asia/Shanghai',
        'design_date': design['created_on'],
        'registration_rule': 'Formal fitting is forbidden until commit/push succeeds and EXECUTION_REMOTE_RECEIPT.json verifies remote HEAD and this exact lock SHA256.',
        'git': {'required_parent': PARENT, 'branch': BRANCH,
                'head_before_lock': git('rev-parse', 'HEAD').stdout.decode().strip(),
                'remote_pcsa': git('remote', 'get-url', 'pcsa').stdout.decode().strip(),
                'dirty_snapshot': dirty},
        'source_sha256': sources,
        'dependency_rule': 'Union of actually imported recursive repository Python modules, every N46 Python script/model/test, and all known import-time JSON configs. Old files remain unchanged.',
        'package': package, 'design_sha256': sha(c.DESIGN), 'registered_design': design,
        'P0': {'path': p0path.relative_to(ROOT).as_posix(), 'sha256': sha(p0path),
               'status': 'PASS', 'formal_fits': 0, 'base_amp_authorized': True,
               'scope': 'Real source-train integration plus supplied/ported synthetic tests; not forecasting efficacy.',
               'runner_integration': {'path': integration_path.relative_to(ROOT).as_posix(),
                                      'sha256': sha(integration_path), 'status': 'PASS',
                                      'scope': 'Two actual runner-style updates for all 13 neural configurations; no formal fit or inner evaluation.'}},
        'engineering_amendments': {'path': amendment_path.relative_to(ROOT).as_posix(),
                                  'sha256': sha(amendment_path), 'details': amendment},
        'environment': env, 'source_contracts': data, 'protocol_review': review,
        'data_lineage': {'raw_read_only_entry': str(raw), 'raw_directory_recursive_hash_not_recomputed': True,
                         'training_entry': 'Existing fold corpora only; no rematerialization, interpolation or raw preprocessing changes.',
                         'canonical_corpus_path': str(canonical / 'corpus.npz'),
                         'canonical_corpus_sha256': canonical_manifest['corpus_sha256'],
                         'canonical_manifest_path': str(canonical / 'MANIFEST.json'),
                         'canonical_manifest_sha256': sha(canonical / 'MANIFEST.json'),
                         'curve_original_precision': 'float16, cast to float32 for computation without recovering lost precision',
                         'forward_labels_forbidden': design['task']['forbidden_forward_inputs']},
        'query_rule': {'training': 'np.rint(np.linspace(100,4999,128)).astype(np.int64); nearest-even',
                       'training_indices': qi.tolist(), 'training_indices_raw_sha256': hashlib.sha256(qi.tobytes()).hexdigest(),
                       'inference': 'torch.linspace(100.,4999.,128,dtype=float32); original piecewise linear interpolation using torch.searchsorted; no EOL scaling',
                       'query_positions': grid.tolist(), 'query_positions_raw_sha256': hashlib.sha256(grid.numpy().tobytes()).hexdigest(),
                       'support_grids': {str(k): torch.linspace(float(k),4999.,128,dtype=torch.float32).tolist() for k in (50,75)},
                       'first_future_zero_based_index': 100, 'first_future_physical_cycle': 101,
                       'evaluation': 'index>=100 AND canonical trajectory_mask AND real_target>0.01; real=0.8+0.2*encoded',
                       'training_mask': 'Canonical query mask only; do not add evaluation SOH threshold to training'},
        'training': design['training'], 'variants': design['variants'],
        'execution': {'device': 'cuda:0', 'screen_seed': 2024,
                      'task_order': design['screen']['tasks'],
                      'core_order': list(design['variants']),
                      'per_task_sequence': list(design['variants']) + ['SOH_MLP', 'FE_R4_L0.001', 'FE_R4_L0.1', 'FE_R16_L0.001', 'FE_R16_L0.1'],
                      'head_initialization_seed': '460000+seed, inside fork_rng(CPU and all CUDA devices)',
                      'base_initialization_seed': 'seed',
                      'train_order_generator_seed': 'seed, dedicated torch.Generator (CPU)',
                      'train_sampling': 'Original uniform without replacement epoch permutation, batch32, all remainders retained; no domain/sample reweighting',
                      'cache': 'Input/label tensors cached on GPU for current task only; original battery order, per-battery normalization and batch32 unchanged',
                      'base_calls': [100, 50, 75], 'prefix_mode': 'temporary eval, FP32, autograd retained, exact original submodule flags restored',
                      'base_precision': 'FP16 AMP with dedicated GradScaler; FP32 losses; P0 passed',
                      'head_precision': 'All added head operations and solver FP32 autocast disabled',
                      'common_base_epoch_hashes': 'Record and compare common-epoch base hashes across B1 and every head/control arm; a mismatch is an engineering failure to investigate, never a silent empirical advantage',
                      'resume': 'Atomic epoch resume: synchronized model/base/head/optimizers/GradScaler/CPU+CUDA+NumPy+Python RNG/train-order generator/history/epoch; remove resume on completed fit but retain selected and budget40 states with SHA256',
                      'selected_state_rule': 'One epoch selected by source-validation final-output equal-domain MAPE; base/head never selected independently',
                      'storage': 'States under gitignored .cache/n46; results contain paths and hashes only'},
        'budget': {'core_neural_fits': 32, 'SOH_MLP_neural_fits': 4,
                   'FE_neural_fits': 16, 'all_screen_neural_fits': 52,
                   'ridge_deterministic_task_alpha_fits': 16,
                   'completed_formal_fits_at_lock': 0,
                   'screen_only_automatic': True,
                   'confirmation_authorized': False,
                   'confirmation_requires_user_review': True,
                   'outer_Na_Zn_authorized': False,
                   'historical_BMF_references': '8 audited existing N44 rows (M0 anchor and N0 ABS), not new fits and not same objective/optimizer.'},
        'strong_references': design['strong_references'],
        'screen_gates': design['screen'], 'metrics': design['metrics'],
    }
    jwrite(c.LOCK, payload)
    print(json.dumps({'status': payload['status'], 'lock': str(c.LOCK),
                      'sha256': sha(c.LOCK), 'source_files': len(sources),
                      'formal_fit_count': 0, 'next': 'root commit/push/remote SHA receipt, then S only'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
