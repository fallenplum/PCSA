"""Authenticate the fixed previous artifacts without decoding target arrays."""
from pathlib import Path
import json
import hashlib

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'common_flow_linux_confirmation_v1'
PRIVATE = ROOT/'.cache'/STAGE
PUBLIC = ROOT/'results'/STAGE
REPORT = ROOT/'report'/STAGE
CONFIG = ROOT/'configs'/STAGE
OLD_PRIVATE = ROOT/'.cache/common_flow_state_encoder_factorial_v1'
OLD_PUBLIC = ROOT/'results/common_flow_state_encoder_factorial_v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4194304), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
        allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def authenticate():
    spec = read(CONFIG/'SPEC.json')
    old_lock = read(ROOT/'report/common_flow_state_encoder_factorial_v1/EXPERIMENT_LOCK.json')
    for relative, expected in old_lock['code_sha256'].items():
        assert sha(ROOT/relative) == expected, relative
    old_bindings = read(OLD_PRIVATE/'REUSE_BINDINGS.json')
    bindings, authentication, historical = {}, {}, {}
    for unit in spec['reuse_units']:
        name = unit['name']
        evaluation_path = OLD_PUBLIC/'evaluation_receipts'/(name+'.json')
        evaluation = read(evaluation_path)
        if unit['arm'] == 'OM16':
            prior = old_bindings[name]
            selected = Path(prior['selected_path'])
            fit_path = Path(prior['fit_receipt_path'])
            fit_root = Path(prior['fit_root'])
        else:
            fit_root = OLD_PRIVATE/'fits'/name
            selected = fit_root/'selected.pt'
            fit_path = OLD_PUBLIC/'fits'/(name+'.json')
        fit = read(fit_path)
        assert fit['status'] == evaluation['status'] == 'COMPLETE'
        assert sha(selected) == evaluation['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
        initial = old_lock['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256']
        assert fit['build']['initial_state_sha256'] == initial
        binding = dict(selected_path=str(selected), fit_receipt_path=str(fit_path),
            evaluation_receipt_path=str(evaluation_path), fit_root=str(fit_root))
        auth = dict(selected_available=True, selected_checkpoint_sha256=sha(selected),
            old_evaluation_receipt_sha256=sha(evaluation_path), old_fit_receipt_sha256=sha(fit_path),
            initial_state_sha256=initial, old_unit=evaluation['unit'])
        for role in ('source', 'target'):
            path = OLD_PRIVATE/'evaluations'/name/(role+'.npz')
            assert sha(path) == evaluation['outputs'][role]['archive_sha256']
            binding[role+'_archive'] = str(path)
            auth[role+'_archive_sha256'] = sha(path)
        bindings[name] = binding
        authentication[name] = auth
    assert len(bindings) == 21
    for unit in spec['new_units']:
        name = unit['name'].removesuffix('_LINUX_CONFIRM')
        root = OLD_PRIVATE/'fits'/name
        historical[name] = dict(fit_receipt_path=str(OLD_PUBLIC/'fits'/(name+'.json')),
            evaluation_receipt_path=str(OLD_PUBLIC/'evaluation_receipts'/(name+'.json')),
            selected_path=str(root/'selected.pt'), fit_root=str(root),
            source_archive=str(OLD_PRIVATE/'evaluations'/name/'source.npz'),
            target_archive=str(OLD_PRIVATE/'evaluations'/name/'target.npz'))
        fresh = PRIVATE/'fits'/unit['name']
        assert not fresh.exists(), 'NEW_LINUX_TRAJECTORY_MUST_START_WITHOUT_OLD_STATE'
    write(PRIVATE/'REUSE_BINDINGS.json', bindings)
    write(PRIVATE/'HISTORICAL_BINDINGS.json', historical)
    write(PUBLIC/'REUSE_AUTHENTICATION.json', authentication)
    write(PUBLIC/'PREPARATION_IDENTITY.json', dict(status='PASS', reused_selected_units=21,
        new_from_untrained_units=11, previous_scientific_files_verified=len(old_lock['code_sha256']),
        target_arrays_decoded=0, real_data_debug_optimizer_updates=0,
        original_lock_sha256=sha(ROOT/'report/common_flow_state_encoder_factorial_v1/EXPERIMENT_LOCK.json'),
        prior_complete_sha256=sha(OLD_PUBLIC/'COMPLETE.json'),
        original_input_authentication_sha256=sha(OLD_PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        reused_model_initialization_and_archive_identities_verified=True))
    print('AUTHENTICATED_21_REUSED_SELECTED_11_FRESH_NAMES_50_FROZEN_FILES', flush=True)


if __name__ == '__main__':
    authenticate()
