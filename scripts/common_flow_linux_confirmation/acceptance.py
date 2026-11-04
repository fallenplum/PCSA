"""Finite synthetic acceptance with no real-data or optimizer work."""
from pathlib import Path
import gc
import re
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import torch

from . import common as c
from .runtime_entry import install, require_linux_environment, runtime_environment, set_math_flags


def tests():
    path = c.PRIVATE/'acceptance/pytest.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = c.PRIVATE/'acceptance'/('pytest_'+str(time.time_ns()))
    result = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '--color=no',
        '--basetemp', str(temporary),
        'tests/test_common_flow_state_encoder_factorial.py',
        'tests/test_common_flow_linux_confirmation.py'], cwd=c.ROOT,
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600)
    path.write_text(result.stdout+'\n'+result.stderr, encoding='utf-8', newline='\n')
    summaries = re.findall(r'(?m)^(\d+) passed(?:, \d+ warnings?)? in [^\r\n]+$', result.stdout)
    assert result.returncode == 0 and len(summaries) == 1, 'BOUNDED_SYNTHETIC_TESTS_FAILED'
    return dict(status='PASS', passed_tests=int(summaries[0]), output_sha256=c.sha(path),
        output_private=True, native_constructor_failure_cases_not_runtime_wrapped=True)


def run(*, device='cuda:0'):
    """Authenticate eight starts and four GPU loss paths before the new lock."""
    started = time.perf_counter()
    directory = c.PRIVATE/'acceptance'
    directory.mkdir(parents=True, exist_ok=True)
    path = c.PUBLIC/'P0_ACCEPTANCE.json'
    assert not path.exists(), 'PRESERVE_EXISTING_ACCEPTANCE_RECEIPT'
    result = dict(status='RUNNING', real_data_debug_fits=0, real_data_debug_updates=0,
        synthetic_optimizer_updates=0, new_target_arrays_read=0, new_source_arrays_read=0,
        original_scientific_code_modified=False, original_stage_outputs_modified=False)
    try:
        builder = install(require_lock=False)
        set_math_flags()
        environment, private = runtime_environment()
        require_linux_environment(environment)
        result['environment'] = environment
        c.write(directory/'environment_private.json', dict(environment, private_process_identity=private))
        result['synthetic_tests'] = tests()
        original_lock = c.read(c.OLD_REPORT/'EXPERIMENT_LOCK.json')
        result['original_experiment_lock_sha256'] = c.sha(c.OLD_REPORT/'EXPERIMENT_LOCK.json')
        for relative, digest in original_lock['code_sha256'].items():
            assert c.sha(c.ROOT/relative) == digest
        result['frozen_scientific_files_verified'] = len(original_lock['code_sha256'])
        assert c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json') == original_lock['input_authentication_sha256']
        result['input_scaler_query_label_support_authentication'] = 'EXACT_ORIGINAL_ARCHIVE_HASH_BINDINGS'
        assert not (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists()
        with patch.object(c.np, 'load', side_effect=AssertionError('PRESEAL_TARGET_ARRAY_OPEN')):
            try:
                c.load_data('HUST', 'test', include_aux_anchors=False)
            except RuntimeError:
                pass
            else:
                raise AssertionError('CURRENT_11_SOURCE_SEAL_GUARD_MISSING')
        result['target_guard_cases'] = 1
        from scripts.common_flow_state_encoder_factorial import platform_acceptance as probe
        from scripts.common_flow_state_encoder_factorial.train import configuration
        from scripts.signal_only_4lodo_epo.model import parameter_hash
        models, rows = {}, []
        for arm in c.ARMS:
            for seed in (3407, 2024):
                key = arm+'/'+str(seed)
                rng = torch.random.get_rng_state().clone()
                network, metadata = builder(arm, seed, require_canonical=True)
                assert torch.equal(rng, torch.random.get_rng_state())
                assert parameter_hash(network) == metadata['initial_state_sha256'] == original_lock[
                    'initializations'][key]['initial_state_sha256']
                assert metadata['parameters'] == original_lock['initializations'][key]['parameters']
                rows.append(dict(arm=arm, seed=seed, status='PASS',
                    initial_state_sha256=metadata['initial_state_sha256'], parameters=metadata['parameters'],
                    active_parameters=metadata['active_parameters'], global_CPU_RNG_preserved=True,
                    pooled_projection_initializer_restored=metadata['pooled_projection_initializer_restored'],
                    runtime_initializer_controller_sha256=metadata['runtime_initializer_controller_sha256'],
                    pooled_projection_manifest_sha256=metadata['pooled_projection_manifest_sha256']))
                if seed == 3407:
                    models[arm] = network
                else:
                    del network
        result['initializations'] = rows
        result['untrained_constructor_calls_outside_pytest'] = 8
        profiles = []
        cuda = torch.device(device)
        assert cuda.type == 'cuda' and torch.cuda.device_count() == 1
        for arm in c.ARMS:
            profiles.append(probe.cuda_probe(arm, models[arm],
                original_lock['initializations'][arm+'/3407']['initial_state_sha256'], cuda))
            del models[arm]
            gc.collect()
            torch.cuda.empty_cache()
        result['synthetic_GPU_profiles'] = profiles
        result['training_configurations'] = {arm: configuration(arm) for arm in c.ARMS}
        result['selection_rule'] = 'original_FAIR_K100_source_full_point_MAPE;100_update_candidates;1500_patience_reset;10_later_stale'
        result['encoded_loss'] = 'F100+A100+0.25*(FK+AK)'
        result.update(status='PASS', seconds=time.perf_counter()-started)
        c.write(path, result)
        print('LINUX_CONFIRMATION_ACCEPTANCE_PASS_ZERO_OPTIMIZER', flush=True)
        return result
    except BaseException as error:
        (directory/'error.txt').write_text(traceback.format_exc(), encoding='utf-8', newline='\n')
        result.update(status='FAIL', exception_type=type(error).__name__, seconds=time.perf_counter()-started)
        c.write(path, result)
        raise


if __name__ == '__main__':
    run()
