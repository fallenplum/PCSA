"""Finite acceptance, authenticated initializers and immutable source lock."""
import platform
import time
import torch
from . import common as c
from .model import build
from .train import atomic_torch_save, configuration


def main():
    path = c.REPORT / 'EXPERIMENT_LOCK.json'
    assert not path.exists(), 'EXISTING_LOCK_MUST_NOT_BE_REPLACED'
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from .acceptance import run_acceptance
    run_acceptance(device='cuda')
    initializations = {}
    for arm in c.NEW_ARMS:
        for seed in c.SEEDS:
            network, metadata = build(arm, seed, require_canonical=True)
            archive = c.PRIVATE / 'initializations' / f'{arm}_seed{seed}.pt'
            atomic_torch_save(archive, dict(untrained=True, optimizer_updates=0,
                arm=arm, seed=seed, model=network.state_dict(),
                initial_state_sha256=metadata['initial_state_sha256']))
            metadata['initialization_archive_sha256'] = c.sha(archive)
            initializations[arm + '/' + str(seed)] = metadata
    c.write(c.PUBLIC / 'INITIALIZER_AUTHENTICATION.json', dict(status='PASS',
        initializations=initializations, optimizer_updates=0,
        selected_weights_loaded=False, target_arrays_read=False))
    reused = c.read(c.PUBLIC / 'REUSE_SOURCE_AUTHENTICATION.json')
    assert reused['status'] == 'PASS' and reused['reused_count'] == 94
    code = {source.relative_to(c.ROOT).as_posix(): c.sha(source)
            for source in (c.ROOT / 'scripts/viq10lodo_srsr_head_anchor_v1').glob('*.py')}
    folders = ('viq10lodo_factorial_extension', 'pm16_flow_vs_query',
               'common_flow_state_encoder_factorial', 'state_dynamics_shared_flow',
               'mamba_flow_fair_confirmation', 'signal_only_4lodo_epo',
               'viq10lodo', 'viq10lodo_seed_extension')
    for folder in folders:
        for source in (c.ROOT / 'scripts' / folder).glob('*.py'):
            code[source.relative_to(c.ROOT).as_posix()] = c.sha(source)
    for relative in ('scripts/self_reference_selection/views.py',
                     'src/models/battery_mamba_prefix_future/model.py'):
        code[relative] = c.sha(c.ROOT / relative)
    artifacts = {c.SPEC.relative_to(c.ROOT).as_posix(): c.sha(c.SPEC)}
    for source in (c.PUBLIC/'INITIALIZER_AUTHENTICATION.json',
                   c.PUBLIC/'REUSE_SOURCE_AUTHENTICATION.json',
                   c.REPORT/'ENGINEERING_ACCEPTANCE.json',
                   c.ROOT/'references/head_identity/SR111_QUERY_EXPERIMENT_LOCK.json'):
        artifacts[source.relative_to(c.ROOT).as_posix()] = c.sha(source)
    from .rlinear_official import source_directory, SOURCE_SHA256
    for relative in (*SOURCE_SHA256, 'SOURCE_MANIFEST.json'):
        source = source_directory() / relative
        artifacts[source.relative_to(c.ROOT).as_posix()] = c.sha(source)
    for fold in c.FOLDS:
        directory = c.ROOT / '.cache/viq_only_10lodo_v1/data/folds' / fold
        for filename in ('roles.json', 'scaler.json', 'reference_scaler.json', 'train.json', 'val.json'):
            source = directory / filename
            artifacts[source.relative_to(c.ROOT).as_posix()] = c.sha(source)
    lock = dict(status='IMMUTABLE_SOURCE_TRAIN_LOCK', new_fits=176, reused_units=94,
        primary_evaluation_units=270, maximum_new_successful_updates=704000,
        units=c.units(), initializations=initializations, code_sha256=code,
        artifact_sha256=artifacts, configurations={arm:configuration(arm) for arm in c.NEW_ARMS},
        source_only_selection=True,target_scored=False,debug_optimizer_updates=0,
        posthoc_target_selected_seeds=True,physical_cycle_mapping_certified=False,
        environment=dict(python=platform.python_version(),torch=torch.__version__,
            cuda=torch.version.cuda,device=torch.cuda.get_device_name()),unix=time.time())
    c.write(path, lock)
    c.verify_lock()
    print('HEAD_ANCHOR_ACCEPTANCE_AND_LOCK_PASS', c.sha(path), flush=True)


if __name__ == '__main__':
    main()
