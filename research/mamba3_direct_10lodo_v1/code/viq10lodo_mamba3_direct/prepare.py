"""Finite source-only acceptance and one immutable thirty-fit execution lock."""
import time
import torch
from . import common as c
from .model import build
from .io import inputs
from .train import atomic_torch_save, configuration
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.viq10lodo_official_mamba import common as old


def main():
    assert not (c.REPORT / 'EXPERIMENT_LOCK.json').exists(), 'LOCK_ALREADY_EXISTS'
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    initializations = {}
    for seed in c.SEEDS:
        network, metadata = build('Mamba3-Direct', seed)
        path = c.PRIVATE / 'initializations' / ('Mamba3Direct_seed' + str(seed) + '.pt')
        atomic_torch_save(path, dict(untrained=True, optimizer_updates=0, seed=seed,
                                    model=network.state_dict(), initial_state_sha256=parameter_hash(network)))
        metadata['initialization_archive_sha256'] = c.sha(path)
        initializations['Mamba3-Direct/' + str(seed)] = metadata
        del network
    pack = c.load_data('CALCE', 'train', include_aux_anchors=True)
    model, metadata = build('Mamba3-Direct', c.SEEDS[0])
    model = model.cuda().eval()
    arguments = inputs(pack, slice(0, 2), 'cuda')
    checks = []
    for cutoff in (40, 60, 80, 100):
        output = model(**arguments, cutoff=cutoff)
        assert output['queries'].shape == (2, 128) and output['anchor'].shape == (2,)
        assert bool(torch.isfinite(output['queries']).all() and torch.isfinite(output['anchor']).all())
        damaged = {key: value.clone() for key, value in arguments.items()}
        damaged['raw'][~damaged['point_mask']] = torch.nan
        damaged['raw'][:, cutoff:] = torch.nan
        with torch.no_grad():
            isolated = model(**damaged, cutoff=cutoff)
        torch.testing.assert_close(output['queries'], isolated['queries'], rtol=0, atol=0)
        torch.testing.assert_close(output['anchor'], isolated['anchor'], rtol=0, atol=0)
        checks.append(dict(name='prefix_invalid_isolation', cutoff=cutoff, passed=True))
    output = model(**arguments)
    (output['queries'].square().mean() + output['anchor'].square().mean()).backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing, missing
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    checks.append(dict(name='every_retained_parameter_gradient_path', passed=True,
                       parameters=sum(p.numel() for p in model.parameters())))
    with torch.no_grad():
        single = torch.cat([model(**{key: value[i:i+1] for key, value in arguments.items()})['queries'] for i in range(2)])
        torch.testing.assert_close(output['queries'], single, rtol=1e-4, atol=2e-5)
        order = torch.arange(128, device='cuda').flip(0)
        permuted = model(**arguments, query_records=model.query_records[order])['queries']
        torch.testing.assert_close(output['queries'][:, order], permuted, rtol=0, atol=0)
    checks.extend([dict(name='batch_consistency', passed=True, rtol=1e-4, atol=2e-5),
                   dict(name='fixed_query_permutation', passed=True)])
    saved_path = c.PRIVATE / 'acceptance' / 'restore.pt'
    atomic_torch_save(saved_path, dict(model=model.state_dict()))
    restored, _ = build('Mamba3-Direct', c.SEEDS[0])
    restored.load_state_dict(torch.load(saved_path, map_location='cpu', weights_only=True)['model'], strict=True)
    assert parameter_hash(restored) == parameter_hash(model)
    restored = restored.cuda().eval()
    with torch.no_grad():
        recovered = restored(**arguments)
        torch.testing.assert_close(output['queries'], recovered['queries'], rtol=0, atol=0)
        torch.testing.assert_close(output['anchor'], recovered['anchor'], rtol=0, atol=0)
    checks.append(dict(name='checkpoint_independent_restore', passed=True))
    c.write(c.PUBLIC / 'ENGINEERING_ACCEPTANCE.json', dict(status='PASS', checks=checks,
        optimizer_updates=0, discarded_debug_updates=0, target_arrays_read=False,
        upstream_raw_cycle_certification=False))
    c.write(c.PUBLIC / 'INITIALIZER_AUTHENTICATION.json', dict(status='PASS', initializations=initializations,
        optimizer_updates=0, selected_weights_loaded=False, target_arrays_read=False))
    code = {path.relative_to(c.ROOT).as_posix(): c.sha(path)
            for path in (c.ROOT / 'scripts/viq10lodo_mamba3_direct').glob('*.py')}
    for folder in ('viq10lodo_official_mamba',):
        for path in (c.ROOT / 'scripts' / folder).glob('*.py'):
            code[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for relative in ('scripts/common_flow_state_encoder_factorial/model.py',
                     'scripts/state_dynamics_shared_flow/model.py',
                     'scripts/mamba_flow_fair_confirmation/train.py',
                     'scripts/mamba_flow_fair_confirmation/journal.py',
                     'scripts/signal_only_4lodo_epo/metrics.py', 'scripts/viq10lodo/common.py',
                     'scripts/viq10lodo/data.py'):
        code[relative] = c.sha(c.ROOT / relative)
    artifacts = {c.SPEC.relative_to(c.ROOT).as_posix(): c.sha(c.SPEC)}
    for path in (c.PUBLIC / 'ENGINEERING_ACCEPTANCE.json', c.PUBLIC / 'INITIALIZER_AUTHENTICATION.json',
                 old.CONFIG / 'OFFICIAL_SOURCES.json', old.PUBLIC / 'INITIALIZER_AUTHENTICATION.json'):
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for seed in c.SEEDS:
        path, _ = old.base_initializer(seed)
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    lock = dict(status='IMMUTABLE_SOURCE_TRAIN_LOCK', new_fits=30, units=c.units(),
        initializations=initializations, code_sha256=code, artifact_sha256=artifacts,
        configuration=configuration('Mamba3-Direct'),
        source_only_selection=True, target_scored=False, posthoc_target_selected_seeds=True, unix=time.time())
    c.write(c.REPORT / 'EXPERIMENT_LOCK.json', lock)
    c.verify_lock()
    print('MAMBA3_DIRECT_ACCEPTANCE_AND_LOCK_PASS', c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
          metadata['parameters'], flush=True)


if __name__ == '__main__':
    main()
