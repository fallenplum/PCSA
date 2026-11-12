import time
import numpy as np
import torch
from . import common as c
from .model import build, MambaSLTrajectory, initialized_model, verify_sources
from .io import inputs
from scripts.signal_only_4lodo_epo.model import parameter_hash, _seed
from scripts.signal_only_4lodo_epo.train import atomic_torch_save
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

def main():
    verify_sources()
    authentication = {}
    for unit in c.units():
        if unit['arm'] != 'MambaSL-VIQ':
            continue
        archive = c.PRIVATE / 'initializations' / (unit['name'] + '.pt')
        receipt_path = c.PUBLIC / 'initialization_receipts' / (unit['name'] + '.json')
        if archive.exists() and receipt_path.exists():
            _, metadata = initialized_model(unit)
            authentication[unit['name']] = c.read(receipt_path)
            continue
        with isolated_cpu_seed(_seed(unit['seed'], 'pcsa_official_mambasl_v1/' + unit['fold'])):
            model = MambaSLTrajectory()
        saved = dict(unit=unit, model=model.state_dict(), untrained=True, optimizer_updates=0,
                     initial_state_sha256=parameter_hash(model))
        atomic_torch_save(archive, saved)
        receipt = dict(status='AUTHENTICATED_UNTRAINED_NATIVE_INITIALIZER', unit=unit,
                       archive_sha256=c.sha(archive), initial_state_sha256=parameter_hash(model),
                       parameters=sum(parameter.numel() for parameter in model.parameters()),
                       optimizer_updates=0, target_arrays_read=False)
        c.write(receipt_path, receipt)
        authentication[unit['name']] = receipt
    initializations = {}
    for seed in c.SEEDS:
        model, metadata = build('Mamba3-Flow', seed)
        initializations['Mamba3-Flow/' + str(seed)] = metadata
        atomic_torch_save(c.PRIVATE / 'initializations' / ('Mamba3_seed' + str(seed) + '.pt'),
                          dict(model=model.state_dict(), untrained=True, optimizer_updates=0,
                               initial_state_sha256=metadata['initial_state_sha256']))
    c.write(c.PUBLIC / 'INITIALIZER_AUTHENTICATION.json', dict(status='PASS', native_units=authentication,
            flow_initializations=initializations, optimizer_updates=0, target_arrays_read=False))
    checks = []
    pack = c.load_data('CALCE', 'train')
    for arm in c.ARMS:
        unit = next(unit for unit in c.units() if unit['arm'] == arm)
        model, metadata = initialized_model(unit) if arm == 'MambaSL-VIQ' else build(arm, unit['seed'])
        model = model.cuda().eval()
        arguments = inputs(pack, slice(0, 2), 'cuda')
        output = model(**arguments)
        assert torch.isfinite(output['queries']).all() and torch.isfinite(output['anchor']).all()
        output['queries'].square().mean().backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        participating = sum(parameter.numel() for parameter in model.parameters() if parameter.grad is not None)
        assert participating > 0
        with torch.no_grad():
            single = torch.cat([model(**{key: value[index:index+1] for key, value in arguments.items()})['queries'] for index in range(2)])
            torch.testing.assert_close(output['queries'], single, rtol=1e-4, atol=2e-5)
            invalid = {key: value.clone() for key, value in arguments.items()}
            invalid['raw'][~invalid['point_mask']] = torch.nan
            torch.testing.assert_close(output['queries'], model(**invalid)['queries'], rtol=0, atol=0)
            if arm == 'Mamba3-Flow':
                before = model(**arguments, cutoff=40)['queries']
                invalid = {key: value.clone() for key, value in arguments.items()}
                invalid['raw'][:, 40:] = torch.nan
                after = model(**invalid, cutoff=40)['queries']
                torch.testing.assert_close(before, after, rtol=0, atol=0)
        checks.append(dict(arm=arm, parameters=metadata['parameters'], gradient_participating_parameters=participating,
                           finite_forward_and_gradient=True, invalid_input_isolation=True,
                           batch_restore_tolerance=dict(rtol=1e-4, atol=2e-5), optimizer_updates=0))
        print('OFFICIAL_BASELINE_GPU_ACCEPTED', arm, metadata['parameters'], flush=True)
        del model, output
        torch.cuda.empty_cache()
    c.write(c.PUBLIC / 'ENGINEERING_ACCEPTANCE.json', dict(status='PASS', checks=checks,
            optimizer_updates=0, target_labels_read=False))
    code = {path.relative_to(c.ROOT).as_posix(): c.sha(path)
            for path in (c.ROOT / 'scripts/viq10lodo_official_mamba').glob('*.py')}
    for relative in ('scripts/common_flow_state_encoder_factorial/model.py',
                     'scripts/mamba_flow_fair_confirmation/train.py',
                     'scripts/signal_only_4lodo_epo/metrics.py', 'scripts/viq10lodo/common.py',
                     'scripts/viq10lodo/data.py'):
        code[relative] = c.sha(c.ROOT / relative)
    artifacts = {c.SPEC.relative_to(c.ROOT).as_posix(): c.sha(c.SPEC)}
    path = c.CONFIG / 'OFFICIAL_SOURCES.json'
    artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for path in c.PUBLIC.glob('*.json'):
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for seed in c.SEEDS:
        path, _ = c.base_initializer(seed)
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    lock = dict(status='IMMUTABLE_SOURCE_TRAIN_LOCK', new_fits=60, units=c.units(),
                initializations=initializations, code_sha256=code, artifact_sha256=artifacts,
                source_only_selection=True, posthoc_target_selected_seeds=True, unix=time.time())
    path = c.REPORT / 'EXPERIMENT_LOCK.json'
    assert not path.exists(), 'EXISTING_LOCK_MUST_NOT_BE_OVERWRITTEN'
    c.write(path, lock)
    c.verify_lock()
    print('OFFICIAL_BASELINES_ACCEPTANCE_PASS_AND_FROZEN', c.sha(path), flush=True)

if __name__ == '__main__':
    main()
