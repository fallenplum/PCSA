from pathlib import Path
import time
import numpy as np
import torch
from . import common as c
from .model import build
from .train import configuration
from .io import inputs

def certify_reuse():
    root = c.ROOT.parent / 'pcsa_self_reference_selection_20261107'
    stage = 'self_reference_selection_factorial_v1'
    private = root / '.cache' / stage
    public = root / 'results' / stage
    old_lock = c.read(root / 'report' / stage / 'EXPERIMENT_LOCK.json')
    old_units = c.read(root / 'configs' / stage / 'SPEC.json')['units']
    data_bindings = c.read(private / 'DATA_BINDINGS.json')
    auxiliary_bindings = c.read(private / 'AUXILIARY_BINDINGS.json')
    old_auth = c.read(public / 'INPUT_REUSE_AUTHENTICATION.json')
    rows = []
    fields = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'target_encoded',
              'loss_mask', 'score_mask', 'legacy_score_mask', 'anchor_label_encoded',
              'anchor_capacity_state', 'original_target_mask', 'scaler_sha256')
    for fold in ('HUST', 'RWTH', 'ISU_ILCC', 'MATR'):
        for role in ('train', 'val'):
            pack = c.load_data(fold, role)
            original = Path(data_bindings[fold + '/' + role])
            assert c.sha(original) == old_auth['archives'][fold + '/' + role]['sha256']
            with np.load(original, allow_pickle=False) as archive:
                for field in fields:
                    np.testing.assert_array_equal(pack[field], archive[field], err_msg=fold + '/' + role + '/' + field)
            with np.load(private / 'views' / fold / (role + '.npz'), allow_pickle=False) as archive:
                np.testing.assert_array_equal(pack['ids'], archive['ids'])
                np.testing.assert_array_equal(pack['reference'], archive['reference'])
            if role == 'train':
                with np.load(auxiliary_bindings[fold], allow_pickle=False) as archive:
                    np.testing.assert_array_equal(pack['capacity_state'], archive['capacity_state'])
        for arm in c.NEW_ARMS:
            old_unit = next(unit for unit in old_units if (unit['fold'], unit['arm'], unit['seed']) == (fold, arm, 2024))
            receipt_path = public / 'fits' / (old_unit['name'] + '.json')
            receipt = c.read(receipt_path)
            assert receipt['status'] == 'COMPLETE'
            assert receipt['lock_sha256'] == c.sha(root / 'report' / stage / 'EXPERIMENT_LOCK.json')
            assert receipt['configuration'] == configuration(arm)
            selected = private / 'fits' / old_unit['name'] / 'selected.pt'
            assert c.sha(selected) == receipt['selected_checkpoint_sha256']
            checkpoint = torch.load(selected, map_location='cpu', weights_only=False)
            network, metadata = build(arm, 2024)
            assert checkpoint['initial_state_sha256'] == metadata['initial_state_sha256']
            rows.append(dict(arm=arm, fold=fold, seed=2024, old_name=old_unit['name'],
                             selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
                             fit_receipt_sha256=c.sha(receipt_path), source_arrays_exact=True,
                             initial_state_sha256=metadata['initial_state_sha256']))
    assert len(rows) == 24
    c.write(c.PUBLIC / 'REUSE_AUTHENTICATION.json', dict(status='PASS', reused_factor_units=24,
            units=rows, source_inputs_labels_masks_reference_auxiliary_and_initializers_exact=True,
            target_labels_read=False))

def main():
    certify_reuse()
    initializations = {}
    for arm in c.NEW_ARMS:
        for seed in c.SEEDS:
            network, metadata = build(arm, seed)
            assert metadata['parameters'] == metadata['active_parameters'] == 100525
            initializations[arm + '/' + str(seed)] = metadata
    pack = c.load_data('CALCE', 'train')
    checks = []
    for arm in c.NEW_ARMS:
        network, metadata = build(arm, 31415)
        network = network.cuda().eval()
        arguments = inputs(pack, slice(0, 2), 'cuda')
        result = network(**arguments)
        assert torch.isfinite(result['queries']).all()
        result['queries'].square().sum().backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in network.parameters())
        assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0 for parameter in network.parameters())
        with torch.no_grad():
            before = network(**arguments, cutoff=40)['queries']
            altered = {key: value.clone() for key, value in arguments.items()}
            altered['raw'][:, 40:] = torch.nan
            altered['reference'][:, 40:] = torch.nan
            after = network(**altered, cutoff=40)['queries']
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        checks.append(dict(arm=arm, parameters=metadata['parameters'], finite_gradient=True,
                           prefix_isolation_exact=True, optimizer_updates=0))
        del network, result
        torch.cuda.empty_cache()
    c.write(c.PUBLIC / 'ENGINEERING_ACCEPTANCE.json', dict(status='PASS', checks=checks,
            optimizer_updates=0, target_labels_read=False))
    code = {path.relative_to(c.ROOT).as_posix(): c.sha(path)
            for path in (c.ROOT / 'scripts/viq10lodo_factorial_extension').glob('*.py')}
    for relative in ('scripts/common_flow_state_encoder_factorial/model.py',
                     'scripts/mamba_flow_fair_confirmation/train.py',
                     'scripts/signal_only_4lodo_epo/metrics.py',
                     'scripts/viq10lodo/data.py', 'scripts/viq10lodo/common.py'):
        code[relative] = c.sha(c.ROOT / relative)
    artifacts = {c.SPEC.relative_to(c.ROOT).as_posix(): c.sha(c.SPEC)}
    for seed in c.SEEDS:
        path, _ = c.initializer(seed)
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for path in c.PUBLIC.glob('*.json'):
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    relative = '.cache/viq_only_10lodo_v1/data/DATA_MANIFEST.json'
    artifacts[relative] = c.sha(c.ROOT / relative)
    lock = dict(status='IMMUTABLE_SOURCE_TRAIN_LOCK', new_fits=156, reused_factor_units=84,
                factor_evaluation_units=240, max_new_successful_updates=624000,
                units=c.units(), initializations=initializations, code_sha256=code,
                artifact_sha256=artifacts, posthoc_target_selected_seeds=True, unix=time.time())
    path = c.REPORT / 'EXPERIMENT_LOCK.json'
    assert not path.exists(), 'EXISTING_LOCK_MUST_NOT_BE_OVERWRITTEN'
    c.write(path, lock)
    c.verify_lock()
    print('FACTORIAL_ACCEPTANCE_PASS_AND_FROZEN', c.sha(path), flush=True)

if __name__ == '__main__':
    main()
