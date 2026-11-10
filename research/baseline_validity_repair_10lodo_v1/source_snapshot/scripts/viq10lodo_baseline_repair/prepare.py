"""Freeze each architecture before its first source-training unit."""
import argparse
from pathlib import Path
import time

from . import common as c


HISTORICAL_ARMS = ('PatchTST-VIQ', 'iTransformer-VIQ', 'CPMLP-VIQ', 'TimeMixerPP-VIQ')


def configuration(arm):
    if arm in HISTORICAL_ARMS:
        return dict(c.read(c.ROOT / 'configs/viq_only_10lodo_extension_v1/SPEC.json')['configurations'][arm])
    if arm == 'RUL-Mamba-VIQ':
        from .official_models.rul_mamba import official_config
        native = official_config()
        return dict(optimizer='Ranger', learning_rate=0.001, weight_decay=0., betas=[0.95,0.999],
                    eps=1e-5, effective_batch=16, microbatch=4, train_epochs=200, patience=20,
                    precision='FP32', gradient_clip=0.2, scheduler='ReduceLROnPlateau',
                    least_epochs=0, drop_last=True, loss='MSE', operator_backend='official_pytorch',
                    official_model_config=native, selection='native_point_weighted_MAPE',
                    main_loss_adaptation='user_confirmed_masked_MSE_instead_of_official_SMAPE',
                    native_selection_adaptation='official val_loss replaced by common source native point MAPE')
    from .official_models.models import official_config
    native = official_config(arm)
    training = native['training']
    return dict(optimizer=training['optimizer'], learning_rate=training['learning_rate'],
                weight_decay=training['weight_decay'], betas=list(training.get('betas',[0.9,0.999])),
                eps=1e-8, effective_batch=32, microbatch=2,
                train_epochs=training['train_epochs'],
                patience=training['patience'] if training['patience'] is not None else training['train_epochs']+1,
                least_epochs=0, precision='FP32', gradient_clip=None,
                scheduler='type1' if arm=='S-Mamba-VIQ' else 'StepLR',
                drop_last=False, loss='MSE', operator_backend='official_cuda',
                official_model_config=native, selection='native_point_weighted_MAPE',
                precision_adaptation='FP32 task protocol; native Samba training declares precision16',
                native_selection_adaptation='official validation loss replaced by common source native point MAPE')


def freeze(arm, refresh_unstarted=False):
    config = configuration(arm)
    config_path = c.CONFIG / 'arms' / (arm + '.json')
    lock_path = c.arm_lock_path(arm)
    if lock_path.exists() and refresh_unstarted:
        for unit in c.units():
            if unit['arm'] == arm and (
                (c.PRIVATE / 'fits' / unit['name'] / 'BEGIN.json').exists()
                or (c.PUBLIC / 'fits' / (unit['name'] + '.json')).exists()):
                raise ValueError('CANNOT_REFRESH_STARTED_ARM')
        c.write(c.PRIVATE / 'prelaunch_lock_versions' / (arm + '_' + c.sha(lock_path) + '.json'),
                c.read(lock_path))
        lock_path.unlink()
    if lock_path.exists():
        return c.verify_lock(arm)
    c.write(config_path, config)
    package = Path(__file__).parent
    files = [package / name for name in ('common.py','io.py','model.py','train_native.py','run_unit.py')]
    files += [c.ROOT / 'scripts/viq10lodo/data.py', c.ROOT / 'scripts/viq10lodo/common.py',
              c.ROOT / 'scripts/signal_only_4lodo_epo/metrics.py',
              c.ROOT / 'scripts/signal_only_4lodo_epo/train.py',
              c.ROOT / 'scripts/mamba_flow_fair_confirmation/journal.py']
    if arm in HISTORICAL_ARMS:
        adapter = {'PatchTST-VIQ':'patch_itransformer.py','iTransformer-VIQ':'patch_itransformer.py',
                   'CPMLP-VIQ':'cpmlp.py','TimeMixerPP-VIQ':'timemixerpp.py'}[arm]
        files += [c.ROOT / 'scripts/viq10lodo_extension/model.py',
                  c.ROOT / 'scripts/viq10lodo_extension' / adapter]
    else:
        files += list((package / 'official_models').glob('*.py'))
        if arm == 'RUL-Mamba-VIQ':
            files += [package/'rul_train_native.py',package/'run_rul_unit.py']
    artifacts = [config_path, c.ROOT / '.cache/viq_only_10lodo_v1/data/DATA_MANIFEST.json']
    if arm not in HISTORICAL_ARMS:
        artifacts += [path for path in (package/'official_models/vendor').rglob('*')
                      if path.is_file() and '__pycache__' not in path.parts]
    for fold in c.FOLDS:
        data = c.ROOT / '.cache/viq_only_10lodo_v1/data/folds' / fold
        artifacts += [data / name for name in ('train.json','val.json','roles.json','scaler.json')]
    data_manifest = c.read(artifacts[1])
    if data_manifest['cohort_batteries'] != 576 or set(data_manifest['folds']) != set(c.FOLDS):
        raise ValueError('FROZEN_576_COHORT_REQUIRED')
    lock = dict(status='SOURCE_TRAIN_LOCK', arm=arm, configuration=config, seeds=list(c.SEEDS),
                folds=list(c.FOLDS), units=[unit for unit in c.units() if unit['arm']==arm],
                code_sha256={str(p.relative_to(c.ROOT)):c.sha(p) for p in files},
                artifact_sha256={str(p.relative_to(c.ROOT)):c.sha(p) for p in artifacts},
                created_unix=time.time(), target_opened=False, input_contract='VIQ_only_record100',
                physical_cycle_claim=False, reuse_requires_separate_source_authentication=True)
    c.write(lock_path,lock)
    c.verify_lock(arm)
    return lock


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',required=True,choices=c.ARMS)
    parser.add_argument('--refresh-unstarted',action='store_true')
    args=parser.parse_args()
    value=freeze(args.arm,refresh_unstarted=args.refresh_unstarted)
    print('ARM_LOCKED',args.arm,len(value['units']),flush=True)
