"""Freeze all existing cells and split files before recovering cycle origins."""
from collections import Counter
import shutil
from . import common as c


def freeze():
    original = c.SIGNAL / '.cache/signal_only_4lodo_epo_v1'
    manifest_path = original / 'DATA_MANIFEST.json'
    if c.sha(manifest_path) != c.ORIGINAL_SIGNAL_MANIFEST_SHA256:
        raise RuntimeError('ORIGINAL_AUDITED_MANIFEST_IDENTITY_CHANGED')
    manifest = c.read(manifest_path)
    cells = manifest['cells']
    if len(cells) != 576:
        raise RuntimeError('EXPECTED_ORIGINAL_576_CELL_COHORT')
    domain_counts = Counter(row['domain'] for row in cells.values())
    rows = []
    public_folds = []
    for fold in c.FOLDS:
        identity = manifest['folds'][fold]['roles']
        source = original / identity['path']
        if c.sha(source) != identity['sha256']:
            raise RuntimeError('FROZEN_ORIGINAL_ROLE_FILE_CHANGED')
        roles = c.read(source)
        population = [name for role in ('train', 'val', 'test') for name in roles[role]]
        if len(population) != len(set(population)) or set(population) != set(cells):
            raise RuntimeError('ORIGINAL_SPLIT_DOES_NOT_PARTITION_FROZEN_COHORT')
        expected_target = {name for name, row in cells.items() if row['domain'] == fold}
        if set(roles['test']) != expected_target:
            raise RuntimeError('ORIGINAL_TARGET_DOMAIN_IDENTITY_MISMATCH')
        target = c.PRIVATE / 'frozen_roles' / (fold + '.json')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and c.sha(target) != identity['sha256']:
            raise RuntimeError('REFUSE_REPLACING_DIFFERENT_FROZEN_ROLE_FILE')
        shutil.copyfile(source, target)
        public_folds.append(dict(fold=fold, role_file_sha256=identity['sha256'],
                                 counts={key: len(value) for key, value in roles.items()},
                                 role_membership_ids_sha256={key: c.names_sha(value)
                                                            for key, value in roles.items()}))
        rows.append(dict(fold=fold, roles_path=target.relative_to(c.ROOT).as_posix(),
                         roles_sha256=identity['sha256']))
    c.write(c.PRIVATE / 'FROZEN_COHORT.json', dict(
        cells={name: dict(domain=row['domain'], raw_sha256=row['raw_file_declared_sha256'])
               for name, row in sorted(cells.items())},
        original_manifest_sha256=c.sha(manifest_path), folds=rows))
    c.write(c.PUBLIC / 'COHORT_AND_SPLITS_FROZEN.json', dict(
        status='ORIGINAL_576_CELLS_AND_FOUR_SPLITS_FROZEN',
        batteries=len(cells), domains=dict(sorted(domain_counts.items())),
        cohort_ids_sha256=c.names_sha(cells), folds=public_folds,
        original_manifest_sha256=c.sha(manifest_path),
        sample_removal_or_role_reassignment=False))
    previous = c.read(c.PREVIOUS / 'configs/self_reference_selection_factorial_v1/SPEC.json')
    units = [dict(name=f'{fold}_{arm}_seed{seed}', fold=fold, arm=arm,
                  seed=seed, action='new_train', status='WAITING_FOR_DATA_ACCEPTANCE')
             for seed in c.SEEDS for fold in c.FOLDS for arm in c.ARMS]
    specification = dict(status='TRAINING_REGISTRY_FIXED_DATA_CONTRACT_PENDING',
                         base_commit=c.BASE, branch=c.BRANCH, stage=c.STAGE,
                         new_fits=16, reused_selected_models=0,
                         max_new_successful_updates=64000,
                         training=previous['training'],
                         reference=previous['reference'],
                         architecture_parameters=100525, units=units,
                         target_selection_or_tuning=False,
                         physical_cycle_origin_and_RPT_policy='PENDING_ORIGINAL_SOURCE_EVIDENCE',
                         reference_coordinate='first20_certified_physical_slots_under_same_origin',
                         label_and_anchor_coordinate='documented_physical_cycle;pending_real_reconstruction',
                         prior_record_scalers_reused=False,
                         prior_record_labels_only_reusable_after_certified_coordinate_join=True)
    c.write(c.CONFIG / 'SPEC.json', specification)
    print('FIXED_COHORT_AND_16_TRAINING_UNITS', len(cells), len(units), flush=True)
    return specification


if __name__ == '__main__':
    freeze()
