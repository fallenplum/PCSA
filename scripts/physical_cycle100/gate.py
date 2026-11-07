"""Keep training closed while original experiment reconstruction is incomplete.

A declarative PASS receipt cannot open this gate. Full raw-source rebuilding,
physical coordinate joining, scaler recomputation and array replay must be
implemented and independently accepted before replacing this blocking entry.
"""
from . import common as c
from .contract import DataContractError


def verify_frozen_inputs():
    manifest = c.SIGNAL / '.cache/signal_only_4lodo_epo_v1/DATA_MANIFEST.json'
    if c.sha(manifest) != c.ORIGINAL_SIGNAL_MANIFEST_SHA256:
        raise DataContractError('ORIGINAL_AUDITED_MANIFEST_IDENTITY_CHANGED')
    original = c.read(manifest)
    frozen = c.read(c.PRIVATE / 'FROZEN_COHORT.json')
    expected = {name: dict(domain=row['domain'], raw_sha256=row['raw_file_declared_sha256'])
                for name, row in original['cells'].items()}
    if len(expected) != 576 or frozen['cells'] != expected:
        raise DataContractError('FROZEN_COHORT_OR_RAW_IDENTITIES_CHANGED')
    if frozen['original_manifest_sha256'] != c.ORIGINAL_SIGNAL_MANIFEST_SHA256:
        raise DataContractError('FROZEN_COHORT_MANIFEST_BINDING_CHANGED')
    for fold in c.FOLDS:
        path = c.PRIVATE / 'frozen_roles' / (fold + '.json')
        if c.sha(path) != original['folds'][fold]['roles']['sha256']:
            raise DataContractError('FROZEN_ROLES_CHANGED')
    return frozen


def require_data_acceptance():
    verify_frozen_inputs()
    # Declared certificates are insufficient while original files and the real
    # reconstruction/array replay remain unavailable for the complete cohort.
    raise DataContractError('FULL_576_RAW_RECONSTRUCTION_AND_ARRAY_REPLAY_NOT_AVAILABLE')


def record_entry_status():
    try:
        require_data_acceptance()
    except DataContractError as error:
        status = dict(status='STAGE1_NOT_ACCEPTED_STAGE2_NOT_STARTED',
                      reason=str(error), registered_formal_trainings=16,
                      formal_trainings_started=0, formal_trainings_completed=0,
                      successful_optimizer_updates=0,
                      old_provided_record_archives_promoted_to_physical_cycles=False,
                      gate_is_explicitly_closed_pending_real_reconstruction=True,
                      declared_json_PASS_can_authorize_training=False)
        c.write(c.PUBLIC / 'TRAINING_ENTRY_STATUS.json', status)
        return status
    raise RuntimeError('TRAINING_GATE_MUST_REMAIN_CLOSED_WITHOUT_IMPLEMENTED_RAW_REPLAY')


if __name__ == '__main__':
    result = record_entry_status()
    print(result['status'], flush=True)
