"""Final read-only delivery checks; no model construction or training."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.mamba_flow_fair_confirmation import common as c
from scripts.mamba_flow_fair_confirmation import publication


def main():
    lock = c.read(c.LOCK)
    lock_sha = c.sha(c.LOCK)
    complete_path = c.PUBLIC / 'COMPLETE.json'
    complete = c.read(complete_path)
    c.require(complete['status'] == 'COMPLETE_VERIFIED', 'INCOMPLETE_DELIVERY')
    c.require(lock_sha == complete['lock_sha256'] ==
        'db0530e2daac9999279ad2965447c9c9bf2d73d6a909fb362d3f7deb26938594',
        'ORIGINAL_LOCK_CHANGED')
    c.require(c.sha(c.CONFIG) == lock['config_sha256'], 'CONFIG_CHANGED')
    for key in ('code_sha256', 'document_sha256'):
        for rel, digest in lock[key].items():
            c.require(c.sha(ROOT / rel) == digest, 'FROZEN_FILE_CHANGED_' + rel)
    bound = [('INPUT_EQUIVALENCE.json', 'input_equivalence_sha256'),
        ('REUSE_AUTHENTICATION.json', 'reuse_authentication_sha256'),
        ('LOSS_SCALE_TESTS.json', 'loss_scale_tests_sha256'),
        ('EXECUTION_ENVIRONMENT.json', 'execution_environment_sha256'),
        ('SYNTHETIC_PROFILE.json', 'synthetic_profile_sha256')]
    for name, key in bound:
        c.require(c.sha(c.PUBLIC / name) == lock[key], 'FROZEN_ACCEPTANCE_CHANGED_' + name)
    for row in complete['outputs']:
        c.require(c.sha(ROOT / row['path']) == row['sha256'], 'COMPLETE_OUTPUT_CHANGED')
    replay_path = c.PUBLIC / 'INDEPENDENT_REPLAY.json'
    seal_path = c.PUBLIC / 'SOURCE_SELECTION_SEAL.json'
    replay, seal = c.read(replay_path), c.read(seal_path)
    c.require(c.sha(replay_path) == complete['independent_replay_sha256'] and
        replay['status'] == 'PASS', 'REPLAY_CHANGED')
    c.require(c.sha(seal_path) == complete['source_selection_seal_sha256'] and
        seal['new_target_scored_at_seal'] is False, 'SOURCE_SEAL_CHANGED')
    validation_count = 0
    for unit in c.units():
        name = unit['name']
        fit = c.read(c.PUBLIC / 'fits' / (name + '.json'))
        target = c.read(c.PUBLIC / 'target_receipts' / (name + '.json'))
        root = c.PRIVATE / 'fits' / name
        c.require(fit['status'] == target['status'] == 'COMPLETE', 'UNIT_INCOMPLETE')
        c.require(fit['unit'] == target['unit'] == unit, 'UNIT_IDENTITY_CHANGED')
        c.require(c.sha(c.PUBLIC / 'fits' / (name + '.json')) ==
            seal['unit_receipts'][name], 'SEALED_RECEIPT_CHANGED')
        c.require(fit['selected_checkpoint_sha256'] == target['selected_checkpoint_sha256']
            and target['source_seal_sha256'] == c.sha(seal_path), 'TARGET_IDENTITY_CHANGED')
        for filename in ('BEGIN.json', 'selected.pt', 'last.pt', 'history.json',
                'source_validation.npz', 'per_cell_source_validation.json'):
            c.require((root / filename).is_file(), 'LOCAL_ARTIFACT_MISSING_' + filename)
        c.require(c.sha(root / 'history.json') == fit['history_sha256'], 'HISTORY_CHANGED')
        history = c.read(root / 'history.json')
        c.require(len(history) == fit['validation_count'], 'VALIDATION_COUNT_CHANGED')
        validation_count += len(history)
        for row in history:
            for key in ('validation_archive_path', 'per_cell_archive_path'):
                path = (root / row[key]).resolve()
                c.require(path.is_relative_to(root.resolve()) and path.is_file(),
                    'LOCAL_VALIDATION_ARTIFACT_MISSING')
        for suffix in ('.npz', '_per_cell.json'):
            c.require((c.PRIVATE / 'target' / (name + suffix)).is_file(),
                'LOCAL_TARGET_ARTIFACT_MISSING')
    c.require(validation_count == replay['validation_snapshots_recomputed'] == 395,
        'FINAL_VALIDATION_COUNT_CHANGED')
    c.require(not list((c.PUBLIC / 'failures').glob('*.json')), 'UNRESOLVED_FAILURE')
    proof_paths = [c.PUBLIC / name for name in (
        'FORMAL_EXECUTION_INDEPENDENT_REVIEW.json', 'FINAL_DATA_REPLAY_AUDIT_INDEX.json',
        'SOURCE_ENGINEERING_LEDGER_AUDIT.json', 'FINAL_SCIENTIFIC_REVIEW.json')]
    proof_paths += [c.REPORT / name for name in (
        'FINAL_SCIENTIFIC_REVIEW.md', 'SOURCE_ENGINEERING_LEDGER_AUDIT.md',
        'TELEMETRY_RECOVERY_ADDENDUM.md', 'PARALLEL_SCHEDULING_ADDENDUM.md')]
    for path in proof_paths:
        c.require(path.is_file(), 'FINAL_PROOF_MISSING')
    scientific = c.read(c.PUBLIC / 'FINAL_SCIENTIFIC_REVIEW.json')
    c.require(scientific['complete_sha256'] == c.sha(complete_path) and
        scientific['independent_replay_sha256'] == c.sha(replay_path), 'REVIEW_BINDING_CHANGED')
    result = dict(status='PASS', complete_sha256=c.sha(complete_path), lock_sha256=lock_sha,
        frozen_code_files_rehashed=len(lock['code_sha256']),
        frozen_documents_rehashed=len(lock['document_sha256']),
        complete_output_hashes_rechecked=len(complete['outputs']),
        registered_training_trajectories=12, final_unresolved=0, final_unstarted=0,
        successful_optimizer_updates=complete['successful_optimizer_updates'],
        selected_and_resume_checkpoint_pairs_present=12,
        source_and_target_prediction_label_mask_archives_present=24,
        validation_prediction_and_cell_archive_pairs_present=validation_count,
        independent_replay_sha256=c.sha(replay_path),
        independent_replay_checks=replay['checks'],
        proof_files=[dict(path=p.relative_to(ROOT).as_posix(), sha256=c.sha(p))
            for p in proof_paths],
        verifier_sha256=c.sha(Path(__file__)),
        new_model_constructions=0, new_model_forwards=0, new_optimizer_updates=0,
        original_automatic_report_and_COMPLETE_unchanged=True,
        previous_stage_149_artifacts_full_rehash_repeated=False,
        current_private_checkpoint_and_prediction_hashes_rehashed=False,
        checkpoint_and_prediction_hash_validation_evidence='existing_complete_independent_replay',
        runtime_parallel_amendment='see_PARALLEL_SCHEDULING_ADDENDUM',
        scope='final_delivery_consistency_and_presence;no_new_scientific_evaluation')
    c.write(c.PUBLIC / 'FINAL_DELIVERY_VERIFICATION.json', result)
    paths = publication.review_public_paths()
    print('FINAL_DELIVERY_PASS', 'public_files_reviewed', len(paths), flush=True)


if __name__ == '__main__':
    main()
