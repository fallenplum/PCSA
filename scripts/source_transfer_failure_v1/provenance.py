"""Read-only base-commit reports, lineage, coefficients and selected weights."""
from __future__ import annotations

import subprocess

from . import common as c


def _git(*args):
    return subprocess.run(['git', *args], cwd=c.ROOT, capture_output=True,
                          check=True).stdout


def collect():
    c.require(_git('branch', '--show-current').decode().strip() == c.BRANCH, 'WRONG_RESEARCH_BRANCH')
    prior = c.read(c.PUBLIC / 'PRIOR_ART_SOURCES.json')
    documents, unavailable = [], []
    for item in prior['local_evidence']:
        p = c.ROOT / item['path']
        value = {**item}
        try:
            blob = _git('rev-parse', c.BASE + ':' + item['path']).decode().strip()
            raw = _git('cat-file', 'blob', blob)
            c.require(raw == p.read_bytes() and c.sha(p) == item['sha256'], 'BASE_DOCUMENT_BYTES_CHANGED')
            value.update(status='AVAILABLE_VERIFIED', git_blob_sha1=blob)
        except Exception as error:
            value.update(status='UNAVAILABLE', error_type=type(error).__name__)
            unavailable.append({'kind': 'base_document', 'path': item['path']})
        documents.append(value)

    data = c.data_manifest()
    roles = []
    private_roles = []
    for split, entry in data['splits'].items():
        for role in ('train', 'val', 'test'):
            try:
                ref = entry['roles']['test_prefix' if role == 'test' else role]
                path = c.resolve_ref(ref)
                pack = c.load_npz(path, ('ids', 'sources', 'split_groups', 'anchor'))
                scalers = {name: {**item, 'verified': bool(c.resolve_ref(item))}
                           for name, item in entry['scalers'].items()}
                row = {'source': entry['source'], 'split': split, 'role': role,
                       'status': 'AVAILABLE_VERIFIED', 'batteries': len(pack['ids']),
                       'groups': len(set(map(str, pack['split_groups']))),
                       'identity_sha256': c.array_sha({k: pack[k] for k in ('ids', 'sources', 'split_groups', 'anchor')}),
                       'prefix_archive': ref, 'original_source_train_scalers': scalers,
                       'new_split': False, 'new_labels': False, 'test_role_globally_unseen': False}
                private_roles.append({**row, 'ids': list(map(str, pack['ids'])),
                                      'split_groups': list(map(str, pack['split_groups']))})
            except Exception as error:
                row = {'source': entry['source'], 'split': split, 'role': role,
                       'status': 'UNAVAILABLE', 'error_type': type(error).__name__}
                unavailable.append({'kind': 'role', 'split': split, 'role': role})
            roles.append(row)

    old_references = c.read(c.QSR_PRIVATE / 'OLD_BASELINE_REFERENCE_INVENTORY.json')
    qsr_lock = c.read(c.QSR_REPORT / 'EXPERIMENT_LOCK.json')
    c.require(c.sha(c.QSR_PRIVATE / 'OLD_BASELINE_REFERENCE_INVENTORY.json') == qsr_lock['reference_inventory_sha256'],
              'FROZEN_COEFFICIENT_INVENTORY_CHANGED')
    coefficients = []
    for source_key in ('ISU', 'MATR_A', 'MATR_B'):
        for old in old_references[source_key]:
            row = {k: old.get(k) for k in ('source', 'split', 'budget', 'model_alias', 'selected_alpha', 'selected_index')}
            row.update(information_budget_comparison='primary_A' if old['budget'] == 'A' else 'historical_plus_M_context_only',
                       new_fit=False, new_reselection=False)
            try:
                refs = {k: v for k, v in old.items() if isinstance(v, dict) and {'root', 'path', 'sha256'} <= set(v)}
                for value in refs.values():
                    c.resolve_ref(value)
                row.update(status='AVAILABLE_VERIFIED', artifacts=refs)
            except Exception as error:
                row.update(status='UNAVAILABLE', error_type=type(error).__name__)
                unavailable.append({'kind': 'coefficient', 'model': old['model_alias'], 'split': old['split']})
            coefficients.append(row)

    neural = []
    ledgers = [(c.V1_PRIVATE, 'ISU_TRAINING_RECEIPTS.json'),
               (c.V1_PRIVATE, 'MATR_TRAINING_RECEIPTS.json'),
               (c.V2_PRIVATE, 'P1_TRAINING_RECEIPTS.json'),
               (c.V2_PRIVATE, 'P2_TRAINING_RECEIPTS.json'),
               (c.QSR_PRIVATE, 'P1_TRAINING_RECEIPTS.json')]
    for root, filename in ledgers:
        for receipt in c.read(root / filename):
            row = {k: receipt.get(k) for k in ('unit_id', 'source', 'split', 'model', 'arm', 'seed', 'budget',
                                              'selected_checkpoint_sha256', 'selected_state_sha256', 'best_step')}
            try:
                directory = root / 'runs' / receipt['unit_id']
                c.require(c.sha(directory / 'selected.pt') == receipt['selected_checkpoint_sha256'], 'SELECTED_WEIGHT_CHANGED')
                expected = receipt.get('private_artifact_sha256', {}).get('source_val.npz')
                if expected:
                    c.require(c.sha(directory / 'source_val.npz') == expected, 'FROZEN_VALIDATION_PREDICTION_CHANGED')
                row.update(status='AVAILABLE_VERIFIED', source_validation_sha256=expected,
                           receipt_sha256=c.sha(directory / 'receipt.json'), new_training=False)
            except Exception as error:
                row.update(status='UNAVAILABLE', error_type=type(error).__name__)
                unavailable.append({'kind': 'neural_selection', 'unit_id': receipt['unit_id']})
            neural.append(row)

    result = {'status': 'COMPLETE' if not unavailable else 'PARTIAL_UNAVAILABLE',
              'base_commit': c.BASE, 'branch': c.BRANCH, 'documents': documents,
              'roles': roles, 'coefficients': coefficients, 'selected_neural_artifacts': neural,
              'unavailable': unavailable, 'new_neural_training': 0, 'new_optimizer_updates': 0,
              'new_Ridge_fits_by_provenance': 0, 'old_QSR_stop_and_old_reports_preserved': True,
              'data_manifest_sha256': c.sha(c.QSR_PRIVATE / 'DATA_MANIFEST.json'),
              'native_manifest_sha256': c.sha(c.BRIDGE_PRIVATE / 'P0_DATA_MANIFEST.json'),
              'old_coefficient_inventory_sha256': c.sha(c.QSR_PRIVATE / 'OLD_BASELINE_REFERENCE_INVENTORY.json'),
              'metric_definition': 'native .2*(encoded prediction-target); cell then protocol group then source then split then seed; no prediction ensemble',
              'historical_test_use': 'frozen descriptive reproduction only; not model/subset/threshold selection',
              'path_resolution': {'task_named_BatteryLife_repository_has_base_commit': False,
                                  'used_exact_PCSA_commit_in_separate_worktree': True,
                                  'no_BatteryLife_writes_or_data_replacement': True}}
    c.write(c.PRIVATE / 'SOURCE_ROLE_IDENTITIES.json', private_roles)
    c.public_guard(result)
    c.write(c.PUBLIC / 'SOURCE_ARTIFACTS.json', result)
    return result
