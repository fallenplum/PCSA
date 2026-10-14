"""Final scope and completeness gate for the N40 confirmation branch."""
import csv
import json
import subprocess
from pathlib import Path

from n40_common import ROOT, sha


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def main():
    lock_path = ROOT / 'configs/N40_E3_CONFIRMATION_LOCK.json'
    lock = json.loads(lock_path.read_text(encoding='utf-8-sig'))
    out = ROOT / 'results/n40_confirmation'
    status = json.loads((out / 'RUN_STATUS.json').read_text(encoding='utf-8-sig'))
    decision = json.loads((out / 'FINAL_DECISION.json').read_text(encoding='utf-8-sig'))
    rows = read_csv(out / 'DOMAIN_SEED_RESULTS.csv')
    assert lock['parent_n40_commit'] == 'cd9ba088bdf8e9c375310608d7671686f4c75d11'
    assert len(rows) == 72 and len({(x['task'], x['cell'], x['seed']) for x in rows}) == 72
    assert status['status'] == decision['status'] == 'COMPLETE'
    assert status['completed_fits'] == decision['new_training_fits'] == 56
    assert status['reused_prior_fits'] == decision['reused_existing_fits'] == 16
    assert status['completed_matrix_entries'] == decision['planned_matrix_entries'] == 72
    assert status['selected_checkpoints_verified'] == decision['selected_checkpoints_verified'] == 72
    assert status['training_artifacts_verified'] == decision['hashed_training_artifacts_verified'] == 576
    assert decision['outer_test_assessments'] == 0
    assert decision['CALCE_inner_battery_count'] == 5
    assert (out / 'CALCE_BATTERY_RESULTS.csv').exists()
    report = (ROOT / 'report/n40/E3_CONFIRMATION_REPORT.md').read_text(encoding='utf-8-sig')
    for required in ('3.2425%', 'N39 D1R', 'N39 D3R', 'CALCE', 'seed 2024'):
        assert required in report, ('REPORT_CONTENT', required)
    for path, expected in lock['source_code_sha256'].items():
        assert sha(ROOT / path) == expected, ('LOCKED_SOURCE_HASH', path)
    for fold in lock['fold_arrays']:
        path = ROOT / 'cache/fold_corpora' / f"{fold['outer']}.npz"
        assert sha(path) == fold['sha256'], ('CORPUS_HASH', str(path))

    porcelain = subprocess.check_output(
        ['git', 'status', '--porcelain', '--untracked-files=all'], cwd=ROOT, text=True)
    changed = [line[3:].strip().replace('\\', '/') for line in porcelain.splitlines()]
    allowed = lambda p: (
        p in ('.gitattributes', 'configs/N40_E3_CONFIRMATION_LOCK.json') or
        p == 'report/n40/E3_CONFIRMATION_REPORT.md' or
        (p.startswith('results/n40_confirmation/') and '/.cache/' not in p) or
        (p.startswith('scripts/') and 'n40_confirmation' in Path(p).name and p.endswith('.py'))
    )
    unexpected = [p for p in changed if not allowed(p)]
    assert not unexpected, ('OUT_OF_SCOPE_FILES', unexpected)
    check_path = out / 'DELIVERY_CHECK.json'
    expected_change_count = len(changed) + (0 if check_path.exists() else 1)
    receipt = {
        'status': 'PASS', 'branch': 'codex/n40-e3-seed-domain-confirmation',
        'parent_n40_commit': lock['parent_n40_commit'],
        'confirmation_lock_sha256': sha(lock_path),
        'matrix_entries': 72, 'new_training_fits': 56, 'reused_existing_fits': 16,
        'verified_training_artifacts': 576, 'verified_selected_checkpoints': 72,
        'corpus_hashes_verified': len(lock['fold_arrays']),
        'outer_test_assessments': 0, 'CALCE_battery_count': 5,
        'no_out_of_scope_changes': True,
        'files_in_change_set': expected_change_count,
    }
    check_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
