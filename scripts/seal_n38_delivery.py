"""Seal N38 code, configurations, logs, and result tables for Git delivery."""
from pathlib import Path
import hashlib, json, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/n38'
INVENTORY = OUT / 'DELIVERY_INVENTORY.json'
PARENT = 'c4422c78fd9e4bc27bd4dc722094a0c14ad39894'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if '--verify-git' in sys.argv:
        inventory = json.loads(INVENTORY.read_text(encoding='utf-8'))
        for row in inventory['files']:
            data = (ROOT / row['path']).read_bytes()
            assert digest(data) == row['sha256'] and len(data) == row['bytes']
            blob = subprocess.check_output(['git', 'show', 'HEAD:' + row['path']], cwd=ROOT)
            assert blob == data, row['path']
        assert subprocess.check_output(['git', 'show', 'HEAD:results/n38/DELIVERY_INVENTORY.json'], cwd=ROOT) == INVENTORY.read_bytes()
        changed = subprocess.check_output(['git', 'diff', '--name-only', PARENT, 'HEAD'], cwd=ROOT, text=True).splitlines()
        allowed = {r['path'] for r in inventory['files']} | {'.gitignore', '.gitattributes', 'results/n38/DELIVERY_INVENTORY.json'}
        assert set(changed) <= allowed, set(changed) - allowed
        assert not any(Path(p).suffix.lower() in ('.npz', '.pt', '.pth', '.pkl') for p in changed)
        print(json.dumps({'status': 'PASS', 'git_blob_files': len(inventory['files']),
                          'only_N38_changes': True, 'raw_or_model_binaries_uploaded': False}))
        return
    check = json.loads((OUT / 'DELIVERY_CHECK.json').read_text())
    assert check['status'] == 'PASS' and check['completed_actual_fits'] == 24
    for phase in ('screen', 'revision'):
        shutil.copyfile(OUT / (phase + '.log'), OUT / (phase.upper() + '_TRAINING_LOG.txt'))
    manifests = [json.loads(p.read_text()) for p in OUT.glob('*/*/*/seed*/manifest.json')]
    resumes = list((ROOT / '.cache/n38_resume').rglob('*.pt')) + list((ROOT / '.cache/n38_resume').rglob('*.tmp'))
    assert not resumes, resumes
    record = {'actual_new_forecasting_fits': len(manifests), 'completed_fits': sum(m['status'] == 'COMPLETE' for m in manifests),
              'total_completed_fit_wall_seconds': sum(m['summary_row']['wall_time_seconds'] for m in manifests),
              'total_completed_training_epochs': sum(m['summary_row']['epochs_ran'] for m in manifests),
              'structural_revision_rounds': 1, 'additional_predictive_fits_for_delivery': 0,
              'temporary_resume_files_remaining': 0,
              'baseline_selected_states_exactly_reproduced': 4,
              'execution_log_files': ['SCREEN_TRAINING_LOG.txt', 'REVISION_TRAINING_LOG.txt'],
              'selected_weights_retained_locally_not_in_Git': True}
    (OUT / 'EXECUTION_RECORD.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    patterns = ('configs/N38*.json', 'scripts/*n38*.py', 'src/models/n38_multiscale/*.py',
                'report/N38*.md', 'results/n38/**/*.json', 'results/n38/**/*.csv', 'results/n38/*.txt')
    paths = sorted({p for pat in patterns for p in ROOT.glob(pat) if p.is_file() and p != INVENTORY})
    rows = []
    for path in paths:
        data = path.read_bytes(); data.decode('utf-8-sig')
        rows.append({'path': path.relative_to(ROOT).as_posix(), 'bytes': len(data), 'sha256': digest(data)})
    INVENTORY.write_text(json.dumps({'status': 'SEALED', 'parent_pcsa_head': PARENT,
        'inventory_excludes_itself': True, 'files': rows}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'SEALED', 'files': len(rows), 'bytes': sum(r['bytes'] for r in rows),
                      'actual_forecasting_fits': len(manifests)}))


if __name__ == '__main__':
    main()
