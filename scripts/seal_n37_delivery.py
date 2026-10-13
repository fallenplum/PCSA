"""Seal only the N37 deliverable; no data read or predictive fitting."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / 'results/n37/DELIVERY_INVENTORY.json'


def selected_files():
    patterns = ('configs/N37*.json', 'scripts/*n37*.py', 'audit/N37*.md',
                'report/N37*.md', 'results/n37/*.json', 'results/n37/*.csv',
                'results/n37/*.txt')
    return sorted({p for pattern in patterns for p in ROOT.glob(pattern)
                   if p.is_file() and p != INVENTORY})


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--verify-git':
        inventory = json.loads(INVENTORY.read_text(encoding='utf-8'))
        for row in inventory['files']:
            path = ROOT / row['path']
            actual = path.read_bytes()
            assert len(actual) == row['bytes'] and digest(actual) == row['sha256'], row['path']
            committed = subprocess.check_output(['git', 'show', 'HEAD:' + row['path']], cwd=ROOT)
            assert committed == actual, ('git_blob_mismatch', row['path'])
        committed_inventory = subprocess.check_output(
            ['git', 'show', 'HEAD:results/n37/DELIVERY_INVENTORY.json'], cwd=ROOT)
        assert committed_inventory == INVENTORY.read_bytes()
        changed = subprocess.check_output(['git', 'diff', '--name-only',
            'd2374de150deecc5230daa8c35f185080827ae47', 'HEAD'], cwd=ROOT,
            text=True).splitlines()
        allowed = {row['path'] for row in inventory['files']} | {
            '.gitattributes', '.gitignore', 'results/n37/DELIVERY_INVENTORY.json'}
        assert set(changed) <= allowed, set(changed) - allowed
        assert not any(Path(p).suffix.lower() in ('.pt', '.pth', '.npz', '.pkl') for p in changed)
        print(json.dumps({'status': 'PASS', 'inventory_files': len(inventory['files']),
                          'changed_files': len(changed), 'all_git_blobs_match': True}))
        return
    audit = json.loads((ROOT / 'results/n37/DELIVERY_AUDIT.json').read_text(encoding='utf-8'))
    assert audit['status'] == 'PASS'
    rows = []
    for path in selected_files():
        data = path.read_bytes()
        data.decode('utf-8-sig')
        rows.append({'path': path.relative_to(ROOT).as_posix(),
                     'bytes': len(data), 'sha256': digest(data)})
    payload = {'status': 'SEALED', 'scientific_audit_checks': audit['checks_passed'],
               'raw_and_checkpoint_files_included': False,
               'inventory_excludes_itself_and_remote_receipt': True, 'files': rows}
    INVENTORY.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'SEALED', 'files': len(rows),
                      'bytes': sum(row['bytes'] for row in rows)}))


if __name__ == '__main__':
    main()
