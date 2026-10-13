"""Replay frozen N38 fits with an existing BatteryLife fold cache.

Does not regenerate the lock or overwrite published N38 results.
Raw/canonical BatteryLife data remain external, as in prior experiments.
"""
from pathlib import Path
import argparse, hashlib, json, shutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold-cache-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=['screen', 'revision'], default='screen')
    parser.add_argument('--fit', action='store_true', help='Actually train new reproduction runs')
    args = parser.parse_args()
    lock = json.loads((ROOT / 'configs/N38_MULTISCALE_ENCODER_LOCK.json').read_text())
    codes = dict(lock['source_code_sha256'])
    rev = json.loads((ROOT / 'configs/N38_REVISION_LOCK.json').read_text())
    codes.update(rev['new_source_code_sha256'])
    for path, expected in codes.items():
        assert sha(ROOT / path) == expected, ('SOURCE_CHANGED', path)
    for row in lock['fold_arrays']:
        source = args.fold_cache_dir / (row['outer'] + '.npz')
        assert source.exists(), ('MISSING_EXTERNAL_BATTERYLIFE_CACHE', str(source))
        assert sha(source) == row['sha256'], ('FOLD_CACHE_VERSION_MISMATCH', str(source))
        dest = ROOT / 'cache/fold_corpora' / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != dest.resolve():
            if dest.exists():
                assert sha(dest) == row['sha256'], ('EXISTING_CACHE_MISMATCH', str(dest))
            else:
                shutil.copy2(source, dest)
    if not args.fit:
        print(json.dumps({'status': 'READY', 'folds': len(lock['fold_arrays']),
                          'frozen_code_matches': True, 'predictive_fits': 0}))
        return
    import run_n38 as train
    train.torch.set_num_threads(4)
    if args.stage == 'revision':
        from run_n38_revision import build_revision
        train.build = build_revision
        lock['source_code_sha256'].update(rev['new_source_code_sha256'])
        cells = ['A2R', 'A3R']
    else:
        cells = ['A0', 'A1', 'A2', 'A3']
    train.OUT = ROOT / 'results/n38_reproduction'
    stage = args.stage + '_seed2024_reproduction'
    rows = []
    for task in lock['tasks']:
        for cell in cells:
            rows.append(train.fit(task, cell, 2024, train.torch.device('cuda'), stage, lock))
    train.cwrite(train.OUT / (stage + '_metrics.csv'), rows)
    print(json.dumps({'status': 'COMPLETE', 'fits': len(rows), 'published_N38_artifacts_overwritten': False}))


if __name__ == '__main__':
    main()
