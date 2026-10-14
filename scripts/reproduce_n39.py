"""Verify archived corpora; optionally rerun into isolated reproduction paths."""
from pathlib import Path
import argparse, json, shutil, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import n39_common as common
import run_n39 as runner
from n39_corrected_metrics import evaluate_corrected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold-cache-dir', required=True, type=Path)
    parser.add_argument('--stage', choices=['screen', 'revision', 'confirmation'], default='screen')
    parser.add_argument('--fit', action='store_true', help='Actually train; otherwise only check code/cache availability')
    args = parser.parse_args()
    lockpath = common.LOCK if args.stage == 'screen' else ROOT / f'configs/N39_{args.stage.upper()}_LOCK.json'
    lock = json.loads(lockpath.read_text())
    for p, h in lock['source_code_sha256'].items():
        assert common.sha(ROOT / p) == h, ('SOURCE_HASH_MISMATCH', p)
    for info in lock['fold_arrays']:
        source = args.fold_cache_dir / f"{info['outer']}.npz"
        assert source.is_file() and common.sha(source) == info['sha256'], ('CORPUS_MISMATCH', source)
        dest = ROOT / 'cache/fold_corpora' / source.name
        if dest.exists():
            assert common.sha(dest) == info['sha256'], ('LOCAL_CORPUS_MISMATCH', dest)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    status = {'status': 'READY_TO_REPRODUCE', 'stage': args.stage, 'verified_folds': len(lock['fold_arrays']),
              'lock_sha256': common.sha(lockpath), 'actual_predictive_fits': 0,
              'corrected_metric_adapter_sha256': common.sha(ROOT / 'scripts/n39_corrected_metrics.py'),
              'data_requirement': 'same-version archived BatteryLife fold corpora; raw data are not bundled'}
    out = ROOT / 'results/n39_reproduction'
    if args.fit:
        common.torch.set_num_threads(4)
        assert common.torch.cuda.is_available()
        if args.stage == 'revision':
            import run_n39_revision as revision
            runner.build = revision.build
        elif args.stage == 'confirmation':
            import run_n39_confirmation as confirmed
            runner.build = confirmed.build_confirmed
        runner.OUT, runner.LOCK = out, lockpath
        runner.evaluate = evaluate_corrected
        stage = 'reproduction_' + args.stage
        rows = []
        if args.stage == 'confirmation':
            cells = json.loads((ROOT / 'results/n39/CONFIRMATION_SELECTION.json').read_text())['cells']
            phases = [(lock['tasks'], lock['new_confirmation_seeds'], stage)]
            archived = json.loads((ROOT / 'results/n39/CONFIRMATION_DONE.json').read_text())
            if archived['extra_domain_fits']:
                phases.append((lock['extra_tasks'], lock['seeds'], 'reproduction_extra_domains'))
        else:
            cells = lock['cells']
            phases = [(lock['tasks'], [2024], stage)]
        for tasks, seeds, phase in phases:
            for task in tasks:
                for seed in seeds:
                    for cell in cells:
                        rows.append(runner.fit(task, cell, seed, common.torch.device('cuda'), phase, lock))
                        manifest_path = out / phase / cell / common.taskname(task) / f'seed{seed}/manifest.json'
                        provenance = json.loads(manifest_path.read_text())
                        provenance['supplemental_metric_adapter_sha256'] = status['corrected_metric_adapter_sha256']
                        common.jwrite(manifest_path, provenance)
                        common.cwrite(out / stage / 'ALL_METRICS.csv', rows)
        common.jwrite(out / stage / 'DONE.json', {'status': 'COMPLETE', 'actual_predictive_fits': len(rows),
                                                 'lock_sha256': common.sha(lockpath)})
        status.update(status='COMPLETE', actual_predictive_fits=len(rows))
    common.jwrite(out / (args.stage + '_READINESS.json'), status)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
