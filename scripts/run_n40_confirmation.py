"""Run the locked N40 E3 seed/domain confirmation; serial and resumable."""
import argparse
import json
import time

import n40_common as common
import run_n40 as engine
from n40_corrected_diagnostics import corrected_diagnostics


ROOT = common.ROOT
LOCK_PATH = ROOT / 'configs/N40_E3_CONFIRMATION_LOCK.json'
OUT = ROOT / 'results/n40_confirmation'
STAGE = 'confirmation'
CELL_MAP = {
    'SADT': 'E0',
    'N39_D1R': 'E1',
    'N39_D3R': 'E2',
    'N40_E3': 'E3',
}
BASE_BUILD = engine.build


def build(label, seed, device):
    return BASE_BUILD(CELL_MAP[label], seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task-indices', nargs='+', type=int, default=list(range(6)))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 2024, 3407])
    parser.add_argument('--cells', nargs='+', choices=list(CELL_MAP), default=list(CELL_MAP))
    parser.add_argument('--preflight', action='store_true',
                        help='verify source/data locks and the reused results without fitting')
    args = parser.parse_args()
    lock = json.loads(LOCK_PATH.read_text(encoding='utf-8-sig'))
    expected_lock = common.sha(LOCK_PATH)
    for path, expected in lock['source_code_sha256'].items():
        assert common.sha(ROOT / path) == expected, ('SOURCE_CHANGED', path)
    assert lock['protocol'] == 'N40_E3_SEED_AND_NEW_DOMAIN_CONFIRMATION_V1'
    assert args.seeds == lock['seeds'], 'SEEDS_MUST_MATCH_FROZEN_CONFIRMATION_MATRIX'
    assert all(0 <= i < len(lock['tasks']) for i in args.task_indices)

    for fold in lock['fold_arrays']:
        cache = ROOT / 'cache/fold_corpora' / f"{fold['outer']}.npz"
        assert cache.exists() and common.sha(cache) == fold['sha256'], ('CORPUS_HASH', str(cache))
    reuse_index = {
        (item['task'], item['cell'], item['seed']): item
        for item in lock['reuse_manifest_index']
    }
    planned_keys = []
    reused_keys = []
    for i in args.task_indices:
        task_id = common.taskname(lock['tasks'][i])
        for seed in args.seeds:
            for label in args.cells:
                key = (task_id, CELL_MAP[label], seed)
                (reused_keys if key in reuse_index else planned_keys).append(key)
    for key in reused_keys:
        item = reuse_index[key]
        manifest_path = ROOT / item['source_manifest']
        assert common.sha(manifest_path) == item['manifest_sha256']
        manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        assert manifest['status'] == 'COMPLETE'
        for name, digest in manifest['artifact_sha256'].items():
            assert common.sha(manifest_path.parent / name) == digest
    if args.preflight:
        receipt = {'status': 'PASS', 'lock_sha256': expected_lock,
                   'source_hashes_checked': len(lock['source_code_sha256']),
                   'corpus_hashes_checked': len(lock['fold_arrays']),
                   'planned_matrix_entries': len(planned_keys) + len(reused_keys),
                   'new_fits_planned': len(planned_keys),
                   'existing_fits_reused': len(reused_keys),
                   'forecasting_fits_executed': 0}
        common.jwrite(OUT / 'PREFLIGHT.json', receipt)
        print(json.dumps(receipt))
        return
    assert common.torch.cuda.is_available(), 'CUDA_REQUIRED'

    engine.OUT = OUT
    engine.LOCK = LOCK_PATH
    engine.build = build
    engine.decoder_diagnostics = corrected_diagnostics
    common.torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    task_indices = args.task_indices
    planned = len(task_indices) * len(args.seeds) * len(args.cells)
    receipt = {'status': 'RUNNING', 'lock_sha256': expected_lock,
               'task_indices': task_indices, 'seeds': args.seeds,
               'cells': args.cells, 'planned_fits_in_invocation': planned,
               'started_at_unix': time.time()}
    common.jwrite(OUT / 'RUN_STATUS.json', receipt)
    rows = []
    for i in task_indices:
        task = lock['tasks'][i]
        task_id = common.taskname(task)
        for seed in args.seeds:
            for label in args.cells:
                engine_cell = CELL_MAP[label]
                key = (task_id, engine_cell, seed)
                if key in reuse_index:
                    item = reuse_index[key]
                    source_manifest = ROOT / item['source_manifest']
                    assert common.sha(source_manifest) == item['manifest_sha256']
                    manifest = json.loads(source_manifest.read_text(encoding='utf-8-sig'))
                    assert manifest['selected_state_hash'] == item['selected_state_sha256']
                    for name, digest in manifest['artifact_sha256'].items():
                        assert common.sha(source_manifest.parent / name) == digest
                    row = {**manifest['summary_row'], 'cell_label': label,
                           'engine_cell': engine_cell, 'task_index': i,
                           'lock_sha256': expected_lock, 'result_reused': True,
                           'result_source_manifest': item['source_manifest'],
                           'source_manifest_sha256': item['manifest_sha256']}
                else:
                    row = engine.fit(task, label, seed, common.torch.device('cuda'), STAGE, lock)
                    row.update(cell_label=label, engine_cell=engine_cell,
                               task_index=i, lock_sha256=expected_lock,
                               result_reused=False)
                rows.append(row)
                common.cwrite(OUT / 'PARTIAL_RESULTS.csv', rows)
                receipt.update(completed_fits=receipt.get('completed_fits', 0) + 1,
                               latest_task=common.taskname(task), latest_seed=seed,
                               latest_cell=label)
                common.jwrite(OUT / 'RUN_STATUS.json', receipt)
                print(json.dumps({'completed': row, 'cell_label': label,
                                  'lock_sha256': expected_lock}), flush=True)
    receipt.update(status='COMPLETE', finished_at_unix=time.time(),
                   completed_in_invocation=len(rows))
    common.jwrite(OUT / 'RUN_STATUS.json', receipt)
    print(json.dumps({'status': 'COMPLETE', 'fits_in_invocation': len(rows),
                      'output': str(OUT)}))


if __name__ == '__main__':
    main()
