"""Read-only format adapter for eight already-selected legacy Ridge val archives.

Added after all eight formal fits and target readouts. The frozen training,
selection, metrics, old archives, and experiment lock are not modified.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import common as c


def adapt_selected_ridge(archive, receipt):
    c.require('prediction' not in archive and 'queries' not in archive
        and 'selected_queries' in archive and 'all_alpha_queries' in archive,
        'ONLY_LEGACY_SELECTED_RIDGE_VALIDATION_FORMAT')
    selected = int(receipt['selected_index'])
    queries = archive['selected_queries']
    c.require(queries.ndim == 2 and queries.shape[1] == 128
        and 0 <= selected < len(archive['all_alpha_queries'])
        and np.array_equal(queries, archive['all_alpha_queries'][selected])
        and np.isfinite(queries).all(), 'LEGACY_RIDGE_SELECTED_QUERY_IDENTITY')
    # Identical fixed-query interpolation to the original Ridge scorer;
    # the independently implemented reference metric is still used by replay.
    dense = np.stack([np.interp(np.arange(1, 5001), c.queries(), row)
        for row in queries])
    return dict(archive, queries=queries, prediction=dense)


def install():
    from . import driver
    driver.verify_lock()
    original = c.load_npz
    authorized = {}
    for fold in c.FOLDS:
        for family in ('RAW_SUMMARY', 'PATH_SUMMARY'):
            name = fold + '_' + family
            archive = c.PRIOR_PRIVATE / 'ridge' / name / 'source_validation.npz'
            receipt_path = c.PRIOR_PUBLIC / 'ridge' / (name + '.json')
            receipt = c.read(receipt_path)
            c.require(receipt['status'] == 'COMPLETE'
                and c.sha(archive) == receipt['validation_archive_sha256'],
                'LEGACY_RIDGE_ARCHIVE_HASH_CHANGED')
            authorized[archive.resolve()] = (name, receipt, c.sha(receipt_path))
    touched = set()

    def compatible_load(path):
        payload = original(path)
        resolved = Path(path).resolve()
        if resolved not in authorized:
            return payload
        name, receipt, _ = authorized[resolved]
        c.require(c.sha(resolved) == receipt['validation_archive_sha256'],
            'LEGACY_RIDGE_ARCHIVE_CHANGED_DURING_READ')
        adapted = adapt_selected_ridge(payload, receipt)
        touched.add(name)
        return adapted

    c.load_npz = compatible_load
    return authorized, touched


def selftest():
    q = np.arange(256, dtype=np.float64).reshape(2, 128)
    source = {'selected_queries': q, 'all_alpha_queries': np.stack((q-1, q))}
    result = adapt_selected_ridge(source, {'selected_index': 1})
    assert np.array_equal(result['queries'], q)
    assert np.array_equal(result['prediction'][:, c.queries()-1], q)
    assert set(source) == {'selected_queries', 'all_alpha_queries'}
    for changed, receipt in ((dict(source, prediction=np.zeros((2, 5000))), {'selected_index': 1}),
            (source, {'selected_index': 0})):
        try:
            adapt_selected_ridge(changed, receipt)
        except RuntimeError:
            pass
        else:
            raise AssertionError('INVALID_ARCHIVE_ACCEPTED')
    return 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    tests = selftest()
    if args.selftest:
        print('ARCHIVE_COMPATIBILITY_SELFTEST_PASS', tests, flush=True)
        return
    from . import driver, replay, report
    import torch
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    driver.verify_lock()
    c.require(not (c.PUBLIC/'COMPLETE.json').exists(), 'FINAL_REPORT_ALREADY_COMPLETE')
    seal = c.read(c.PUBLIC/'SOURCE_SELECTION_SEAL.json')
    c.require(seal['status'] == 'ALL_8_SOURCE_SELECTIONS_SEALED'
        and len(c.read(c.PUBLIC/'TARGET_RESULTS.json')) == 8,
        'ALL_SOURCE_SELECTIONS_AND_TARGET_READOUTS_REQUIRED')
    authorized, touched = install()
    evidence = {'status': 'READ_ONLY_LEGACY_FORMAT_COMPATIBILITY',
        'lock_sha256': c.sha(c.LOCK), 'adapter_sha256': c.sha(Path(__file__)),
        'frozen_training_code_config_unchanged': True,
        'old_archive_files_modified': 0, 'new_optimizer_updates': 0,
        'new_fits': 0, 'new_model_selections': 0,
        'mapping': 'eight_legacy_Ridge_source_val:selected_queries->queries;fixed128_interpolation->prediction',
        'other_archives': 'original_reader_unchanged', 'synthetic_checks_passed': tests,
        'selected_validation_archives': [
            {'name': value[0], 'archive_sha256': value[1]['validation_archive_sha256'],
             'receipt_sha256': value[2]} for value in authorized.values()],
        'initiated_unix': c.now()}
    c.write(c.PUBLIC/'ARCHIVE_COMPATIBILITY_V1.json', evidence)
    replay.run()
    report.generate()
    c.require(len(touched) == 8, 'ALL_EIGHT_LEGACY_VALIDATION_ARCHIVES_NOT_REPLAYED')
    driver.verify_lock()
    driver.status('COMPLETE_VERIFIED')
    c.write(c.PRIVATE/'COMPLETION_RECOVERY.json',
        dict(status='COMPLETE_VERIFIED', lock_sha256=c.sha(c.LOCK),
            compatibility_sha256=c.sha(c.PUBLIC/'ARCHIVE_COMPATIBILITY_V1.json'),
            completed_unix=c.now(), new_optimizer_updates=0, new_fits=0))
    print('FINITE_STUDY_RETURNED COMPLETE_VERIFIED', flush=True)


if __name__ == '__main__':
    main()
