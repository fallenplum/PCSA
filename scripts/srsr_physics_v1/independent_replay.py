"""Independent CPU/NumPy replay of saved source or target prediction arrays.

This module imports no project scoring or training implementation. Supplying a
target prediction archive remains the caller's responsibility after its seal.
Public summaries contain no battery identifiers. Detailed cell rows are only
returned when requested or written through the explicit private-output option.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


WINDOWS = {
    'full': (101, 5000),
    'near': (101, 200),
    'mid': (201, 500),
    'far800': (501, 800),
    'far1000': (501, 1000),
    'tail': (1001, 5000),
}
RISK_FIELDS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
QUERY_RECORDS = np.rint(np.linspace(101, 5000, 128)).astype(np.int64)
DEFAULT_TOLERANCE = 1e-10


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def dense_prediction(queries):
    queries = np.asarray(queries, dtype=np.float64)
    if queries.ndim != 2 or queries.shape[1] != 128 or not np.isfinite(queries).all():
        raise ValueError('FINITE_BATTERY_BY128_ENCODED_QUERIES_REQUIRED')
    return np.stack([np.interp(np.arange(1, 5001), QUERY_RECORDS, curve) for curve in queries])


def native_values(encoded):
    """Perform the registered affine conversion in FP32, then accumulate FP64."""
    value = np.asarray(encoded, dtype=np.float32)
    return (np.float32(.8) + np.float32(.2) * value).astype(np.float64)


def array_metrics(queries, target_encoded, score_mask, domains, ids):
    """Recompute every supported cell/window and both aggregation conventions."""
    prediction = dense_prediction(queries)
    target = np.asarray(target_encoded, dtype=np.float64)
    mask = np.asarray(score_mask)
    domains, ids = np.asarray(domains).astype(str), np.asarray(ids).astype(str)
    count = len(prediction)
    if target.shape != prediction.shape or mask.shape != prediction.shape or mask.dtype != np.bool_:
        raise ValueError('DENSE_BY5000_TARGET_AND_BOOLEAN_MASK_REQUIRED')
    if domains.shape != (count,) or ids.shape != (count,) or count == 0:
        raise ValueError('NONEMPTY_MATCHED_BATTERY_IDENTITIES_REQUIRED')
    if len(set(zip(domains.tolist(), ids.tolist()))) != count:
        raise ValueError('DUPLICATE_BATTERY_DOMAIN_IDENTITY')
    if not np.isfinite(target[mask]).all():
        raise ValueError('NONFINITE_SUPPORTED_ENCODED_LABEL')
    native_prediction, native_target = native_values(prediction), native_values(target)
    if not np.isfinite(native_prediction).all() or not np.isfinite(native_target[mask]).all():
        raise ValueError('NONFINITE_SUPPORTED_NATIVE_VALUES')
    legal = mask & (np.arange(1, 5001)[None] >= 101) & (native_target > .01)
    cell_rows, aggregates = [], {}
    for window, (first, last) in WINDOWS.items():
        rows = []
        for cell in range(count):
            supported = legal[cell, first - 1:last]
            points = int(np.count_nonzero(supported))
            if points == 0:
                continue
            truth = native_target[cell, first - 1:last][supported]
            error = native_prediction[cell, first - 1:last][supported] - truth
            bias = float(np.mean(error))
            rows.append(dict(window=window, domain=str(domains[cell]), battery_id=str(ids[cell]),
                             points=points, MAPE=float(100 * np.mean(np.abs(error) / truth)),
                             MAE=float(np.mean(np.abs(error))), RMSE=float(np.sqrt(np.mean(error * error))),
                             signed_bias=bias, level_MSE=bias * bias,
                             centered_MSE=float(np.mean((error - bias) ** 2))))
        by_source = {}
        for domain in sorted(set(row['domain'] for row in rows)):
            members = [row for row in rows if row['domain'] == domain]
            by_source[domain] = dict(cells=len(members), points=sum(row['points'] for row in members),
                                    **{key: float(np.mean([row[key] for row in members])) for key in RISK_FIELDS})
        total_points = sum(row['points'] for row in rows)
        aggregates[window] = dict(cells=len(rows), points=total_points, sources=by_source,
                                 source_count=len(by_source),
                                 point_MAPE=sum(row['MAPE'] * row['points'] for row in rows) / total_points if total_points else None,
                                 **{key: float(np.mean([source[key] for source in by_source.values()]))
                                    if by_source else None for key in RISK_FIELDS})
        cell_rows.extend(rows)
    if aggregates['full']['cells'] != count:
        raise ValueError('FROZEN_BATTERY_WITHOUT_LEGAL_FUTURE_SUPPORT')
    return aggregates, cell_rows, prediction


def _compare(expected, actual, tolerance, path='', discrepancies=None):
    discrepancies = [] if discrepancies is None else discrepancies
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            discrepancies.append(dict(field=path, reason='DICTIONARY_KEYS_DIFFER'))
            return discrepancies
        for key in expected:
            _compare(expected[key], actual[key], tolerance, f'{path}.{key}' if path else key, discrepancies)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            discrepancies.append(dict(field=path, reason='LIST_SUPPORT_DIFFERS'))
            return discrepancies
        for index, (left, right) in enumerate(zip(expected, actual)):
            _compare(left, right, tolerance, f'{path}[{index}]', discrepancies)
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if expected != actual:
            discrepancies.append(dict(field=path, reason='EXACT_VALUE_DIFFERS'))
    elif isinstance(expected, (int, float)):
        if not isinstance(actual, (int, float)) or not np.isfinite(expected) or not np.isfinite(actual):
            discrepancies.append(dict(field=path, reason='FINITE_NUMERIC_VALUE_REQUIRED'))
        elif isinstance(expected, int) and expected != actual:
            discrepancies.append(dict(field=path, reason='INTEGER_SUPPORT_DIFFERS'))
        elif abs(float(expected) - float(actual)) > tolerance:
            discrepancies.append(dict(field=path, reason='ABSOLUTE_TOLERANCE_EXCEEDED',
                                      absolute_difference=abs(float(expected) - float(actual))))
    else:
        raise TypeError('UNSUPPORTED_REPLAY_COMPARISON_VALUE')
    return discrepancies


def _receipt_aggregate(receipt):
    for field in ('selected_source_validation', 'aggregate', 'source_validation'):
        if field in receipt:
            return receipt[field]
    if set(WINDOWS).issubset(receipt):
        return receipt
    raise ValueError('SOURCE_OR_EVALUATION_RECEIPT_AGGREGATE_REQUIRED')


def replay_archive(archive_path, receipt_path=None, cells_path=None, tolerance=DEFAULT_TOLERANCE,
                   return_details=False):
    """Replay only supplied saved arrays without model inference or new training.

    Source fit receipts use selected_source_validation. Evaluation receipts use
    aggregate. The optional cells_path is the corresponding private row JSON.
    An absent reference is explicitly reported as an unverified recomputation.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('FINITE_NONNEGATIVE_ABSOLUTE_TOLERANCE_REQUIRED')
    archive_path = Path(archive_path)
    archive_sha = _sha(archive_path)
    required = ('queries', 'target_encoded', 'score_mask', 'domains', 'ids')
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in required}
        stored_dense = archive['prediction'] if 'prediction' in archive else None
        stored_query_records = archive['query_records'] if 'query_records' in archive else None
    if stored_query_records is not None and not np.array_equal(stored_query_records, QUERY_RECORDS):
        raise ValueError('REGISTERED128_QUERY_GRID_DIFFERS')
    aggregate, cells, dense = array_metrics(**arrays)
    discrepancies = []
    dense_maximum_error = None
    if stored_dense is not None:
        if stored_dense.shape != dense.shape or not np.isfinite(stored_dense).all():
            discrepancies.append(dict(field='prediction', reason='DENSE_ARRAY_GEOMETRY_OR_FINITE_FAILURE'))
        else:
            dense_maximum_error = float(np.max(np.abs(stored_dense - dense)))
            if dense_maximum_error > tolerance:
                discrepancies.append(dict(field='prediction', reason='DENSE_INTERPOLATION_DIFFERS',
                                          absolute_difference=dense_maximum_error))
    comparisons = dict(receipt_aggregate=receipt_path is not None,
                       private_cell_rows=cells_path is not None,
                       stored_dense_interpolation=stored_dense is not None)
    if receipt_path is not None:
        receipt = _read_json(receipt_path)
        declared_archive = receipt.get('validation_archive_sha256', receipt.get('prediction_archive_sha256'))
        if declared_archive is not None and declared_archive != archive_sha:
            discrepancies.append(dict(field='archive_sha256', reason='RECEIPT_ARCHIVE_IDENTITY_DIFFERS'))
        _compare(_receipt_aggregate(receipt), aggregate, tolerance, discrepancies=discrepancies)
    if cells_path is not None:
        expected_cells = _read_json(cells_path)
        if not isinstance(expected_cells, list):
            raise ValueError('PRIVATE_CELL_METRICS_LIST_REQUIRED')
        _compare(expected_cells, cells, tolerance, path='private_cell_rows', discrepancies=discrepancies)
    if _sha(archive_path) != archive_sha:
        raise RuntimeError('INPUT_ARCHIVE_CHANGED_DURING_REPLAY')
    status = 'PASS' if receipt_path is not None and not discrepancies else 'RECOMPUTED_WITHOUT_REFERENCE'
    if discrepancies:
        status = 'MISMATCH'
    report = dict(status=status, archive_sha256=archive_sha, absolute_tolerance=tolerance,
                  cells=aggregate['full']['cells'], cell_window_rows=len(cells), aggregate=aggregate,
                  comparisons=comparisons, mismatch_count=len(discrepancies), discrepancies=discrepancies,
                  dense_maximum_absolute_error=dense_maximum_error,
                  scoring_support='provided_score_mask_and_record>=101_and_FP32_native_truth>.01',
                  integer_support_comparison='exact', native_conversion='FP32_affine_then_FP64_accumulation',
                  encoder_forwards=0, optimizer_updates=0, automatic_data_or_label_discovery=False,
                  only_supplied_prediction_archive_labels_read=True, public_summary_contains_battery_IDs=False)
    if return_details:
        report['private_cell_metrics'] = cells
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True)
    parser.add_argument('--receipt')
    parser.add_argument('--cells')
    parser.add_argument('--output')
    parser.add_argument('--private-cells-output')
    parser.add_argument('--tolerance', type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args()
    report = replay_archive(args.archive, args.receipt, args.cells, args.tolerance,
                            return_details=args.private_cells_output is not None)
    if args.private_cells_output:
        _write_json(args.private_cells_output, report.pop('private_cell_metrics'))
    if args.output:
        _write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    if report['status'] == 'MISMATCH':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
