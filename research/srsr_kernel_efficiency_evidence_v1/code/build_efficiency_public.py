"""Validate matched timing identities and export aggregate deployment costs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from runtime import write


FOLDER = Path(__file__).resolve().parent
LABELS = (
    'SR-111', 'Vanilla-Mamba2-Flow', 'NORM', 'FUSE', 'BatteryMFormer-VIQ',
    'IC2ML-VIQ', 'CPTransformer-VIQ', 'PatchTST-VIQ', 'iTransformer-VIQ',
    'CPMLP-VIQ', 'TimeMixerPP-VIQ',
)
EXPORTS = ('BatteryMFormer-VIQ__deployment', 'IC2ML-VIQ__deployment')


def main():
    destination = FOLDER / 'public'
    receipts = destination / 'timing_receipts'
    receipts.mkdir(parents=True, exist_ok=True)
    rows, identities = [], []
    exports = []
    for label in (*LABELS, *EXPORTS):
        timing_folder = 'private/deployment_4060' if label in EXPORTS else 'private/benchmark_4060'
        source = FOLDER / timing_folder / (label + '.json')
        report = json.loads(source.read_text(encoding='utf-8'))
        if report['status'] != 'COMPLETE':
            raise ValueError('INCOMPLETE_TIMING_' + label)
        config = report['configuration']
        assert config['batch_sizes'] == [1, 8, 32]
        assert (config['warmup'], config['repeats'], config['iterations_per_repeat']) == (10, 3, 30)
        assert config['precision'] == 'FP32' and config['tf32'] is False
        assert config['new_optimizer_updates'] == 0 and config['cpu_threads'] == 2
        metadata = report['metadata']
        identity = metadata['identity']
        matched_identity = tuple(metadata[key] for key in (
            'portable_inputs_archive_sha256', 'portable_scalers_sha256'))
        identities.append(matched_identity)
        assert metadata['target_labels_read'] is False
        for forward in report['forward']:
            assert forward['status'] == 'COMPLETE' and forward['wall']['count'] == 90
        assert report['end_to_end']['status'] == 'COMPLETE'
        assert report['end_to_end']['wall']['count'] == 90
        clean_identity = {key: identity[key] for key in (
            'model', 'fold', 'seed', 'checkpoint_sha256', 'fit_receipt_sha256',
            'weights_status', 'source_selection_status', 'parameter_count') if key in identity}
        clean_metadata = {key: value for key, value in metadata.items() if key != 'identity'}
        clean_metadata['identity'] = clean_identity
        clean_environment = {key: value for key, value in report['environment'].items()
                             if key not in ('pid', 'gpu_uuid')}
        public_receipt = dict(
            status=report['status'], created_utc=report['created_utc'], metadata=clean_metadata,
            configuration=config, environment=clean_environment, storage=report['storage'],
            forward=report['forward'], end_to_end=report['end_to_end'],
            device_sharing_status=report['device_sharing_status'], exclusive_device_claim_allowed=False,
            process_snapshot_statuses=[report[key]['status'] for key in (
                'process_snapshot_before', 'process_snapshot_after')],
        )
        write(receipts / (label + '.json'), public_receipt)
        state_status = identity.get('weights_status', 'SELECTED_LOADED')
        storage = report['storage']
        row = dict(model=label, weights_status=state_status,
                   prediction_only_export=label in EXPORTS,
                   total_parameters=storage['total_parameters'],
                   parameter_MiB=storage['parameter_bytes'] / 2**20,
                   buffer_MiB=storage['buffer_bytes'] / 2**20,
                   end_to_end_batch1_median_ms=report['end_to_end']['wall']['median_ms'],
                   end_to_end_batch1_p95_ms=report['end_to_end']['wall']['p95_ms'])
        for entry in report['forward']:
            batch = entry['batch_size']
            row.update({
                f'batch{batch}_median_ms': entry['wall']['median_ms'],
                f'batch{batch}_p95_ms': entry['wall']['p95_ms'],
                f'batch{batch}_throughput_cells_s': entry['throughput_cells_per_second'],
                f'batch{batch}_peak_tensor_MiB': max(r['peak_allocated_bytes'] for r in entry['repeats']) / 2**20,
                f'batch{batch}_incremental_peak_tensor_MiB': max(r['incremental_peak_allocated_bytes'] for r in entry['repeats']) / 2**20,
            })
        rows.append(row)
        if label in EXPORTS:
            exports.append(dict(model=label, **metadata['export_acceptance']))
    assert len(set(identities)) == 1, 'INPUT_OR_SCALER_IDENTITY_MISMATCH'
    write(destination / 'EFFICIENCY_SUMMARY.json', dict(
        status='ALL_REGISTERED_MEASUREMENTS_COMPLETE', model_count=len(rows),
        new_training_units=0, target_labels_read=False, matched_input_and_scaler_hashes=True,
        benchmark_scope='same RTX4060Laptop, eager network FP32, current shared desktop environment',
        environment=clean_environment, registered_parameters_are_not_active_parameter_counts=True,
        complete_operator_FLOPs_measured=False, rows=rows))
    write(destination / 'PREDICTION_ONLY_EXPORT_ACCEPTANCE.json', dict(
        status='ALL_EXPORTED_QUERY_ANCHOR_BITWISE_EQUAL_ON32SOURCE',
        zero_optimizer_updates=True, exports=exports))
    control_rows = []
    for label in ('SR-111', 'Vanilla-Mamba2-Flow'):
        source = FOLDER / 'private/deployment_controls_4060' / (label + '.json')
        report = json.loads(source.read_text())
        assert report['status'] == 'COMPLETE'
        assert report['configuration'] == config
        assert tuple(report['metadata'][key] for key in (
            'portable_inputs_archive_sha256', 'portable_scalers_sha256')) == identities[0]
        report['metadata']['identity'].pop('checkpoint_path', None)
        report['environment'].pop('pid', None)
        report['environment'].pop('gpu_uuid', None)
        report['process_snapshot_statuses'] = [report[key]['status'] for key in (
            'process_snapshot_before', 'process_snapshot_after')]
        report.pop('process_snapshot_before')
        report.pop('process_snapshot_after')
        write(receipts / (label + '__deployment_phase_control.json'), report)
        control_rows.append(dict(model=label,
            batch1_median_ms=report['forward'][0]['wall']['median_ms'],
            batch32_median_ms=report['forward'][2]['wall']['median_ms'],
            end_to_end_batch1_median_ms=report['end_to_end']['wall']['median_ms'],
            original_measurement_retained=True))
    write(destination / 'DEPLOYMENT_PHASE_CONTROLS.json', dict(
        measurement_phase='post_export_clean_timing', new_optimizer_updates=0,
        purpose='describe shared desktop timing variability; no fastest-round selection', rows=control_rows))
    with (destination / 'EFFICIENCY_SUMMARY.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
