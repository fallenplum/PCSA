from pathlib import Path
from scripts.viq10lodo import common as base
from scripts.viq10lodo_seed_extension import common as extension
from scripts.viq10lodo_factorial_extension import common as factor
from scripts.viq10lodo_official_mamba import common as official

def entries():
    rows = []
    for context in (factor, official):
        for unit in context.units():
            rows.append(dict(unit=unit, arm=unit['arm'],
                        archive=context.PRIVATE / 'evaluations' / unit['name'] / 'target.npz',
                        receipt=context.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')))
    old = base.ROOT.parent / 'pcsa_self_reference_selection_20261107'
    old_stage = 'self_reference_selection_factorial_v1'
    for unit in base.read(old / 'configs' / old_stage / 'SPEC.json')['units']:
        if unit['seed'] == 2024 and unit['arm'] in factor.NEW_ARMS:
            rows.append(dict(unit=unit, arm=unit['arm'],
                        archive=old / '.cache' / old_stage / 'evaluations' / unit['name'] / 'target.npz',
                        receipt=old / 'results' / old_stage / 'evaluation_receipts' / (unit['name'] + '.json')))
    for context, seeds in ((base, (2024,)), (extension, (31415, 1234))):
        for unit in context.units():
            if unit['arm'] in ('SR-111', 'Vanilla-Mamba2-Flow') and unit['seed'] in seeds:
                rows.append(dict(unit=unit, arm='SR-000' if unit['arm'] == 'Vanilla-Mamba2-Flow' else unit['arm'],
                            archive=context.PRIVATE / 'evaluations' / unit['name'] / 'target.npz',
                            receipt=context.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')))
    previous = base.PRIVATE.parent / 'viq_only_10lodo_top3_comparison_v1'
    for item in base.read(previous / 'AUTHENTICATED_ARRAY_INDEX.json'):
        unit = item['unit']
        if unit['arm'] not in ('BatteryMFormer-VIQ', 'IC2ML-VIQ', 'SR-GlobalRef', 'SR-NoCross'):
            continue
        rows.append(dict(unit=unit, arm=unit['arm'], archive=Path(item['archive_path']),
                        expected_archive_sha256=item['archive_sha256'],
                        prior_receipt_sha256=item['receipt_sha256']))
    assert len(rows) == 420
    assert len({(row['arm'], row['unit']['fold'], row['unit']['seed']) for row in rows}) == 420
    return rows
