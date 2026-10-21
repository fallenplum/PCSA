"""One cached role, explicit time-tie assumption; preserve the original STOP."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'report/autonomous_research_20261020/EIS_SOURCE_PRODUCT_CLOCK_TIE_PROTOCOL.md'
TEST_FILE = ROOT / 'tests/test_qualify_eis_clock_ties.py'
BUILDER = HERE / 'build_eis_source_product.py'
PARSER = HERE / 'replay_eis_source_event_format.py'
BUILDER_SHA = '29e089fcb5bf7ee6fe1a6e86af8d1a92a1f34b2dfa94503737e5faf0ec4e21a0'
PARSER_SHA = 'aba59e6c6941137decff80658454520496539ec991e9eed1fad3660e4c750df0'
SOURCE_HASHES = {
    'PRIVATE_LOCK.json': '13fdaa73932036ad4222c82698ec3f7d7e12917ab8dfe2da56eedaf8e5de61e8',
    'PRIVATE_PRODUCT_RECEIPT.json': 'ed153bfc4b6091b30031691235bb034f6c38c593efb558a86f87f1f5efd7f130',
    'PRODUCT.npz': 'ef8b3bd94cf09cc0824189a078f2e0d384cd1354e1e8d165cba0f9984936de0d',
    'PRIVATE_ROLE_LEDGER.jsonl': 'f087531c19db259fe03881ea75e3462ae4a767af9e30f27767f558a8a72d0240',
    'CELL_METADATA.json': '74cf74d1a09824f317a7c7184cf2c6078ddbacbf71a50628f6493c46133f7801',
    'UNSUPPORTED_01299.raw.bin': '73c1005ee09646905339c1aaec825da90762a8dddb66fb5f4f1cf1fd991ff8ac',
}
ROLE_INDEX, RAW_BYTES, EXPECTED_ROWS = 1299, 206_541, 1_988
ASSUMPTION = 'V2_NONDECREASING_WITH_ONE_OBSERVED_TIE_NO_TIME_INTEGRATION'
DERIVED = {'anchor_q', 'anchor_cycle', 'anchor_mask', 'conditional_query_mask', 'cell_qualification'}


class TieError(ValueError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    with Path(path).open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def identity():
    if sha(BUILDER) != BUILDER_SHA or sha(PARSER) != PARSER_SHA:
        raise TieError('FROZEN_OWN_DEPENDENCY_CHANGED')
    return dict(script_sha256=sha(__file__), test_sha256=sha(TEST_FILE), protocol_sha256=sha(PROTOCOL),
                frozen_builder_sha256=BUILDER_SHA, frozen_parser_sha256=PARSER_SHA)


def dependencies():
    modules = []
    for name, path, expected in [('eis_clock_tie_frozen_builder', BUILDER, BUILDER_SHA),
                                 ('eis_clock_tie_frozen_parser', PARSER, PARSER_SHA)]:
        if sha(path) != expected:
            raise TieError('FROZEN_OWN_DEPENDENCY_CHANGED')
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        modules.append(module)
    return tuple(modules)


def locations(private, public):
    if not private.resolve().is_relative_to((ROOT / '.cache').resolve()):
        raise TieError('PRIVATE_NAMESPACE')
    if not public.resolve().is_relative_to((ROOT / 'results/autonomous_research_20261020').resolve()):
        raise TieError('PUBLIC_NAMESPACE')


def source_binding(source):
    """Opaque hashes and saved metadata only. No NPZ or cached numeric parsing."""
    if not source.resolve().is_relative_to((ROOT / '.cache').resolve()):
        raise TieError('SOURCE_NAMESPACE')
    for filename, expected in SOURCE_HASHES.items():
        if sha(source / filename) != expected:
            raise TieError('FIXED_V1_SOURCE_BYTES_CHANGED')
    if (source / 'UNSUPPORTED_01299.raw.bin').stat().st_size != RAW_BYTES:
        raise TieError('FIXED_CACHED_MEMBER_SIZE_CHANGED')
    old = json.loads((source / 'PRIVATE_PRODUCT_RECEIPT.json').read_bytes())
    lock = json.loads((source / 'PRIVATE_LOCK.json').read_bytes())
    if old['status'] != 'STOP_FIXED_SOURCE_DATA_PRODUCT_QUALIFICATION' or old['qualified_cells'] != 23 or old['all_source_cells_qualified'] is not False:
        raise TieError('V1_STOP_MUST_BE_PRESERVED')
    if old['private_lock_sha256'] != SOURCE_HASHES['PRIVATE_LOCK.json'] or old['product_sha256'] != SOURCE_HASHES['PRODUCT.npz'] or old['role_ledger_sha256'] != SOURCE_HASHES['PRIVATE_ROLE_LEDGER.jsonl'] or old['cell_metadata_sha256'] != SOURCE_HASHES['CELL_METADATA.json']:
        raise TieError('V1_RECEIPT_BINDING')
    if lock['identity']['script_sha256'] != BUILDER_SHA:
        raise TieError('V1_BUILDER_IDENTITY')
    lines = (source / 'PRIVATE_ROLE_LEDGER.jsonl').read_text(encoding='utf-8').splitlines()
    if len(lines) != 5616:
        raise TieError('FIXED_ROLE_COHORT_CHANGED')
    role = json.loads(lines[ROLE_INDEX])
    wanted = dict(role_index=ROLE_INDEX, cell_index=5, block=17, formation=False, step=16, kind='GCPL', cycle=64,
                  returned_bytes=RAW_BYTES, crc_passed=True, status='UNSUPPORTED_FIXED_RULE', parsed_rows=EXPECTED_ROWS)
    if any(role.get(k) != v for k, v in wanted.items()):
        raise TieError('FIXED_ROLE_EVENT_IDENTITY_CHANGED')
    desc = role.get('description', {})
    if desc != dict(supported=False, reason='GCPL_CLOCK_NOT_STRICTLY_INCREASING', clock_backward_pairs=0, clock_equal_pairs=1):
        raise TieError('FIXED_ROLE_ORIGINAL_CLOCK_EVIDENCE')
    if role['raw_sha256'] != SOURCE_HASHES['UNSUPPORTED_01299.raw.bin'] or role['retained_raw_sha256'] != role['raw_sha256']:
        raise TieError('FIXED_ROLE_RAW_BINDING')
    return dict(source_root=str(source.resolve()), source_hashes=SOURCE_HASHES.copy(),
                source_v1_status=old['status'], role=role)


def adjudicate_array(array):
    """No sorting, deletion, merging, interpolation, time repair, or integration."""
    if array.ndim != 2 or array.shape[1] != 6 or not len(array) or not np.isfinite(array).all():
        raise TieError('GCPL_SIX_FINITE_COLUMNS_REQUIRED')
    diff = np.diff(array[:, 0])
    if np.any(diff < 0):
        raise TieError('CLOCK_BACKWARD_FORBIDDEN')
    if int(np.sum(diff == 0)) != 1:
        raise TieError('NOT_THE_SINGLE_OBSERVED_CLOCK_TIE')
    selected = np.flatnonzero((array[:, 2] < 0) & (array[:, 5] == 0))
    if not len(selected) or np.any(np.diff(selected) != 1):
        raise TieError('EXACTLY_ONE_NEGATIVE_OXRED0_RUN_REQUIRED')
    capacity = float(array[selected[-1], 3])
    if capacity < 0:
        raise TieError('NEGATIVE_CAPACITY_UNSUPPORTED')
    return dict(discharge_current_mA=float(-np.median(array[selected, 2])), capacity_mAh=capacity,
                rows=len(array), discharge_run_rows=len(selected), clock_equal_pairs=1, clock_backward_pairs=0)


def same_array_bytes(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes(order='C') == b.tobytes(order='C')


def apply_one_role(old_product, role, description, finalize):
    """Change only the predeclared two values and two masks, then derived fields."""
    i, h = role['cell_index'], role['cycle'] - 21
    if (i, h, role['block'], role['step']) != (5, 43, 17, 16):
        raise TieError('ONLY_FIXED_SOURCE_ROLE_ALLOWED')
    if old_product['targets'].shape != (24, 96) or old_product['future_actions'].shape != (24, 96, 3):
        raise TieError('SOURCE_PRODUCT_SHAPE')
    if bool(old_product['target_mask'][i, h]) or bool(old_product['future_actions_mask'][i, h, 2]):
        raise TieError('SOURCE_ROLE_MUST_BE_UNSUPPORTED')
    product = {key: value.copy() for key, value in old_product.items()}
    product['targets'][i, h] = description['capacity_mAh']; product['target_mask'][i, h] = True
    product['future_actions'][i, h, 2] = description['discharge_current_mA']; product['future_actions_mask'][i, h, 2] = True
    support = finalize(product)
    changes = {'targets': (i, h), 'target_mask': (i, h), 'future_actions': (i, h, 2), 'future_actions_mask': (i, h, 2)}
    if set(product) != set(old_product):
        raise TieError('PRODUCT_SCHEMA_CHANGED')
    for key, before in old_product.items():
        if key in DERIVED:
            continue
        restored = product[key].copy()
        if key in changes:
            restored[changes[key]] = before[changes[key]]
        if not same_array_bytes(restored, before):
            raise TieError('OTHER_PRIMITIVE_PRODUCT_BYTES_CHANGED')
    return product, support


def prepare(source, private, public):
    locations(private, public)
    private.mkdir(parents=True, exist_ok=False); public.mkdir(parents=True, exist_ok=False)
    try:
        binding = source_binding(source)
        lock = dict(schema='EIS_CLOCK_TIE_PRODUCT_V2_LOCK', identity=identity(), source=binding,
                    assumption_version=ASSUMPTION, cached_member_bytes=RAW_BYTES, expected_numeric_rows=EXPECTED_ROWS)
        dump(private / 'PRIVATE_LOCK.json', lock)
        out = dict(status='PREPARED_CACHE_ONLY_CLOCK_TIE_V2', identity=identity(), assumption_version=ASSUMPTION,
                   source_v1_status=binding['source_v1_status'], source_hashes=SOURCE_HASHES,
                   private_lock_sha256=sha(private / 'PRIVATE_LOCK.json'), new_ZIP_member_opens=0,
                   cached_member_numeric_parses=0, product_array_loads=0, fit_calls=0, forward_calls=0, optimizer_updates=0)
        dump(public / 'PRODUCT_PREPARE.json', out); return out
    except Exception as error:
        dump(private / 'PREPARE_FAILURE.json', dict(error_type=type(error).__name__, error=str(error)))
        dump(public / 'PRODUCT_PREPARE_FAILURE.json', dict(status='STOP_PREPARE_NO_RETRY', error_type=type(error).__name__, new_ZIP_member_opens=0))
        raise


def run(private, public):
    locations(private, public)
    with (private / 'CLAIM.json').open('x', encoding='utf-8') as stream:
        stream.write('{"status":"CLAIMED_ONCE_NO_RETRY"}\n')
    counters = dict(new_ZIP_member_open_attempts=0, full_member_CRC_checks=0, cached_member_numeric_parses=0,
                    numeric_scalar_parse_attempts=0, numeric_scalar_parses_completed=0, numeric_rows_parsed=0,
                    rows_without_trailing_empty=0, rows_with_explicit_trailing_empty=0, product_array_loads=0,
                    fit_calls=0, scaler_fits=0, context_calls=0, forward_calls=0, optimizer_updates=0)
    stage = 'VERIFY_LOCK_AND_SOURCE_HASHES'
    try:
        lock = json.loads((private / 'PRIVATE_LOCK.json').read_bytes())
        if lock['identity'] != identity() or lock['assumption_version'] != ASSUMPTION or lock['cached_member_bytes'] != RAW_BYTES or lock['expected_numeric_rows'] != EXPECTED_ROWS:
            raise TieError('V2_LOCK_CHANGED')
        published = json.loads((public / 'PRODUCT_PREPARE.json').read_bytes())
        if published['private_lock_sha256'] != sha(private / 'PRIVATE_LOCK.json'):
            raise TieError('PUBLIC_V2_LOCK_BINDING_CHANGED')
        source = Path(lock['source']['source_root'])
        binding = source_binding(source)
        if binding != lock['source']:
            raise TieError('BOUND_V1_SOURCE_CHANGED')
        builder, parser = dependencies()
        stage = 'PARSE_ONE_FIXED_CACHED_ROLE'
        body = (source / 'UNSUPPORTED_01299.raw.bin').read_bytes()
        if len(body) != RAW_BYTES or hashlib.sha256(body).hexdigest() != SOURCE_HASHES['UNSUPPORTED_01299.raw.bin']:
            raise TieError('CACHED_ROLE_CHANGED_BEFORE_PARSE')
        counters['cached_member_numeric_parses'] += 1
        values = parser.parse_rows(body, 'GCPL', counters)
        if values.shape != (EXPECTED_ROWS, 6):
            raise TieError('CACHED_ROLE_ROW_COUNT_CHANGED')
        description = adjudicate_array(values)
        stage = 'LOAD_OLD_PRODUCT_AND_APPLY_FOUR_ENTRIES'
        with np.load(source / 'PRODUCT.npz', allow_pickle=False) as saved:
            old = {key: saved[key] for key in saved.files}
        counters['product_array_loads'] += 1
        product, support = apply_one_role(old, binding['role'], description, builder.finalize_support)
        stage = 'SAVE_NEW_PRODUCT_AND_PROVENANCE'
        np.savez_compressed(private / 'PRODUCT.npz', **product)
        for name in ('CELL_METADATA.json', 'PRIVATE_ROLE_LEDGER.jsonl'):
            (private / name).write_bytes((source / name).read_bytes())
        proof = dict(assumption_version=ASSUMPTION, role=binding['role'], description=description,
                     source_v1_status=binding['source_v1_status'], source_hashes=SOURCE_HASHES,
                     changed_primitive_entries=['targets[5,43]', 'target_mask[5,43]', 'future_actions[5,43,2]', 'future_actions_mask[5,43,2]'],
                     all_other_primitive_array_bytes_equal=True, all_rows_preserved=True, time_values_changed=False,
                     time_integration_used=False, original_role_ledger_copied_byte_exact=True)
        dump(private / 'ADJUDICATION.json', proof)
        old_receipt = json.loads((source / 'PRIVATE_PRODUCT_RECEIPT.json').read_bytes())
        receipt = dict(status='PASS_FIXED_SOURCE_DATA_PRODUCT' if support['all_source_cells_qualified'] else 'STOP_FIXED_SOURCE_DATA_PRODUCT_QUALIFICATION',
                       **counters, **support, source_cells=24, expected_roles=5616, source_v1_status=binding['source_v1_status'],
                       assumption_version=ASSUMPTION, source_v1_receipt_sha256=SOURCE_HASHES['PRIVATE_PRODUCT_RECEIPT.json'],
                       source_v1_lock_sha256=SOURCE_HASHES['PRIVATE_LOCK.json'], source_v1_role_status_counts=old_receipt['role_status_counts'],
                       source_v1_member_CRC_checks=old_receipt['full_member_CRC_checks'],
                       source_v1_returned_member_bytes=old_receipt['returned_member_bytes'],
                       source_v1_numeric_scalar_parse_attempts=old_receipt['numeric_scalar_parse_attempts'],
                       source_v1_numeric_scalar_parses_completed=old_receipt['numeric_scalar_parses_completed'],
                       product_sha256=sha(private / 'PRODUCT.npz'), cell_metadata_sha256=sha(private / 'CELL_METADATA.json'),
                       role_ledger_sha256=sha(private / 'PRIVATE_ROLE_LEDGER.jsonl'), adjudication_sha256=sha(private / 'ADJUDICATION.json'),
                       private_lock_sha256=sha(private / 'PRIVATE_LOCK.json'))
        dump(private / 'PRIVATE_PRODUCT_RECEIPT.json', receipt)
        out = dict(**receipt, private_receipt_sha256=sha(private / 'PRIVATE_PRODUCT_RECEIPT.json'), identity=identity(),
                   qualification_not_model_training=True,
                   scope='cached_time_tie_assumption_not_time_repair_or_online_plan_or_SOH_certification')
        dump(public / 'SOURCE_PRODUCT_QUALIFICATION.json', out); return out
    except Exception as error:
        failure = dict(status='STOP_CLOCK_TIE_V2_NO_RETRY', stage=stage, error_type=type(error).__name__, error=str(error),
                       assumption_version=ASSUMPTION, source_v1_status='STOP_FIXED_SOURCE_DATA_PRODUCT_QUALIFICATION', **counters)
        dump(private / 'FAILURE.json', failure)
        dump(public / 'SOURCE_PRODUCT_QUALIFICATION.json', {key: value for key, value in failure.items() if key != 'error'} | {'private_failure_sha256': sha(private / 'FAILURE.json')})
        raise


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--source-root', type=Path); parser.add_argument('--private-root', type=Path, required=True)
    parser.add_argument('--public-root', type=Path, required=True); args = parser.parse_args()
    if args.action == 'prepare':
        if args.source_root is None:
            parser.error('prepare requires --source-root')
        result = prepare(args.source_root, args.private_root, args.public_root)
    else:
        result = run(args.private_root, args.public_root)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
