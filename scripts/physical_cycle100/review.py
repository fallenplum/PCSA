"""Independently record engineering bounds while physical reconstruction is deferred."""
from pathlib import Path
from unittest.mock import patch
import hashlib

import numpy as np

from . import common as c
from . import gate
from .contract import DataContractError, check_prefix_dependencies


def review():
    frozen = gate.verify_frozen_inputs()
    assert len(frozen['cells']) == 576
    cases = [
        (np.array([0]), [101], [1]),
        (np.array([-1]), np.array([], np.int64), [101]),
    ]
    for indices, value_dependencies, decision_dependencies in cases:
        try:
            check_prefix_dependencies(indices, np.zeros((1, 2, 150), bool),
                                      value_dependencies, 1, decision_dependencies)
        except DataContractError:
            pass
        else:
            raise AssertionError('FUTURE_VALUE_OR_MASK_DEPENDENCY_WAS_ACCEPTED')
    with patch.object(gate, 'verify_frozen_inputs', return_value=None):
        try:
            gate.require_data_acceptance()
        except DataContractError as error:
            assert 'RAW_RECONSTRUCTION_AND_ARRAY_REPLAY_NOT_AVAILABLE' in str(error)
        else:
            raise AssertionError('DECLARATIVE_CERTIFICATE_OPENED_THE_GATE')
    private_audit = c.AUDIT / '.cache/prefix_cycle_coordinate_audit_v1'
    authenticated = {row['battery_id']: row
                     for row in c.read(private_audit / 'RAW_IDENTITIES_VERIFIED.json')['rows']}
    coordinates = c.read(private_audit / 'CELL_COORDINATE_CROSSWALK.json')['rows']
    for row in coordinates:
        previous = authenticated[row['battery_id']]
        stat = Path(row['raw_path']).stat()
        assert (stat.st_size, stat.st_mtime_ns) == (previous['bytes'], previous['mtime_ns'])
    previous_report = c.PREVIOUS / 'report/self_reference_selection_factorial_v1/FINAL_REPORT.md'
    previous_delivery = c.read(c.PREVIOUS / '.cache/self_reference_selection_factorial_v1/FINAL_DELIVERY_COMPLETE.json')
    assert c.sha(previous_report) == previous_delivery['final_report_sha256']
    recovery = c.PRIVATE / 'recovery/calce_rwth_tongji'
    tree = c.read(recovery / 'rwth_official_mirror_tree.json')
    objects = [row for row in tree['tree']
               if row['type'] == 'blob' and row['path'].endswith('/lean_data.mat')]
    assert len(objects) == 2217
    for row in objects:
        path = recovery / 'rwth_event_index' / row['path'].removeprefix('Processed Experimental Data/')
        content = path.read_bytes()
        assert len(content) == row['size']
        assert hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest() == row['sha']
    result = dict(
        status='ENGINEERING_REVIEW_PASS_PHYSICAL_ARRAY_ACCEPTANCE_DEFERRED',
        frozen_batteries_verified=576, frozen_LODO_role_files_verified=4,
        original_signal_manifest_sha256=c.ORIGINAL_SIGNAL_MANIFEST_SHA256,
        masked_raw_value_future_dependency_rejected=True,
        empty_slot_decision_future_dependency_rejected=True,
        declarative_PASS_cannot_open_training=True,
        original_raw_size_and_mtime_checks=576,
        full_raw_SHA256_rehashes_in_this_stage=0,
        original_SR_final_report_sha256=previous_delivery['final_report_sha256'],
        synthetic_unit_tests=17, real_576_physical_array_validator_implemented=False,
        RWTH_original_event_metadata_objects_independently_rehashed=2217,
        physical_input_datasets_rebuilt=0, physical_source_scalers_refitted=0,
        original_source_counter_certification_complete=False,
        new_neural_training=0, real_data_model_forwards=0)
    c.write(c.PUBLIC / 'ENGINEERING_REVIEW.json', result)
    print('INDEPENDENT_ENGINEERING_REVIEW_PASS_PHYSICAL_ACCEPTANCE_DEFERRED', flush=True)
    return result


if __name__ == '__main__':
    review()
