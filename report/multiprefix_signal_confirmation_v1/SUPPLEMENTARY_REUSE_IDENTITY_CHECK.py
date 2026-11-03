"""Close the legacy-receipt key mismatch without changing frozen modules.

Hash only the 28 authenticated historical evaluation receipt files. No model,
optimizer, prediction archive or new target data is loaded by this program.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multiprefix_signal_confirmation import common as c


def run():
    c.verify_lock()
    units = {u['name']: u for u in c.units() if u['action'] == 'reuse'}
    auth_path = c.PUBLIC / 'REUSE_AUTHENTICATION.json'
    authenticated = c.read(auth_path)
    bindings = c.read(c.PRIVATE / 'REUSE_BINDINGS.json')
    assert len(units) == 28 and set(units) == set(authenticated) == set(bindings)
    rows = {}
    for name in sorted(units):
        expected = authenticated[name]['old_evaluation_receipt_sha256']
        assert isinstance(expected, str) and len(expected) == 64
        path = Path(bindings[name]['evaluation_receipt_path'])
        try:
            actual = c.sha(path)
            state = 'PASS' if actual == expected else 'SHA_MISMATCH'
        except OSError:
            actual, state = None, 'MISSING_OR_UNREADABLE'
        rows[name] = dict(status=state, expected_receipt_sha256=expected,
                          actual_receipt_sha256=actual)
    passed = sum(r['status'] == 'PASS' for r in rows.values())
    result = dict(status='PASS' if passed == 28 else 'FAIL',
        reused_units_expected=28, reused_receipts_passed=passed,
        reused_receipts_failed=28-passed, units=rows,
        execution_lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
        frozen_reuse_authentication_sha256=c.sha(auth_path),
        supplementary_script_sha256=c.sha(Path(__file__)),
        scope='full_historical_evaluation_receipt_SHA_check_using_actual_frozen_key',
        actual_frozen_key='old_evaluation_receipt_sha256',
        original_frozen_evaluator_unchanged=True,
        selected_and_prediction_checks='covered_by_frozen_preparation_and_main_evaluation',
        prediction_archives_opened=0, new_target_arrays_decoded=0,
        new_model_forward_calls=0, new_optimizer_updates=0,
        model_loss_labels_query_grid_or_selection_changed=False)
    c.write(c.PUBLIC / 'SUPPLEMENTARY_REUSE_RECEIPT_IDENTITY.json', result)
    assert result['status'] == 'PASS', 'HISTORICAL_EVALUATION_RECEIPT_IDENTITY_FAILED'
    print('SUPPLEMENTARY_REUSE_RECEIPT_IDENTITY_PASS', passed, flush=True)
    return result


if __name__ == '__main__':
    run()
