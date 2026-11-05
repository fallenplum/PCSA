"""No-forward regression for the authenticated legacy unit name schema."""
import copy
import pytest

from scripts.backbone_flow_factorial_closure import common as c
from scripts.backbone_flow_factorial_closure.evaluate import verify_reused_reference_identity


def test_all_24_frozen_legacy_receipt_identities():
    authentication = c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')
    bindings = c.read(c.PRIVATE/'REUSE_BINDINGS.json')
    reused = [u for u in c.units() if u['action'] == 'reuse']
    assert len(reused) == 24
    for unit in reused:
        auth = authentication[unit['name']]
        binding = bindings[unit['name']]
        assert c.sha(binding['evaluation_receipt_path']) == auth['old_evaluation_receipt_sha256']
        receipt = c.read(binding['evaluation_receipt_path'])
        verify_reused_reference_identity(unit, auth, receipt)
        for key in ('name', 'fold', 'seed', 'arm'):
            invalid = copy.deepcopy(receipt)
            invalid['unit'][key] = 'mismatched'
            with pytest.raises(AssertionError):
                verify_reused_reference_identity(unit, auth, invalid)
