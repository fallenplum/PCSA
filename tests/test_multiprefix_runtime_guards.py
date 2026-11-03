"""The old completed experiment must never authorize new target access."""
import os
import pytest
from scripts.multiprefix_signal_confirmation import common as c

def test_new_target_requires_own_complete_seal(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError,match='NEW_TARGET_BEFORE_NEW_SOURCE_SEAL'):
        c.load_data('HUST','test')
    c.write(tmp_path/'SOURCE_SELECTIONS_SEALED.json',dict(status='ALL_20_NEW_SOURCE_SELECTIONS_SEALED',new_fit_receipt_sha256={}))
    with pytest.raises(RuntimeError,match='INVALID_NEW_SOURCE_SEAL'):
        c.load_data('HUST','test')

@pytest.mark.skipif(os.name!='posix',reason='Server Linux kernel lock')
def test_live_worker_lock_refuses_duplicate(tmp_path):
    with c.process_lock(tmp_path/'worker.lock'):
        with pytest.raises(BlockingIOError):
            with c.process_lock(tmp_path/'worker.lock'):pass
