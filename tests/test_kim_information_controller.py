"""No subprocess/Git/network calls: publication failures must stop before commit."""
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import orchestrate_kim_information_controls as controller


def test_unrelated_staging_stops_before_commit_or_push(tmp_path):
    calls=[]
    path=controller.PUBLIC/'units/U001.json'
    relative=path.relative_to(controller.ROOT).as_posix()
    def command(args,directory,label):
        calls.append(args)
        return relative+'\nunrelated_private_file.npz' if label.endswith('_staged') else ''
    with patch.object(controller,'command',side_effect=command):
        with pytest.raises(RuntimeError,match='UNEXPECTED_STAGING'):
            controller.publish(path,tmp_path,'artificial')
    assert len(calls)==2
    assert not any('commit' in args or 'push' in args for args in calls)


def test_remote_head_mismatch_refused(tmp_path):
    with patch.object(controller,'command',side_effect=['a'*40,'b'*40+'\t'+controller.REF]):
        with pytest.raises(RuntimeError,match='REMOTE_HEAD_MISMATCH'):
            controller.verify_remote(tmp_path,'artificial')


def test_publisher_is_bound_to_new_namespace_and_its_own_code():
    assert 'scripts/orchestrate_kim_information_controls.py' in controller.BOUND
    assert controller.REMOTE=='https://github.com/fallenplum/PCSA.git'
    assert controller.PUBLIC.name=='kim_information_controls_v1'
    assert controller.PRIVATE.name=='kim_information_controls_v1'
