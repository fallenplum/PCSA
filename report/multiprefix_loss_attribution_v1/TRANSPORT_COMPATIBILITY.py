"""Use the already authenticated interpreter for archive transport only.

The frozen training, evaluation, models and bridge source remain unchanged.
Only the archive command's executable is substituted; its encoded Python
payload, path guards, file membership and SHA checks are unchanged.
"""
import hashlib
import shlex
import sys
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.multiprefix_loss_attribution import common as c,bridge


def main():
    c.verify_lock()
    runtime=c.read(c.PRIVATE/'TRANSPORT_RUNTIME.json')
    executable=runtime['archive_python']
    assert isinstance(executable,str) and PurePosixPath(executable).is_absolute()
    assert not any(value in executable for value in ('\n','\r','\0'))
    original=bridge.execute
    def compatible(client,command,timeout=60):
        prefix='/usr/bin/python3 -c '
        if command.startswith(prefix):
            command=shlex.quote(executable)+' -c '+command[len(prefix):]
        return original(client,command,timeout)
    bridge.execute=compatible
    c.write(c.PUBLIC/'TRANSPORT_COMPATIBILITY.json',dict(
        status='TRANSPORT_ONLY_INTERPRETER_ADAPTER_ACTIVE',
        diagnosed_system_python='3.8.10',matched_archive_python='3.11.9',
        executable_identity_sha256=hashlib.sha256(executable.encode()).hexdigest(),
        frozen_bridge_sha256=c.sha(c.ROOT/'scripts/multiprefix_loss_attribution/bridge.py'),
        adapter_sha256=c.sha(Path(__file__)),
        scientific_execution_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        scientific_code_changed=False,training_restarted=False,additional_optimizer_updates=0,
        archive_payload_path_guards_and_hash_checks_changed=False))
    bridge.main()


if __name__=='__main__':main()
