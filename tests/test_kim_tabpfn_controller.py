"""Publication boundary checks with fake commands: no Git, model or network."""
from pathlib import Path
import json
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import orchestrate_kim_tabpfn_source as controller


def test_inference_child_uses_private_environment():
    argv = controller.runner_arguments()
    assert Path(argv[0]).name == 'python.exe'
    assert 'venv' in Path(argv[0]).parts
    assert argv[1] == 'scripts/run_kim_tabpfn_source.py'


def test_unrelated_staging_prevents_commit_and_push(tmp_path, monkeypatch):
    path = controller.PUBLIC / 'units/T001.json'
    commands = []

    def fake(args, directory, label):
        commands.append(args)
        return 'unrelated-private-file.txt' if args[:3] == ['git', 'diff', '--cached'] else ''

    monkeypatch.setattr(controller, 'command', fake)
    with pytest.raises(RuntimeError, match='UNEXPECTED_STAGING'):
        controller.publish(path, tmp_path, 'artificial')
    assert not any(args[1] in ('commit', 'push') for args in commands)


def test_single_public_receipt_uses_exact_pcsa_branch_without_force(tmp_path, monkeypatch):
    path = controller.PUBLIC / 'units/T001.json'
    relative = path.relative_to(controller.ROOT).as_posix()
    commands = []

    def fake(args, directory, label):
        commands.append(args)
        return relative if args[:4] == ['git', 'diff', '--cached', '--name-only'] else ''

    monkeypatch.setattr(controller, 'command', fake)
    monkeypatch.setattr(controller, 'verify_remote', lambda *a: 'a' * 40)
    assert controller.publish(path, tmp_path, 'artificial') == 'a' * 40
    assert ['git', 'push', 'https://github.com/fallenplum/PCSA.git',
            'HEAD:refs/heads/codex/autonomous-research-20261020'] in commands
    assert not any('--force' in arg for args in commands for arg in args)
    assert [args for args in commands if args[:2] == ['git', 'add']] == [['git', 'add', '--', relative]]


def test_failed_command_preserves_stderr_and_has_no_retry(tmp_path, monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args[0], 23, 'artificial stdout', 'artificial failure')

    monkeypatch.setattr(controller.subprocess, 'run', fake)
    with pytest.raises(RuntimeError, match='artificial_EXIT_23'):
        controller.command(['fake-never-executed'], tmp_path, 'artificial')
    assert len(calls) == 1
    assert (tmp_path / 'artificial.stderr.log').read_text() == 'artificial failure'


def test_failed_prediction_retains_completed_context_in_failure_accounting(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, 'PRIVATE', tmp_path)
    directory = tmp_path / 'units/T001'
    directory.mkdir(parents=True)
    counters = dict(context_fit_attempts=1, completed_context_fits=1,
                    prediction_attempts=1, completed_predictions=0, optimizer_updates=0)
    (directory / 'RUNTIME_LEDGER.json').write_text(json.dumps({'counters': counters}))
    result = controller.observed_unit_accounting([{'unit': 'T001'}, {'unit': 'T002'}])
    assert result['totals'] == counters
    assert result['unit_ledgers_observed'] == 1
    assert result['audit_errors'] == []
