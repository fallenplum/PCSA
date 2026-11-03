"""Use an exact reviewed NUL pathspec file for Git add on Windows.

The original scientific code and publication allowlist/review stay unchanged.
Only the argument transport of git add changes; no broad git add is used.
"""
from pathlib import Path, PurePosixPath
import importlib.util, os, subprocess, sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow import publication


def install():
    original_git = publication.git

    def git(*args):
        if tuple(args[:2]) != ('add', '--'):
            return original_git(*args)
        relative = list(args[2:])
        allowed = {p.relative_to(c.ROOT).as_posix() for p in publication.allowed()}
        assert relative and len(relative) == len(set(relative))
        assert set(relative) <= allowed
        for name in relative:
            p = PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts and '\x00' not in name
        raw = ('\x00'.join(relative) + '\x00').encode('utf-8')
        path = c.PRIVATE / 'PUBLICATION_REVIEWED_PATHSPEC.bin'
        path.write_bytes(raw)
        command = ['git', '-c', 'core.autocrlf=false', '-c', 'http.version=HTTP/1.1',
            '--literal-pathspecs', 'add', '--pathspec-from-file=' + str(path), '--pathspec-file-nul']
        result = subprocess.run(command, cwd=c.ROOT, capture_output=True, text=True,
            encoding='utf-8', timeout=55, env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
        if result.returncode:
            c.write(c.PRIVATE / 'PUBLICATION_ERROR.json', dict(
                command=command, returncode=result.returncode, stderr=result.stderr))
            raise RuntimeError('REVIEWED_PATHSPEC_ADD_FAILED')
        c.write(c.PRIVATE / 'PUBLICATION_PATHSPEC_RECEIPT.json', dict(
            status='EXACT_REVIEWED_FILE_SET', files=len(relative),
            pathspec_sha256=c.sha(path), original_argument_characters=sum(len(s)+1 for s in relative),
            short_command_characters=sum(len(s)+1 for s in command),
            script_sha256=c.sha(Path(__file__)), unreviewed_files_included=False))
        return result.stdout.strip()

    publication.git = git
    c.write(c.PUBLIC / 'PUBLICATION_COMMAND_LENGTH_COMPATIBILITY.json', dict(
        status='GIT_ADD_ARGUMENT_TRANSPORT_ONLY',
        reason='reviewed_file_list_exceeds_Windows_CreateProcess_command_line_limit',
        pathspec_encoding='UTF8_NUL_with_literal_pathspecs',
        publication_review_and_allowlist_unchanged=True, broad_git_add_used=False,
        new_optimizer_updates=0, new_model_selections=0, numerical_outputs_changed=False,
        original_publication_code_sha256=c.sha(Path(publication.__file__)),
        adapter_sha256=c.sha(Path(__file__))))


def main():
    install()
    path = c.REPORT / 'TRANSFER_CACHE_COMPATIBILITY.py'
    spec = importlib.util.spec_from_file_location('_sdflow_transfer_compat', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == '__main__':
    main()
