"""Use the fixed worker plus a non-parameter RLinear trainer marker."""
from pathlib import Path
import sys
from scripts.viq10lodo_srsr_head_anchor_v1 import controller

original_popen = controller.subprocess.Popen
worker = Path(__file__).with_name('rlinear_worker_compat.py')


def launch(command, *args, **kwargs):
    expected = 'scripts.viq10lodo_srsr_head_anchor_v1.worker'
    if (isinstance(command, list) and len(command) >= 7
            and command[1:3] == ['-m', expected]
            and '--name' in command
            and command[command.index('--name') + 1].startswith('RLinear-VIQ__')):
        command = [sys.executable, str(worker), *command[3:]]
    return original_popen(command, *args, **kwargs)


if __name__ == '__main__':
    controller.subprocess.Popen = launch
    controller.main()
