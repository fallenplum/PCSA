"""Exercise the actual five-policy state machine using synthetic tiny tensors."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import torch

TASK = Path(__file__).resolve().parents[1]
SOURCE = TASK.parent / '_srsr_representation_head_mechanism_v1/repository/research/srsr_representation_head_mechanism_v1/code'
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location('f0resume', TASK / 'scripts/__init__.py',
                                            submodule_search_locations=[str(TASK / 'scripts')])
package = importlib.util.module_from_spec(spec)
sys.modules['f0resume'] = package
spec.loader.exec_module(package)
from f0resume import train as t
from f0resume import common as c


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)
        with torch.no_grad():
            self.linear.weight.fill_(.01)
            self.linear.bias.fill_(.02)

    def forward(self, raw, reference, point_mask, cutoff=100):
        value = self.linear(raw).squeeze(-1) + cutoff * .0001
        return dict(queries=value[:, None].expand(-1, 128), anchor=value)


def pack():
    rng = np.random.default_rng(145)
    x = rng.normal(size=(18, 2)).astype(np.float32)
    y = rng.normal(scale=.1, size=(18, 5000)).astype(np.float32)
    return dict(raw=x, reference=x, point_mask=np.ones_like(x, bool), target_encoded=y,
                ids=np.asarray([str(i) for i in range(18)]),
                domains=np.asarray([f'client{i // 2}' for i in range(18)]),
                loss_mask=np.ones_like(y, bool), score_mask=np.ones_like(y, bool),
                anchor_label_encoded=y[:, 99], anchor_capacity_state=np.ones(18, np.int8),
                capacity_state=np.ones_like(y, np.int8), archive_sha256='synthetic')


def test_all():
    observations = []
    data = pack()
    for arm in c.ARMS:
        with tempfile.TemporaryDirectory(dir=TASK, prefix='qa_resume_') as folder:
            root = Path(folder)
            original_write = c.atomic_torch
            common_patches = [patch.object(c, 'LOCAL_STEPS', 2),
                              patch.object(c, 'verify_lock', return_value='synthetic_lock'),
                              patch.object(c, 'load_role', return_value=data),
                              patch.object(c, 'build', side_effect=lambda device: (Toy().to(device), {})),
                              patch.object(t.groups, 'validate_model', return_value={}),
                              patch.object(t, 'update_conflicts', return_value={'synthetic': True})]
            for item in common_patches:
                item.start()
            try:
                with patch.object(c, 'PRIVATE', root / 'full/private'), patch.object(c, 'PUBLIC', root / 'full/public'):
                    full = t.fit('RWTH', arm, .001, .1 if arm == 'FEDPROX' else 0., rounds=2,
                                 phase='pilot', device='cpu')
                    expected = torch.load(c.PRIVATE / 'fits' / full['unit'] / 'last.pt', weights_only=False)
                interrupted = False

                def interrupt_after_durable_save(path, value):
                    nonlocal interrupted
                    original_write(path, value)
                    if Path(path).name == 'last.pt' and value['optimizer_updates'] >= 3 and not interrupted:
                        interrupted = True
                        raise InterruptedError('SYNTHETIC_PROCESS_INTERRUPTION_AFTER_DURABLE_COMMIT')

                with patch.object(c, 'PRIVATE', root / 'resume/private'), patch.object(c, 'PUBLIC', root / 'resume/public'):
                    try:
                        with patch.object(c, 'atomic_torch', side_effect=interrupt_after_durable_save):
                            t.fit('RWTH', arm, .001, .1 if arm == 'FEDPROX' else 0., rounds=2,
                                  phase='pilot', device='cpu')
                    except InterruptedError:
                        pass
                    assert interrupted
                    resumed = t.fit('RWTH', arm, .001, .1 if arm == 'FEDPROX' else 0., rounds=2,
                                    phase='pilot', device='cpu')
                    actual = torch.load(c.PRIVATE / 'fits' / resumed['unit'] / 'last.pt', weights_only=False)
                for key in ('global', 'global_control'):
                    assert all(torch.equal(expected[key][name], actual[key][name]) for name in expected[key]), (arm, key)
                for key in ('local_models', 'client_controls'):
                    assert all(torch.equal(expected[key][client][name], actual[key][client][name])
                               for client in expected[key] for name in expected[key][client]), (arm, key)
                assert expected['history'] == actual['history']
                assert expected['labels'] == actual['labels']
                assert expected['optimizer_updates'] == actual['optimizer_updates']
                observations.append(dict(arm=arm, bitwise_state_equal=True, source_selections_equal=True,
                                         optimizer_updates=actual['optimizer_updates'],
                                         gradient_batches=actual['gradient_equivalents']))
            finally:
                for item in reversed(common_patches):
                    item.stop()
    result = dict(status='PASS_ALL5_SYNTHETIC_STATE_MACHINE_RESUME', observations=observations,
                  real_battery_inputs=0, real_labels=0, real_optimizer_updates=0,
                  local_steps_test_override=2, real_protocol_local_steps=20,
                  scope='durable_optimizer_step_resume_and_control_state_not_OS_or_GPU_failure_test')
    c.write(TASK / 'report/TRAIN_STATE_MACHINE_SYNTHETIC_ACCEPTANCE.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    test_all()
