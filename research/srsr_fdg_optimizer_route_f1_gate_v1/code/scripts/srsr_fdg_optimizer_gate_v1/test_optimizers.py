"""Small CPU regression checks for the registered optimizer formulas."""
from __future__ import annotations

from collections import OrderedDict
import copy
import io
import json
import unittest

import torch

try:
    from . import optimizers as o
except ImportError:
    import optimizers as o


def example():
    return OrderedDict(weight=torch.tensor([0.3, -0.7], dtype=torch.float64),
                       fixed_position=torch.tensor([1.5, 2.5], dtype=torch.float32),
                       mask_buffer=torch.tensor([True, False]))


class ServerOptimizerChecks(unittest.TestCase):
    def test_01_paper_fedadam_exact_first_step_and_unchanged_buffers(self):
        base = example()
        delta = {'weight': torch.tensor([0.2, -0.4], dtype=torch.float64)}
        original = copy.deepcopy(base)
        result, state, ledger = o.server_fedadam(base, delta, server_lr=0.01)
        first = 0.1 * delta['weight']
        second = 0.99 * torch.full_like(delta['weight'], 0.001 ** 2) + 0.01 * delta['weight'].square()
        expected = original['weight'] + 0.01 * first / (second.sqrt() + 0.001)
        torch.testing.assert_close(result['weight'], expected, rtol=1e-14, atol=1e-14)
        self.assertEqual(state['step'], 1)
        torch.testing.assert_close(state['m']['weight'], first, rtol=1e-14, atol=1e-14)
        torch.testing.assert_close(state['v']['weight'], second, rtol=1e-14, atol=1e-14)
        for name in base:
            self.assertTrue(torch.equal(base[name], original[name]))
            self.assertNotEqual(result[name].data_ptr(), base[name].data_ptr())
        for name in ('fixed_position', 'mask_buffer'):
            self.assertTrue(torch.equal(result[name], base[name]))
        self.assertEqual(ledger['bias_correction'], False)
        self.assertEqual(ledger['parameter_scalars'], 2)
        self.assertAlmostEqual(ledger['delta_abs_quantiles']['0.5'], 0.3)
        self.assertEqual(ledger['server_optimizer_moment_fp32_equivalent_bytes'], 16)

    def test_02_multiple_steps_checkpoint_resume_and_no_state_aliases(self):
        base, state = example(), None
        first_reference = torch.zeros(2, dtype=torch.float64)
        second_reference = torch.full((2,), 0.001 ** 2, dtype=torch.float64)
        weight_reference = base['weight'].clone()
        deltas = ([0.02, -0.03], [0.01, 0.04], [-0.05, 0.02])
        for index, values in enumerate(deltas):
            delta = {'weight': torch.tensor(values, dtype=torch.float64)}
            previous_state = copy.deepcopy(state)
            base, next_state, ledger = o.server_fedadam(base, delta, state, server_lr=0.01)
            first_reference = 0.9 * first_reference + 0.1 * delta['weight']
            second_reference = 0.99 * second_reference + 0.01 * delta['weight'].square()
            weight_reference += 0.01 * first_reference / (second_reference.sqrt() + 0.001)
            torch.testing.assert_close(base['weight'], weight_reference, rtol=1e-13, atol=1e-13)
            self.assertEqual(ledger['server_update'], index + 1)
            if state is not None:
                for key in ('m', 'v'):
                    self.assertTrue(torch.equal(state[key]['weight'], previous_state[key]['weight']))
                    self.assertNotEqual(state[key]['weight'].data_ptr(), next_state[key]['weight'].data_ptr())
            stream = io.BytesIO()
            torch.save(next_state, stream)
            stream.seek(0)
            state = torch.load(stream, map_location='cpu', weights_only=False)
        self.assertEqual(state['step'], len(deltas))

    def test_03_fedavg_weighted_endpoint_recovery_and_zero_delta(self):
        base = example()
        first = base['weight'] + torch.tensor([0.4, -0.2], dtype=torch.float64)
        second = base['weight'] + torch.tensor([-0.1, 0.3], dtype=torch.float64)
        delta = {'weight': 0.25 * (first - base['weight']) + 0.75 * (second - base['weight'])}
        result = o.server_fedavg(base, delta)
        torch.testing.assert_close(result['weight'], 0.25 * first + 0.75 * second, rtol=1e-14, atol=1e-14)
        result, state, ledger = o.server_fedadam(base, {'weight': torch.zeros_like(base['weight'])}, server_lr=0.01)
        for name in base:
            self.assertTrue(torch.equal(result[name], base[name]))
        self.assertEqual(ledger['delta_l2_norm'], 0.0)
        self.assertEqual(ledger['server_step_l2_norm'], 0.0)
        self.assertEqual(state['step'], 1)

    def test_04_torch_adamw_zero_decay_matches_bias_corrected_manual_adam(self):
        parameter = torch.nn.Parameter(torch.tensor([0.3, -0.7], dtype=torch.float64))
        optimizer = torch.optim.AdamW([parameter], lr=0.0003, betas=(0.9, 0.999),
                                     eps=1e-8, weight_decay=0.0, foreach=False, fused=False)
        reference = parameter.detach().clone()
        first = torch.zeros_like(reference)
        second = torch.zeros_like(reference)
        gradients = ([0.2, -0.1], [0.03, 0.4], [-0.1, 0.05])
        for step, values in enumerate(gradients, start=1):
            gradient = torch.tensor(values, dtype=torch.float64)
            parameter.grad = gradient.clone()
            optimizer.step()
            first = 0.9 * first + 0.1 * gradient
            second = 0.999 * second + 0.001 * gradient.square()
            corrected_first = first / (1 - 0.9 ** step)
            corrected_second = second / (1 - 0.999 ** step)
            reference -= 0.0003 * corrected_first / (corrected_second.sqrt() + 1e-8)
            torch.testing.assert_close(parameter.detach(), reference, rtol=1e-13, atol=1e-13)

    def test_05_fedadam_resume_identity_and_invalid_inputs_are_rejected(self):
        base = example()
        delta = {'weight': torch.tensor([0.1, 0.2], dtype=torch.float64)}
        _, state, _ = o.server_fedadam(base, delta, server_lr=0.01)
        invalid = (
            ({'unknown': delta['weight']}, None, 0.01, 0.001),
            ({'weight': torch.tensor([float('nan'), 0.2], dtype=torch.float64)}, None, 0.01, 0.001),
            ({'weight': torch.ones(3, dtype=torch.float64)}, None, 0.01, 0.001),
            ({'weight': delta['weight'].float()}, None, 0.01, 0.001),
            (delta, None, -0.01, 0.001),
            (delta, None, float('nan'), 0.001),
            (delta, None, 0.01, 0.0),
            (delta, state, 0.01, 0.002),
        )
        for bad_delta, bad_state, lr, tau in invalid:
            with self.subTest(lr=lr, tau=tau, keys=list(bad_delta)):
                with self.assertRaises(ValueError):
                    o.server_fedadam(base, bad_delta, bad_state, server_lr=lr, tau=tau)
        changed = copy.deepcopy(state)
        changed['beta2'] = 0.999
        with self.assertRaisesRegex(ValueError, 'IDENTITY_DIFFERS'):
            o.server_fedadam(base, delta, changed, server_lr=0.01)
        changed = copy.deepcopy(state)
        changed['v']['weight'][0] = -1
        with self.assertRaisesRegex(ValueError, 'NONNEGATIVE'):
            o.server_fedadam(base, delta, changed, server_lr=0.01)

    def test_06_server_moments_are_not_pytorch_bias_corrected_adam(self):
        base = {'weight': torch.tensor([0.3], dtype=torch.float64)}
        delta = {'weight': torch.tensor([0.01], dtype=torch.float64)}
        result, _, _ = o.server_fedadam(base, delta, server_lr=0.01)
        parameter = torch.nn.Parameter(base['weight'].clone())
        optimizer = torch.optim.Adam([parameter], lr=0.01, betas=(0.9, 0.99), eps=0.001,
                                    weight_decay=0.0, foreach=False, fused=False)
        parameter.grad = -delta['weight'].clone()
        optimizer.step()
        self.assertGreater(float((result['weight'] - parameter.detach()).abs().max()), 1e-4)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ServerOptimizerChecks))
    print(json.dumps(dict(status='PASS' if result.wasSuccessful() else 'FAIL',
                          tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                          real_data_or_weights_opened=0, neural_training_updates=0,
                          toy_optimizer_updates_only=True)))
    raise SystemExit(0 if result.wasSuccessful() else 1)
