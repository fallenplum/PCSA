"""Synthetic-only model, feature-gradient and suffix-isolation acceptance."""
from __future__ import annotations

import argparse
import json
import time

import torch

try:
    from .model import ARMS, build, diffusion_increment
except ImportError:
    from model import ARMS, build, diffusion_increment


def _synthetic(device):
    generator = torch.Generator().manual_seed(20261114)
    raw = torch.randn(1, 100, 2, 150, 3, generator=generator, device='cpu').to(device)
    reference = (.7 * raw + .1).clone()
    mask = torch.ones(1, 100, 2, 150, dtype=torch.bool, device=device)
    mask[:, 10, 0, 50:60] = False
    mask[:, 20] = False
    groups = torch.randn(1, 100, 4, 12, generator=generator, device='cpu').to(device)
    groups[..., 6:] = 1.
    groups[:, :, :, 0] = 0.
    groups[:, :, :, 6] = 0.
    features = groups.reshape(1, 100, 48)
    return dict(raw=raw, reference=reference, point_mask=mask, features=features)


def run_acceptance(initializer_path, seed=2024, device='cpu'):
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sample = _synthetic(device)
    records = []
    for arm in ARMS:
        model, metadata = build(arm, seed, initializer_path)
        model = model.to(device).eval()
        query = torch.as_tensor([100, 200, 500, 1500, 5000], device=device)
        if arm == 'R0':
            baseline = model(**sample, query_records=query)['queries']
            baseline.square().mean().backward()
            baseline_grad = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
            model.zero_grad(set_to_none=True)
        model.capture_selection = model.capture_operator_grad = True
        output = model(**sample, query_records=query, return_context=True)
        assert output['queries'].shape == (1, 5)
        assert bool(torch.isfinite(output['queries']).all())
        assert torch.equal(output['queries'][:, 0], output['anchor'])
        expected_native = .8 + .2 * output['queries']
        assert torch.equal(output['context']['native_prediction'], expected_native)
        if model.effective_diffusion:
            damage = output['context']['effective_damage']
            assert bool((damage[:, 1:] >= damage[:, :-1]).all())
            if arm != 'F3':
                assert bool((output['queries'][:, 1:] <= output['queries'][:, :-1] + 1e-6).all())
            if arm == 'F3':
                assert bool((output['context']['native_residual'].abs() <= .05).all())
        output['queries'].square().mean().backward()
        reconstruction_error = float(model.selection_details['reconstruction_error'].detach())
        assert reconstruction_error < 1e-4, (arm, reconstruction_error)
        retained_gradients = {}
        for name in ('delta', 'B', 'C', 'content', 'gate', 'mixed', 'output'):
            gradient = model.selection_full[name].grad
            assert gradient is not None and bool(torch.isfinite(gradient).all()), (arm, name)
            retained_gradients[name] = float(gradient.norm())
        if arm == 'R0':
            assert torch.equal(baseline, output['queries'])
            for name, parameter in model.named_parameters():
                assert torch.equal(baseline_grad[name], parameter.grad), ('R0_CAPTURE_WEIGHT_GRADIENT_CHANGED', name)
        missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
        nonfinite = [name for name, parameter in model.named_parameters()
                     if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())]
        assert not missing and not nonfinite, (arm, missing, nonfinite)
        active = [name for name, parameter in model.named_parameters() if bool((parameter.grad != 0).any())]
        feature_active = [name for name in active if name.startswith('physics_groups')]
        if arm != 'R0':
            assert feature_active, arm
        with torch.no_grad():
            model.capture_selection = model.capture_operator_grad = False
            cutoff = 40
            future_query = torch.as_tensor([40, 100, 500, 1500], device=device)
            base = model(**sample, cutoff=cutoff, query_records=future_query)['queries']
            changed = {name: value.clone() for name, value in sample.items()}
            for name in ('raw', 'reference', 'features'):
                changed[name][:, cutoff:] = torch.nan
            modified = model(**changed, cutoff=cutoff, query_records=future_query)['queries']
            assert torch.equal(base, modified), ('SUFFIX_ISOLATION_FAILED', arm)
            reordered = model(**sample, cutoff=cutoff, query_records=future_query[[2, 0, 3, 1]])['queries']
            assert torch.allclose(reordered, base[:, [2, 0, 3, 1]], atol=1e-6, rtol=1e-6)
            if arm != 'R0':
                alternate = {name: value.clone() for name, value in sample.items()}
                alternate['features'][:, :, 1] += 2.
                alternate_output = model(**alternate, query_records=query)['queries']
                assert not torch.equal(output['queries'].detach(), alternate_output), ('FEATURE_INPUT_INACTIVE', arm)
        records.append(dict(arm=arm, parameters=metadata['parameters'], all_parameter_gradients_defined=True,
                            finite_gradients=True, parameter_tensors_with_nonzero_gradient=len(active),
                            observed_nonzero_gradient_scalar_count=sum(int((parameter.grad != 0).sum())
                                                                      for parameter in model.parameters()),
                            feature_parameter_tensors_with_nonzero_gradient=len(feature_active),
                            actual_intermediate_gradient_norms=retained_gradients,
                            local_ssm_reconstruction_absolute_error=reconstruction_error,
                            R0_capture_preserves_predictions_and_weight_gradients=arm == 'R0',
                            suffix_isolation_exact=True, query_permutation=True))
        del output, model
    initial = torch.as_tensor([1e-3, .7, 5.], dtype=torch.float64, device=device)
    rate = torch.as_tensor([.1, 2., 30.], dtype=torch.float64, device=device)
    tau = torch.as_tensor([0., 1e-10, 4.96], dtype=torch.float64, device=device)
    stable = diffusion_increment(initial, rate, tau)
    assert bool(torch.isfinite(stable).all()) and stable[0] == 0 and bool((stable >= 0).all())
    return dict(status='SYNTHETIC_PHYSICS_MODEL_ACCEPTANCE_PASS', device=str(device), arms=records,
                actual_battery_data_reads=0, target_labels_read=0, optimizer_updates=0,
                wall_seconds=time.monotonic() - started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--initializer', required=True)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    print(json.dumps(run_acceptance(args.initializer, args.seed, args.device)))
