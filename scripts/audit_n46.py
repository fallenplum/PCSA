"""N46 P0 only: real source-train integration, precision and graph contracts.

No formal fit, no outer/inner evaluation, and no model weights are retained.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from src.models.n1_history_query.model import N1HistoryQueryModel
from src.models.n46_prefix_response import (
    N46Adapter, N46Config, GenericCorrection, DirectResponseCorrection,
    ResponseFunctionHead, infer_coefficients, working_covariance,
    training_losses, deterministic_support_mode,
)


def digest(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def synthetic(out):
    package = ROOT / 'experiment_packages/n46_v0_1'
    result = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_contracts.py',
                             '-q', '-p', 'no:cacheprovider'], cwd=package,
                            capture_output=True, text=True)
    (out / 'SUPPLIED_SYNTHETIC_TESTS.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Supplied synthetic tests failed')
    result2 = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_n46_contracts.py',
                              '-q', '-p', 'no:cacheprovider'], cwd=ROOT,
                             capture_output=True, text=True)
    (out / 'PORTED_SYNTHETIC_TESTS.log').write_text(result2.stdout + result2.stderr, encoding='utf-8')
    if result2.returncode:
        raise RuntimeError('Ported synthetic tests failed')
    return {'supplied_exit_code': result.returncode, 'ported_exit_code': result2.returncode,
            'supplied_output': result.stdout.strip(), 'ported_output': result2.stdout.strip()}


def load_source(corpus_root, device):
    import run_n14_source_holdout_coordinates as n14
    import run_n1_candidate_screen as n1
    import run_n32_local_cycle_attribution as n32
    task = {'outer_fold': 'HUST', 'inner_holdout': 'ISU_ILCC'}
    # Read-only path relocation; the unchanged N14 split function is used.
    # No cache is copied, created or rematerialized.
    old_root = n14.ROOT
    n14.ROOT = corpus_root.parent.parent
    try:
        data, tr, va, inner, path = n14.load_task(task)
    finally:
        n14.ROOT = old_root
    audit = n32.split_audit(task, data, tr, va, inner)
    stats = n1.fit_stats(data, tr)
    ds = n32.N32Dataset(data, tr[:4], stats, 'N1A-V4_SOH_RAW')
    batches = []
    for offset in (0, 2):
        raw = torch.utils.data.default_collate([ds[offset], ds[offset + 1]])
        batches.append({k: v.to(device) if torch.is_tensor(v) else v for k, v in raw.items()})
    info = {'task': task, 'scope': 'source-train only, four batteries / two batches of two',
            'corpus_path': str(path.resolve()), 'split_audit': audit,
            'battery_ids': [str(data['file_name'][i]) for i in tr[:4]],
            'source_stat_arrays': {k: v.tolist() for k, v in stats.items()},
            'stored_curve_dtype': str(data['cycle_curve_data'].dtype),
            'stored_soh_dtype': str(data['soh_input'].dtype),
            'encoded_soh_source': 'soh_input, before source-standardization',
            'physical_source': 'source-train z-score SOH; CE/EE forced zero by N1A-V4_SOH_RAW',
            'future_targets_used_only_by_losses': True,
            'query_rounding': 'np.rint(np.linspace(100,4999,128)).astype(np.int64), nearest-even',
            'query_indices': n32.QUERY_INDICES.tolist()}
    return batches, info, torch.as_tensor(n32.QUERY_INDICES, device=device, dtype=torch.long)


def inputs(batch):
    return batch['curves'], batch['physical'], batch['cycle_mask'], batch['soh_prefix']


def real_contracts(batches, qidx, device):
    torch.manual_seed(2024)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(2024)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    base = N1HistoryQueryModel('N1-C0_DIRECT').to(device)
    initial_hash = digest(base)
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else []
    model = N46Adapter(base).to(device)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all() if device.type == 'cuda' else []))
    assert initial_hash == digest(base)
    batch = batches[0]
    x, p, m, s = inputs(batch)
    assert torch.equal(p[:, :, 1:], torch.zeros_like(p[:, :, 1:]))
    model.eval()
    with torch.no_grad():
        baseline = base(x, p, m).trajectory_queries.float() + s[:, 99, None]
        output = model(x, p, m, s)
    assert torch.equal(baseline, output.adapted_queries)
    baseline_error = float((baseline - output.adapted_queries).abs().max())
    truncation = {}
    with torch.no_grad():
        for k in (50, 75):
            before = model.prefix_summary(x, p, m, s, torch.isfinite(s), k)
            xx, pp, ss = x.clone(), p.clone(), s.clone()
            xx[:, k:] = 12345
            pp[:, k:] = -9876
            ss[:, k:] = 54321
            after = model.prefix_summary(xx, pp, m, ss, torch.isfinite(ss), k)
            assert torch.equal(before.mean_queries, after.mean_queries)
            assert torch.equal(before.pooled, after.pooled)
            truncation[str(k)] = {'max_abs_suffix_effect': 0.0, 'true_truncation': True}
    model.train()
    base.history_blocks[1].attn.eval()
    flags_before = [child.training for child in base.modules()]
    calls = []
    def hook(mod, args):
        calls.append({'cutoff': args[0].shape[1], 'base_training': mod.training,
                      'input_dtype': str(args[0].dtype),
                      'autocast_enabled': torch.is_autocast_enabled(device.type),
                      'all_submodules_eval': all(not child.training for child in mod.modules())})
    handle = base.register_forward_pre_hook(hook)
    with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == 'cuda' else torch.bfloat16, enabled=device.type == 'cuda'):
        output_amp = model(x, p, m, s)
    handle.remove()
    assert [child.training for child in base.modules()] == flags_before
    assert [v['cutoff'] for v in calls] == [100, 50, 75]
    assert all(v['all_submodules_eval'] and not v['autocast_enabled'] for v in calls[1:])
    assert output_amp.support_mean.requires_grad
    assert output_amp.diagnostics['coefficients'].dtype == torch.float32
    assert output_amp.diagnostics['query_correction'].dtype == torch.float32
    with deterministic_support_mode(base):
        direct_support = model.prefix_summary(x, p, m, s, torch.isfinite(s), 50)
        direct_support2 = model.prefix_summary(x, p, m, s, torch.isfinite(s), 50)
    assert torch.equal(direct_support.mean_queries, direct_support2.mean_queries)
    assert [child.training for child in base.modules()] == flags_before
    target, valid = batch['target'][:, qidx], batch['target_mask'][:, qidx]
    model.zero_grad(set_to_none=True)
    output = model(x, p, m, s)
    losses = training_losses(output, target, valid)
    losses['head'].backward()
    assert all(v.grad is None for v in base.parameters())
    assert float(model.head.gamma_raw.grad.abs()) > 0
    assert all(v.grad is not None and float(v.grad.abs().sum()) == 0 for v in model.head.basis.parameters())
    gamma_grad = float(model.head.gamma_raw.grad)
    model.zero_grad(set_to_none=True)
    model.head.gamma_raw.data.fill_(0.2)
    output = model(x, p, m, s)
    losses = training_losses(output, target, valid)
    head_optimizer = torch.optim.AdamW(model.head.parameters(), lr=3e-4, weight_decay=1e-4)
    base_optimizer = torch.optim.AdamW(base.parameters(), lr=3e-4, weight_decay=1e-4)
    assert not ({id(v) for g in base_optimizer.param_groups for v in g['params']} &
                {id(v) for g in head_optimizer.param_groups for v in g['params']})
    base_before = digest(base)
    losses['head'].backward()
    received_head = []
    for name, param in model.head.named_parameters():
        assert param.grad is not None and bool(torch.isfinite(param.grad).all())
        assert float(param.grad.abs().sum()) > 0, name
        received_head.append(name)
    torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1)
    head_optimizer.step()
    assert digest(base) == base_before
    model.zero_grad(set_to_none=True)
    head_before = digest(model.head)
    output = model(x, p, m, s)
    losses = training_losses(output, target, valid)
    losses['base'].backward()
    assert all(v.grad is None for v in model.head.parameters())
    active_names = [name for name, param in base.named_parameters() if param.grad is not None]
    inactive_names = [name for name, param in base.named_parameters() if param.grad is None]
    active = sum(param.numel() for name, param in base.named_parameters() if name in active_names)
    inactive = sum(param.numel() for name, param in base.named_parameters() if name in inactive_names)
    torch.nn.utils.clip_grad_norm_(base.parameters(), 1)
    base_optimizer.step()
    assert digest(model.head) == head_before
    assert active == 690784 and active + inactive == 807652
    # AMP solver has exactly the FP32 solution when its supplied inputs match.
    a = torch.randn(2, 12, 4, device=device)
    r = torch.randn(2, 12, device=device)
    mask = torch.ones(2, 12, device=device, dtype=torch.bool)
    mask[0, [1, 6, 10]] = False
    a[0, ~mask[0]] = float('nan')
    r[0, ~mask[0]] = float('nan')
    rho = working_covariance(N46Config()).to(device)
    c_fp32, _ = infer_coefficients(a, r, mask, rho, 0.1)
    with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == 'cuda' else torch.bfloat16):
        c_amp, _ = infer_coefficients(a, r, mask, rho, 0.1)
        controls = [GenericCorrection().to(device), DirectResponseCorrection().to(device)]
        corrections = [controls[0](output.diagnostics['pooled_100'], s[:, 99]),
                       controls[1](output.diagnostics['pooled_100'], s[:, 99], output.response, output.support_mask)]
    assert torch.equal(c_fp32, c_amp)
    assert all(v.dtype == torch.float32 for v in corrections)
    model.eval()
    with torch.no_grad():
        exact = model(x, p, m, s)
        with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == 'cuda' else torch.bfloat16, enabled=device.type == 'cuda'):
            approximate = model(x, p, m, s)
    fp32_losses = training_losses(exact, target, valid)
    amp_losses = training_losses(approximate, target, valid)
    assert all(bool(torch.isfinite(v)) for v in amp_losses.values())
    diag = exact.diagnostics
    singular = torch.linalg.svdvals(diag['whitened_basis'])
    gram_eig = torch.linalg.eigvalsh(diag['gram'])
    return {'status': 'PASS', 'scope': 'SMOKE_ONLY / source-train, no forecasting claim',
            'base_initial_sha256': initial_hash, 'baseline_zero_gamma_max_abs_encoded': baseline_error,
            'cpu_cuda_rng_preserved_on_head_construction': True, 'suffix_invariance': truncation,
            'support_calls': calls, 'mixed_training_flags_restored': True,
            'support_deterministic_dropout_off_fp32_with_autograd': True,
            'zero_gamma_first_step_gradient': gamma_grad,
            'nonzero_gamma_all_head_parameters_finite_nonzero_gradient': received_head,
            'base_total_parameters': active + inactive, 'base_active_parameters': active,
            'base_inactive_parameters': inactive, 'base_inactive_names': inactive_names,
            'base_active_names': active_names, 'head_total_active_parameters': sum(v.numel() for v in model.head.parameters()),
            'complete_total_parameters': sum(v.numel() for v in model.parameters()),
            'disjoint_optimizers': True, 'head_step_base_unchanged': True, 'base_step_head_unchanged': True,
            'solver_autocast_same_input_max_abs': float((c_fp32 - c_amp).abs().max()),
            'head_correction_dtype_in_external_amp': str(approximate.diagnostics['query_correction'].dtype),
            'fp32_base_loss': float(fp32_losses['base']), 'amp_base_loss': float(amp_losses['base']),
            'fp32_head_loss': float(fp32_losses['head']), 'amp_head_loss': float(amp_losses['head']),
            'amp_fp32_prediction_max_abs_encoded': float((exact.adapted_queries - approximate.adapted_queries).abs().max()),
            'support_singular_values': singular.cpu().tolist(), 'gram_eigenvalues': gram_eig.cpu().tolist(),
            'effective_df': diag['effective_df'].cpu().tolist(),
            'valid_support_counts': diag['valid_support_count'].cpu().tolist(),
            'torch_version': torch.__version__, 'device': str(device),
            'cuda_device': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'no_weights_saved': True}


def shared_trajectory_smoke(batches, qidx, device):
    """Two short updates, paired head seeds; not two formal training epochs."""
    torch.manual_seed(46017)
    original = N1HistoryQueryModel('N1-C0_DIRECT').to(device)
    state = copy.deepcopy(original.state_dict())
    rng_cpu = torch.get_rng_state().clone()
    rng_cuda = torch.cuda.get_rng_state_all() if device.type == 'cuda' else []
    trajectories = []
    for seed in (462024, 462025):
        base = N1HistoryQueryModel('N1-C0_DIRECT').to(device)
        base.load_state_dict(state)
        model = N46Adapter(base, head_seed=seed).to(device).train()
        opt = torch.optim.AdamW(base.parameters(), lr=3e-4, weight_decay=1e-4)
        hopt = torch.optim.AdamW(model.head.parameters(), lr=3e-4, weight_decay=1e-4)
        torch.set_rng_state(rng_cpu)
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(rng_cuda)
        hashes = []
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            hopt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                output = model(*inputs(batch))
            losses = training_losses(output, batch['target'][:, qidx], batch['target_mask'][:, qidx])
            # P0 uses unscaled finite gradients to compare the parameter graph;
            # formal runner independently owns and audits its GradScaler.
            losses['base'].backward()
            losses['head'].backward()
            assert all(v.grad is None or bool(torch.isfinite(v.grad).all()) for v in model.parameters())
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1)
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1)
            opt.step()
            hopt.step()
            hashes.append(digest(base))
        trajectories.append(hashes)
    assert trajectories[0] == trajectories[1]
    return {'status': 'PASS', 'scope': 'SMOKE_ONLY: two source-train batches, no validation or formal epochs',
            'head_seeds': [462024, 462025], 'base_step_sha256': trajectories,
            'base_common_step_bitwise_equal': True,
            'limitation': 'Two updates establish this local paired execution only, not all CUDA training epochs.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--skip-synthetic', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'report/n46'
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    receipt = {'status': 'RUNNING', 'phase': 'P0', 'formal_fits': 0}
    try:
        if not args.skip_synthetic:
            receipt['synthetic_tests'] = synthetic(out)
        batches, source, qidx = load_source(args.corpus_root.resolve(), torch.device(args.device))
        receipt['source_data'] = source
        receipt['real_contracts'] = real_contracts(batches, qidx, torch.device(args.device))
        receipt['shared_base_short_trajectory'] = shared_trajectory_smoke(batches, qidx, torch.device(args.device))
        receipt['status'] = 'PASS'
    except Exception:
        receipt['status'] = 'FAILED'
        receipt['traceback'] = traceback.format_exc()
        raise
    finally:
        receipt['wall_seconds'] = time.time() - started
        write(out / 'P0_ENGINEERING_AUDIT.json', receipt)
        print(json.dumps({'status': receipt['status'], 'path': str(out / 'P0_ENGINEERING_AUDIT.json'),
                          'wall_seconds': receipt['wall_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
