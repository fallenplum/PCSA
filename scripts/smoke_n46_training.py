"""N46 real-data runner integration smoke; never a formal fit or selection.

Two source-train batches per arm, no saved weights, no inner-domain scoring.
The one steady training-step measurement is a cost estimate, not a benchmark.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import n46_common as c
import run_n46 as runner
from src.models.n46_prefix_response import N46Adapter


def sync():
    torch.cuda.synchronize()


def model_inputs(batch):
    return batch['curves'], batch['physical'], batch['cycle_mask'], batch['soh_prefix'], batch['observed']


def rng_equal(before):
    cpu, cuda = before
    return bool(torch.equal(cpu, torch.get_rng_state()) and
                all(torch.equal(a, b) for a, b in zip(cuda, torch.cuda.get_rng_state_all())))


def init_contracts(batch, device):
    expected = {'B0_SADT': 0, 'B1_AUX_SADT': 0, 'C_POOL': 7640, 'C_RESP': 7770}
    all_variants = list(c.contract()['variants'])
    outputs = {}
    rows = []
    base_hash = None
    for variant in all_variants:
        model = c.build(variant, 2024, device).eval()
        current_hash = c.thash(model.base.state_dict())
        if base_hash is None:
            base_hash = current_hash
        assert current_hash == base_hash, variant
        calls = []
        handle = model.base.register_forward_pre_hook(lambda mod, args: calls.append(args[0].shape[1]))
        with torch.no_grad():
            result = c.forward(model, variant, batch)
        handle.remove()
        assert calls == [100, 50, 75], (variant, calls)
        outputs[variant] = {
            key: value.detach().cpu().clone()
            for key, value in {'mean': result['mean'], 'queries': result['queries'],
                               'support_mean': result['output'].support_mean,
                               'response': result['output'].response}.items()
        }
        added = sum(p.numel() for p in model.head.parameters()) if model.head is not None else 0
        assert added == expected.get(variant, 7653), (variant, added)
        c.seed(2024)
        direct_base = c.old.n7.build_base(device)
        before = (torch.get_rng_state().clone(), torch.cuda.get_rng_state_all())
        if variant.startswith('P_'):
            wrapped = N46Adapter(direct_base, head_seed=462024)
        else:
            wrapped = c.ControlArm(direct_base, variant, 462024)
        assert rng_equal(before), variant
        rows.append({'variant': variant, 'added_parameters': added,
                     'total_parameters': sum(p.numel() for p in model.parameters()),
                     'base_initial_sha256': current_hash, 'prefix_calls': calls,
                     'constructor_preserves_cpu_all_cuda_rng': True})
        del model, direct_base, wrapped, result
        gc.collect()
        torch.cuda.empty_cache()
    for variant, result in outputs.items():
        for key in ('mean', 'queries', 'support_mean', 'response'):
            assert torch.equal(result[key], outputs['P_FULL'][key]), (variant, key)
    return {'status': 'PASS', 'arms': rows,
            'FP32_initial_main_support_response_outputs_bitwise_equal_to_P_FULL': True}


def separation(model, variant, batch, qidx):
    base_params, head_params = runner.parameter_groups(model, variant)
    assert not ({id(p) for p in base_params} & {id(p) for p in head_params})
    if not head_params:
        return {'disjoint': True, 'head_present': False}
    model.eval()
    model.zero_grad(set_to_none=True)
    result = c.forward(model, variant, batch)
    base_loss, head_loss, _, _ = runner.optimize_losses(result, variant, batch['target'][:, qidx], batch['target_mask'][:, qidx])
    head_loss.backward()
    assert all(p.grad is None for p in base_params), variant
    model.zero_grad(set_to_none=True)
    result = c.forward(model, variant, batch)
    base_loss, head_loss, _, _ = runner.optimize_losses(result, variant, batch['target'][:, qidx], batch['target_mask'][:, qidx])
    base_loss.backward()
    assert all(p.grad is None for p in head_params), variant
    model.zero_grad(set_to_none=True)
    return {'disjoint': True, 'head_present': True,
            'head_loss_no_base_gradients': True, 'base_loss_no_head_gradients': True}


def two_steps(variant, split, qidx, device):
    model = c.build(variant, 2024, device)
    base_params, head_params = runner.parameter_groups(model, variant)
    first_batch = split.batch(torch.arange(0, 32))
    graph = separation(model, variant, first_batch, qidx)
    # Graph checks may consume training RNG in future revisions; restore the
    # precisely post-construction random state used by the actual runner.
    model = c.build(variant, 2024, device)
    base_params, head_params = runner.parameter_groups(model, variant)
    opt = torch.optim.AdamW(base_params, lr=3e-4, weight_decay=1e-4)
    hopt = torch.optim.AdamW(head_params, lr=3e-4, weight_decay=1e-4) if head_params else None
    amp = not (variant == 'SOH_MLP' or variant.startswith('FE_'))
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    generator = torch.Generator().manual_seed(2024)
    loader = torch.utils.data.DataLoader(torch.arange(len(split)), batch_size=32, shuffle=True,
                                        num_workers=0, generator=generator)
    steps = []
    hashes = []
    order_hashes = []
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step, ix in enumerate(loader):
        if step == 2:
            break
        b = split.batch(ix)
        opt.zero_grad(set_to_none=True)
        if hopt:
            hopt.zero_grad(set_to_none=True)
        sync()
        started = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            result = c.forward(model, variant, b)
        target, mask = c.old.n1.query_targets(b['target'], b['target_mask'], qidx)
        base_loss, head_loss, main, aux = runner.optimize_losses(result, variant, target, mask)
        assert bool(torch.isfinite(base_loss)) and bool(torch.isfinite(head_loss))
        scaler.scale(base_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(base_params, 1.)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if hopt:
            head_loss.backward()
            assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in head_params)
            torch.nn.utils.clip_grad_norm_(head_params, 1.)
            hopt.step()
        sync()
        seconds = time.perf_counter() - started
        hashes.append(c.thash(model.base.state_dict()) if hasattr(model, 'base') else c.thash(model.state_dict()))
        order_hashes.append(c.thash({'order': b['source_index']}))
        steps.append({'step': step + 1, 'batch_size': len(ix), 'seconds': seconds,
                      'base_loss': float(base_loss), 'head_loss': float(head_loss),
                      'main_mse': float(main), 'aux_mse': float(aux),
                      'base_update_executed': scaler.get_scale() >= before,
                      'AMP_scale': scaler.get_scale()})
    peak = torch.cuda.max_memory_allocated()
    result = {'variant': variant, 'status': 'PASS', 'gradient_graph_contract': graph,
              'steps': steps, 'base_step_sha256': hashes, 'batch_order_sha256': order_hashes,
              'peak_GPU_memory_bytes': peak, 'base_amp': amp,
              'second_step_seconds_not_robust_benchmark': steps[1]['seconds']}
    del model, opt, hopt, base_params, head_params
    gc.collect()
    torch.cuda.empty_cache()
    return result


def metric_contract(val, device):
    model = c.build('P_FULL', 2024, device).eval()
    rows, summary, _, _, _ = c.evaluate(model, 'P_FULL', val, collect=False)
    independent = []
    max_query_delta = 0.
    with torch.no_grad():
        for start in range(0, len(val), 32):
            ix = torch.arange(start, min(start + 32, len(val)))
            b = val.batch(ix)
            q = c.forward(model, 'P_FULL', b)['queries'].float()
            old = model.base(b['curves'], b['physical'], b['cycle_mask']).trajectory_queries.float() + b['soh_prefix'][:, 99, None]
            max_query_delta = max(max_query_delta, float((q - old).abs().max()))
            full = c.old.n1a.interpolate_queries(q, c.query_grid(device), 5000).cpu().numpy()
            mask = b['target_mask'].cpu().numpy().copy()
            mask[:, :100] = False
            independent.extend(c.old.n32.metric_rows_with_horizons(full, b['target'].cpu().numpy(), mask,
                                val.ids[start:start + len(ix)], val.domains[start:start + len(ix)]))
    independent_summary = c.old.n32.metric_summary(independent)
    lookup = {r['battery_id']: r for r in independent}
    compared = [r for r in rows if r['segment'] == 'full' and r['valid_points']]
    for row in compared:
        old = lookup[row['battery_id']]
        for field in ('mape_percent', 'mae', 'rmse'):
            np.testing.assert_allclose(row[field], old[field], rtol=0, atol=0)
        np.testing.assert_allclose(row['signed_bias_soh'], old['bias_encoded'] * .2, rtol=2e-6, atol=2e-8)
    assert summary['dataset_macro_mape_percent'] == independent_summary['dataset_macro_mape_percent']
    assert max_query_delta == 0
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {'status': 'PASS', 'source_validation_batteries': len(val),
            'per_battery_MAPE_MAE_RMSE_bitwise_identical_to_original_N32': True,
            'equal_domain_macro_identical_to_original_N32': True,
            'zero_gamma_queries_equal_original_N1_plus_encoded_anchor': True,
            'max_abs_query_delta': max_query_delta,
            'scope': 'Random initialization only; no source-validation score retained or used for selection.'}


def main():
    out = ROOT / 'report/n46/P0_RUNNER_INTEGRATION.json'
    receipt = {'status': 'RUNNING', 'scope': 'SMOKE_ONLY', 'formal_fits': 0,
               'weights_saved': False, 'inner_evaluated': False}
    started = time.time()
    try:
        device = torch.device('cuda')
        task = c.contract()['screen']['tasks'][0]
        sets, audit, corpus, stats = c.load_task(task)
        # Only source-train and source-validation tensors enter GPU or models.
        train = sets['train'].to(device)
        val = sets['val'].to(device)
        receipt['task'] = task
        receipt['split_audit'] = audit
        receipt['corpus_path'] = str(corpus.resolve())
        receipt['initialization_contract'] = init_contracts(train.batch(torch.arange(32)), device)
        variants = list(c.contract()['variants']) + ['SOH_MLP', 'FE_R4_L0.001', 'FE_R4_L0.1', 'FE_R16_L0.001', 'FE_R16_L0.1']
        qidx = torch.as_tensor(c.old.n6.QUERY_INDICES, device=device, dtype=torch.long)
        receipt['training_steps'] = []
        for variant in variants:
            row = two_steps(variant, train, qidx, device)
            receipt['training_steps'].append(row)
            print(json.dumps({'SMOKE_ONLY': variant, 'step2_seconds': row['steps'][1]['seconds'],
                              'peak_GPU_MB': row['peak_GPU_memory_bytes'] / 2**20}), flush=True)
        paired = {r['variant']: r for r in receipt['training_steps'] if r['variant'] in c.contract()['variants']}
        control_hashes = paired['B1_AUX_SADT']['base_step_sha256']
        for variant, row in paired.items():
            if variant == 'B0_SADT':
                continue
            assert row['base_step_sha256'] == control_hashes, variant
            assert row['batch_order_sha256'] == paired['B1_AUX_SADT']['batch_order_sha256'], variant
        receipt['shared_base_common_step_contract'] = {'status': 'PASS',
            'B1_and_all_six_head_arms_base_step_sha256_bitwise_equal': True,
            'same_batch_order': True, 'B0_excluded_because_no_auxiliary_loss': True,
            'scope': 'Two actual runner-style AMP+GradScaler+head updates only.'}
        receipt['source_validation_metric_contract'] = metric_contract(val, device)
        receipt['status'] = 'PASS'
    except BaseException:
        receipt['status'] = 'FAILED'
        receipt['traceback'] = traceback.format_exc()
        raise
    finally:
        receipt['wall_seconds'] = time.time() - started
        c.jwrite(out, receipt)
        print(json.dumps({'status': receipt['status'], 'receipt': str(out)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
