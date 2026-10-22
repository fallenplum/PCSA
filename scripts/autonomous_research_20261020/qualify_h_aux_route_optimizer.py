"""One-use, eight-step synthetic engineering qualification; never real data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from src.models.c_raw_information_baselines.model import build_model
from src.models.h_aux_route_audit.model import HAuxRouteAudit, route_gradients
from scripts.autonomous_research_20261020 import reference_transfer_common as old
from scripts.autonomous_research_20261020.reference_transfer_safe_io import SafeIO

NAME = 'h_aux_route_audit_v1'
PRIVATE = ROOT / '.cache/autonomous_research_20261020' / NAME
PUBLIC = ROOT / 'results/autonomous_research_20261020' / NAME
REPORT = ROOT / 'report/autonomous_research_20261020' / NAME


def fixture(seed):
    generator = torch.Generator().manual_seed(seed + 20001)
    h, aux = torch.randn(3, 100, generator=generator), torch.randn(3, 300, generator=generator)
    anchor = torch.tensor([-.2, .1, .7], dtype=torch.float32)
    target = torch.randn(3, 128, generator=generator)
    valid = torch.rand(3, 128, generator=generator) > .2
    target[~valid] = float('nan')
    return h, aux, anchor, target, valid


def mse(prediction, target, valid):
    difference = prediction.masked_fill(~valid, 0) - target.masked_fill(~valid, 0)
    return difference.square().sum() / valid.sum()


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def qualify():
    torch.set_num_threads(1)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    io = SafeIO(PRIVATE, PUBLIC, clean=old.old.clean)
    claim = PRIVATE / 'SYNTHETIC_QUALIFICATION_CLAIM.json'
    # Exclusive claim persists after failure. No automatic rerun spends budget.
    with claim.open('x', encoding='utf-8') as stream:
        json.dump({'maximum_optimizer_step_calls': 8, 'real_source_debug_steps': 0}, stream)
    ledger = {'optimizer_step_attempts': 0, 'optimizer_step_calls_completed': 0,
              'maximum_optimizer_step_calls': 8, 'formal_fits': 0, 'real_array_reads': 0,
              'real_source_debug_steps': 0, 'events': [], 'status': 'RUNNING'}

    def save():
        io.jwrite(PRIVATE / 'SYNTHETIC_QUALIFICATION_LEDGER.json', ledger)

    def step(optimizer, name):
        if ledger['optimizer_step_attempts'] >= 8:
            raise RuntimeError('SYNTHETIC_OPTIMIZER_BUDGET_EXHAUSTED')
        ledger['optimizer_step_attempts'] += 1
        ledger['events'].append({'call': ledger['optimizer_step_attempts'], 'name': name, 'status': 'BEFORE_STEP'})
        save()
        optimizer.step()
        ledger['optimizer_step_calls_completed'] += 1
        ledger['events'][-1]['status'] = 'COMPLETE'
        save()

    try:
        model, reference = HAuxRouteAudit(42), build_model(100, 42)
        base_opt = torch.optim.AdamW(model.base_parameters(), lr=3e-4, weight_decay=1e-4)
        aux_opt = torch.optim.AdamW(model.auxiliary_parameters(), lr=3e-4, weight_decay=1e-4)
        reference_opt = torch.optim.AdamW(reference.parameters(), lr=3e-4, weight_decay=1e-4)
        h, aux, anchor, target, valid = fixture(42)
        isolated_checks = []
        for update in (1, 2):
            base_opt.zero_grad(set_to_none=True)
            aux_opt.zero_grad(set_to_none=True)
            reference_opt.zero_grad(set_to_none=True)
            routed = route_gradients(model, model(h, aux, anchor), target, valid, 'ISOLATED')
            mse(reference(h, anchor), target, valid).backward()
            if not all(torch.equal(a.grad, b.grad) for a, b in zip(model.base_parameters(), reference.parameters())):
                raise RuntimeError('SYNTHETIC_ISOLATED_BASE_GRADIENT_CHANGED')
            if update == 2 and not all(p.grad is not None and torch.count_nonzero(p.grad) for p in model.auxiliary_parameters()):
                raise RuntimeError('AUXILIARY_UPSTREAM_GRADIENT_DID_NOT_OPEN_AFTER_FIRST_UPDATE')
            for parameters in (model.base_parameters(), model.auxiliary_parameters(), tuple(reference.parameters())):
                torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            step(base_opt, f'ISOLATED_base_{update}')
            step(aux_opt, f'ISOLATED_aux_{update}')
            step(reference_opt, f'original_H_synthetic_reference_{update}')
            if not exact(model.base.state_dict(), reference.state_dict()) or not exact(base_opt.state_dict(), reference_opt.state_dict()):
                raise RuntimeError('SYNTHETIC_ISOLATED_BASE_OR_OPTIMIZER_DIVERGED')
            isolated_checks.append({'paired_update': update, 'base_weights_exact': True,
                                    'base_optimizer_exact': True, 'supported_queries': routed['count']})
        joint = HAuxRouteAudit(3407)
        # Nonzero synthetic intervention makes the two base gradients distinct.
        # This is not a learned initialization or a formal model checkpoint.
        with torch.no_grad():
            joint.out.weight.copy_(torch.linspace(-.02, .03, 128 * 128).reshape(128, 128))
            joint.out.bias.copy_(torch.linspace(-.01, .01, 128))
        h, aux, anchor, target, valid = fixture(3407)
        outputs = joint(h, aux, anchor)
        lh, lf = mse(outputs['base'], target, valid), mse(outputs['fused'], target, valid)
        expected_b = torch.autograd.grad(.5 * lh + .5 * lf, joint.base_parameters(), retain_graph=True)
        expected_a = torch.autograd.grad(lf, joint.auxiliary_parameters())
        route_gradients(joint, joint(h, aux, anchor), target, valid, 'JOINT')
        if not all(torch.equal(p.grad, g) for p, g in zip(joint.base_parameters(), expected_b)):
            raise RuntimeError('JOINT_BASE_OBJECTIVE_CHANGED')
        if not all(torch.equal(p.grad, g) for p, g in zip(joint.auxiliary_parameters(), expected_a)):
            raise RuntimeError('JOINT_AUXILIARY_OBJECTIVE_CHANGED')
        jb = torch.optim.AdamW(joint.base_parameters(), lr=3e-4, weight_decay=1e-4)
        ja = torch.optim.AdamW(joint.auxiliary_parameters(), lr=3e-4, weight_decay=1e-4)
        torch.nn.utils.clip_grad_norm_(joint.base_parameters(), 1., error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(joint.auxiliary_parameters(), 1., error_if_nonfinite=True)
        step(jb, 'JOINT_base_1')
        step(ja, 'JOINT_aux_1')
        if ledger['optimizer_step_calls_completed'] != 8:
            raise RuntimeError('EXPECTED_EXACT_EIGHT_SYNTHETIC_OPTIMIZER_CALLS')
        ledger['status'] = 'PASS'
        save()
        result = {'status': 'PASS_EIGHT_STEP_SYNTHETIC_QUALIFICATION',
                  'optimizer_step_attempts': 8, 'optimizer_step_calls_completed': 8,
                  'isolated_base_and_optimizer_checks': isolated_checks,
                  'auxiliary_upstream_gradients_open_after_first_update': True,
                  'joint_base_half_LH_half_LF_aux_full_LF': True,
                  'synthetic_weights_retained_or_reused': False, 'new_formal_fits': 0,
                  'real_source_debug_steps': 0, 'real_array_reads': 0,
                  'code_sha256': {str(path.relative_to(ROOT)).replace('\\', '/'): old.sha(path) for path in
                    (Path(__file__), ROOT / 'src/models/h_aux_route_audit/model.py', ROOT / 'src/models/c_raw_information_baselines/model.py')},
                  'ledger_sha256': old.sha(PRIVATE / 'SYNTHETIC_QUALIFICATION_LEDGER.json')}
        REPORT.mkdir(parents=True, exist_ok=True)
        io.jwrite(PUBLIC / 'SYNTHETIC_OPTIMIZER_QUALIFICATION.json', result)
        io.write_receipt(PRIVATE / 'SYNTHETIC_IO_RECEIPT.json')
        return result
    except BaseException as error:
        ledger.update(status='FAILED_NO_AUTOMATIC_RERUN', error_type=type(error).__name__)
        save()
        io.write_receipt(PRIVATE / 'SYNTHETIC_IO_RECEIPT.json')
        raise


if __name__ == '__main__':
    result = qualify()
    print(json.dumps({key: result[key] for key in ('status', 'optimizer_step_calls_completed', 'new_formal_fits')}))
