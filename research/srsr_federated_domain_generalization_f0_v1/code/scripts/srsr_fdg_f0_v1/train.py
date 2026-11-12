"""Paired-data SGD controls with equal client-batch gradient budgets."""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import time
from pathlib import Path
import numpy as np
import torch

from . import common as c
from . import parameter_groups as groups
from scripts.mamba_flow_fair_confirmation.train import batch_losses
from scripts.signal_only_4lodo_epo import metrics


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def named_cpu_parameters(model):
    return {name: value.detach().cpu().clone() for name, value in model.named_parameters()}


def parameter_zeros(model):
    return {name: torch.zeros_like(value, device='cpu') for name, value in model.named_parameters()}


def batch_indices(indices, fold, client, round_index, local_step):
    rng = np.random.default_rng(c.stable_seed(fold, client, round_index, local_step, 'batch'))
    return indices[rng.integers(0, len(indices), size=c.BATCH)]


def objective_gradient(model, pack, index, fold, client, round_index, local_step, device):
    """One local BOTH objective with whole-client-batch legal denominators."""
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(c.stable_seed(fold, client, round_index, local_step, 'dropout'))
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(c.stable_seed(fold, client, round_index, local_step, 'dropout'))
    cutoff = (40, 60, 80)[(round_index * c.LOCAL_STEPS + local_step) % 3]
    qi = c.QUERY - 1
    qmask = pack['loss_mask'][index][:, qi]
    amask = pack['anchor_capacity_state'][index] == 1
    kmask = pack['capacity_state'][index, cutoff - 1] == 1
    denominators = (int(qmask.sum()), int(amask.sum()), int(kmask.sum()))
    total = 0.
    for start in range(0, len(index), c.MICROBATCH):
        ix = index[start:start + c.MICROBATCH]
        data = c.inputs(pack, ix, device)
        target = torch.as_tensor(pack['target_encoded'][ix][:, qi], device=device)
        mask = torch.as_tensor(pack['loss_mask'][ix][:, qi], device=device)
        anchor = torch.as_tensor(pack['anchor_label_encoded'][ix], device=device)
        anchor_mask = torch.as_tensor(pack['anchor_capacity_state'][ix] == 1, device=device)
        extra_anchor = torch.as_tensor(pack['target_encoded'][ix, cutoff - 1], device=device)
        extra_mask = torch.as_tensor(pack['capacity_state'][ix, cutoff - 1] == 1, device=device)
        main, _, _ = batch_losses(model(**data), target, mask, anchor, anchor_mask,
                                  denominators[0], denominators[1])
        auxiliary, _, _ = batch_losses(model(**data, cutoff=cutoff), target, mask,
                                       extra_anchor, extra_mask, denominators[0], denominators[2])
        loss = main + .25 * auxiliary
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('NONFINITE_SOURCE_BOTH_LOSS')
        loss.backward()
        total += float(loss.detach())
    gradient = {}
    for name, value in model.named_parameters():
        if value.grad is None or not bool(torch.isfinite(value.grad).all()):
            raise FloatingPointError('INVALID_SOURCE_GRADIENT_' + name)
        gradient[name] = value.grad.detach().clone()
    counts = dict(sample_presentations=len(index), distinct_batteries=len(set(index.tolist())),
                  main_query_labels=denominators[0], main_anchor_labels=denominators[1],
                  auxiliary_query_labels=denominators[0], auxiliary_anchor_labels=denominators[2],
                  auxiliary_cutoff=cutoff)
    return gradient, total, counts


@torch.no_grad()
def apply_sgd(model, gradient, lr):
    for name, value in model.named_parameters():
        value.add_(gradient[name], alpha=-lr)
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError('NONFINITE_SGD_PARAMETER_' + name)


@torch.no_grad()
def query_predictions(model, pack, device):
    model.eval()
    q, a = [], []
    for start in range(0, len(pack['ids']), c.MICROBATCH):
        output = model(**c.inputs(pack, slice(start, start + c.MICROBATCH), device))
        q.append(output['queries'].cpu().numpy())
        a.append(output['anchor'].cpu().numpy())
    queries, anchors = np.concatenate(q), np.concatenate(a)
    if not np.isfinite(queries).all() or not np.isfinite(anchors).all():
        raise FloatingPointError('NONFINITE_SOURCE_VALIDATION')
    return queries.astype(np.float64), anchors.astype(np.float64)


def predictions(model, pack, device, state, arm, weights):
    if arm != 'LOCAL':
        model.load_state_dict(state['global'], strict=True)
        return query_predictions(model, pack, device)
    queries, anchors, individual = None, None, {}
    for client, alpha in weights.items():
        model.load_state_dict(state['local_models'][client], strict=True)
        q, a = query_predictions(model, pack, device)
        individual[client] = dict(queries=q, anchors=a)
        queries = alpha * q if queries is None else queries + alpha * q
        anchors = alpha * a if anchors is None else anchors + alpha * a
    return queries, anchors


def score_predictions(queries, pack):
    dense = metrics.dense_from_queries(queries)
    return metrics.score(dense, pack['target_encoded'], pack['score_mask'],
                         pack['domains'], pack['ids'])


def update_conflicts(base, endpoints, weights):
    vectors, receipts = {}, {}
    for client, endpoint in endpoints.items():
        vectors[client], receipts[client] = groups.update_vectors(base, endpoint)
    pairwise = []
    names = sorted(endpoints)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            cosines = groups.group_cosines(vectors[first], vectors[second],
                                           receipts[first], receipts[second])
            pairwise.append(dict(first=first, second=second, cosines=cosines))
    return dict(pairwise=pairwise, client_weights=weights, component='actual_local_parameter_delta')


def fit(fold, arm, lr, mu=0., rounds=c.ROUNDS, phase='formal', device='cuda'):
    assert fold in c.FOLDS and arm in c.ARMS and rounds in (2, c.ROUNDS)
    assert phase in ('pilot', 'formal') and (mu == 0. or arm == 'FEDPROX')
    lock_sha = c.verify_lock()
    unit_name = f'{phase}__{arm}__{fold}__seed2024__lr{lr:g}__mu{mu:g}'
    directory = c.PRIVATE / 'fits' / unit_name
    receipt_path = c.PUBLIC / ('pilots' if phase == 'pilot' else 'fits') / (unit_name + '.json')
    if receipt_path.exists():
        receipt = c.read(receipt_path)
        assert receipt['lock_sha256'] == lock_sha
        assert c.sha(directory / 'selected.pt') == receipt['selected_sha256']
        return receipt
    directory.mkdir(parents=True, exist_ok=True)
    train, val = c.load_role(fold, 'train'), c.load_role(fold, 'val')
    client_indices = c.clients(train)
    assert len(client_indices) == 9
    weights = {name: len(ix) / len(train['ids']) for name, ix in client_indices.items()}
    model, identity = c.build(device)
    groups.validate_model(model)
    last_path = directory / 'last.pt'
    if last_path.exists():
        state = torch.load(last_path, map_location='cpu', weights_only=False)
        assert state['lock_sha256'] == lock_sha and state['unit'] == unit_name
    else:
        initial = cpu_state(model)
        state = dict(unit=unit_name, lock_sha256=lock_sha, global_model_identity=identity,
                     round=0, step=0, client=0, active=None,
                     gradient_equivalents=0, optimizer_updates=0, sample_presentations=0,
                     labels={key: 0 for key in ('main_query_labels', 'main_anchor_labels',
                                              'auxiliary_query_labels', 'auxiliary_anchor_labels')},
                     history=[], best_score=None, best_round=None, elapsed_seconds=0.,
                     global_control=parameter_zeros(model),
                     client_controls={client: parameter_zeros(model) for client in client_indices},
                     local_models={client: copy.deepcopy(initial) for client in client_indices}
                                  if arm == 'LOCAL' else {}, endpoint_parameters={},
                     weighted_delta=parameter_zeros(model))
        state['global'] = initial
        c.atomic_torch(last_path, state)
    started = time.perf_counter()
    clients = sorted(client_indices)
    model_parameter_names = list(dict(model.named_parameters()))

    def count(ledger):
        state['gradient_equivalents'] += 1
        state['sample_presentations'] += ledger['sample_presentations']
        for key in state['labels']:
            state['labels'][key] += ledger[key]

    def snapshot():
        state['elapsed_seconds'] += time.perf_counter() - snapshot.last
        c.atomic_torch(last_path, state)
        snapshot.last = time.perf_counter()

    snapshot.last = started
    while state['round'] < rounds:
        round_index = state['round']
        if arm == 'CENTRAL':
            model.load_state_dict(state['global'], strict=True)
            while state['step'] < c.LOCAL_STEPS:
                step = state['step']
                aggregate = {name: torch.zeros_like(value) for name, value in model.named_parameters()}
                for client in clients:
                    batch = batch_indices(client_indices[client], fold, client, round_index, step)
                    gradient, _, ledger = objective_gradient(model, train, batch, fold, client,
                                                              round_index, step, device)
                    for name in aggregate:
                        aggregate[name].add_(gradient[name], alpha=weights[client])
                    count(ledger)
                apply_sgd(model, aggregate, lr)
                state['optimizer_updates'] += 1
                state['step'] += 1
                state['global'] = cpu_state(model)
                snapshot()
        else:
            while state['client'] < len(clients):
                client = clients[state['client']]
                if state['active'] is None:
                    state['active'] = copy.deepcopy(state['local_models'][client]
                                                    if arm == 'LOCAL' else state['global'])
                model.load_state_dict(state['active'], strict=True)
                while state['step'] < c.LOCAL_STEPS:
                    step = state['step']
                    batch = batch_indices(client_indices[client], fold, client, round_index, step)
                    gradient, _, ledger = objective_gradient(model, train, batch, fold, client,
                                                              round_index, step, device)
                    for parameter_name, parameter in model.named_parameters():
                        if arm == 'FEDPROX':
                            gradient[parameter_name].add_(
                                parameter.detach() - state['global'][parameter_name].to(device), alpha=mu)
                        elif arm == 'SCAFFOLD':
                            gradient[parameter_name].sub_(state['client_controls'][client][parameter_name].to(device))
                            gradient[parameter_name].add_(state['global_control'][parameter_name].to(device))
                    apply_sgd(model, gradient, lr)
                    count(ledger)
                    state['optimizer_updates'] += 1
                    state['step'] += 1
                    state['active'] = cpu_state(model)
                    snapshot()
                endpoint = named_cpu_parameters(model)
                state['endpoint_parameters'][client] = endpoint
                if arm == 'LOCAL':
                    state['local_models'][client] = state['active']
                else:
                    for key in model_parameter_names:
                        delta = endpoint[key] - state['global'][key]
                        state['weighted_delta'][key].add_(delta, alpha=weights[client])
                        if arm == 'SCAFFOLD':
                            old = state['client_controls'][client][key]
                            new = old - state['global_control'][key] - delta / (c.LOCAL_STEPS * lr)
                            state['client_controls'][client][key] = new
                state['client'] += 1
                state['step'] = 0
                state['active'] = None
                snapshot()
            if arm != 'LOCAL':
                conflict = update_conflicts({name: state['global'][name] for name in model_parameter_names},
                                            state['endpoint_parameters'], weights)
                c.write(directory / 'update_conflicts' / f'round{round_index + 1:03d}.json', conflict)
                for key in model_parameter_names:
                    state['global'][key].add_(state['weighted_delta'][key])
                    state['weighted_delta'][key].zero_()
                    if arm == 'SCAFFOLD':
                        # Full participation and n-weighted target objective.
                        state['global_control'][key] = sum(
                            (weights[client] * state['client_controls'][client][key] for client in clients),
                            torch.zeros_like(state['global_control'][key]))
        state['round'] += 1
        state['step'], state['client'] = 0, 0
        state['active'], state['endpoint_parameters'] = None, {}
        queries, anchors = predictions(model, val, device, state, arm, weights)
        scores, cells = score_predictions(queries, val)
        score = scores['full']['point_MAPE']
        assert score is not None and math.isfinite(score)
        improved = state['best_score'] is None or score < state['best_score'] - 1e-12
        if improved:
            state['best_score'], state['best_round'] = score, state['round']
            c.atomic_torch(directory / 'selected.pt', dict(
                lock_sha256=lock_sha, unit=unit_name, round=state['round'], arm=arm,
                global_model=state['global'] if arm != 'LOCAL' else None,
                local_models=state['local_models'], client_weights=weights))
            c.save_arrays(directory / 'source_validation.npz', queries=queries, anchors=anchors,
                          ids=val['ids'], domains=val['domains'], target_encoded=val['target_encoded'],
                          score_mask=val['score_mask'])
            c.write(directory / 'source_scores.json', dict(metrics=scores, cells=cells))
        state['history'].append(dict(round=state['round'], source_point_MAPE=score,
                                     selected=improved, best_round=state['best_round'],
                                     gradient_equivalents=state['gradient_equivalents'],
                                     optimizer_updates=state['optimizer_updates']))
        snapshot()
        c.write(directory / 'history.json', state['history'])
        print(json.dumps(dict(unit=unit_name, round=state['round'], score=score,
                              gradient_equivalents=state['gradient_equivalents'])), flush=True)
    assert state['gradient_equivalents'] == rounds * c.LOCAL_STEPS * 9
    receipt = dict(status='COMPLETE', unit=unit_name, phase=phase, fold=fold, arm=arm, seed=c.SEED,
                   learning_rate=lr, proximal_mu=mu, rounds=rounds, local_steps=c.LOCAL_STEPS,
                   gradient_equivalents=state['gradient_equivalents'], optimizer_updates=state['optimizer_updates'],
                   sample_presentations=state['sample_presentations'], label_presentations=state['labels'],
                   training_seconds=state['elapsed_seconds'], best_round=state['best_round'],
                   selected_source_point_MAPE=state['best_score'], selected_sha256=c.sha(directory / 'selected.pt'),
                   source_archive_sha256=c.sha(directory / 'source_validation.npz'),
                   train_archive_sha256=train['archive_sha256'], val_archive_sha256=val['archive_sha256'],
                   lock_sha256=lock_sha, client_training_batteries={key: len(ix) for key, ix in client_indices.items()},
                   client_weights=weights, target_labels_read=0, model_identity=identity,
                   optimizer='plain_SGD_no_momentum_no_weight_decay_no_gradient_clipping',
                   environment=dict(python=platform.python_version(), torch=torch.__version__,
                                    gpu=torch.cuda.get_device_name() if str(device).startswith('cuda') else 'cpu'),
                   max_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None)
    c.write(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', choices=c.FOLDS, required=True)
    parser.add_argument('--arm', choices=c.ARMS, required=True)
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--mu', type=float, default=0.)
    parser.add_argument('--phase', choices=('pilot', 'formal'), default='formal')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    c.math_flags()
    fit(args.fold, args.arm, args.lr, args.mu, 2 if args.phase == 'pilot' else c.ROUNDS,
        args.phase, args.device)


if __name__ == '__main__':
    main()
