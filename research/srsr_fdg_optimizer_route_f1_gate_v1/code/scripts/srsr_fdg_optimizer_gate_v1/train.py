"""Matched client objectives, fixed sample visits, and proxy-selected refits."""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
import numpy as np
import torch

from . import common as c
from .data import load_context
from .optimizers import server_fedadam, server_fedavg
from scripts.mamba_flow_fair_confirmation.train import batch_losses
from scripts.signal_only_4lodo_epo import metrics


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def parameter_zeros(model):
    return {name: torch.zeros_like(value, device='cpu') for name, value in model.named_parameters()}


def batch_indices(indices, seed, fold, context, client, round_index, local_step, tag='training'):
    rng = np.random.default_rng(c.stable_seed(seed, fold, context, client, round_index, local_step, tag))
    return indices[rng.integers(0, len(indices), size=c.BATCH)]


def objective_gradient(model, pack, index, seed, fold, context, client, round_index,
                       local_step, device, *, training=True, auxiliary_cutoff=None):
    model.train(training)
    model.zero_grad(set_to_none=True)
    dropout_seed = c.stable_seed(seed, fold, context, client, round_index, local_step, 'dropout')
    torch.manual_seed(dropout_seed)
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(dropout_seed)
    cutoff = auxiliary_cutoff if auxiliary_cutoff is not None else (40, 60, 80)[
        (round_index * c.LOCAL_STEPS + local_step) % 3]
    qi = c.QUERY - 1
    denominators = (int(pack['loss_mask'][index][:, qi].sum()),
                    int((pack['anchor_capacity_state'][index] == 1).sum()),
                    int((pack['capacity_state'][index, cutoff - 1] == 1).sum()))
    loss_value = 0.
    for start in range(0, len(index), c.MICROBATCH):
        ix = index[start:start + c.MICROBATCH]
        data = c.inputs(pack, ix, device)
        target = torch.as_tensor(pack['target_encoded'][ix][:, qi], device=device)
        mask = torch.as_tensor(pack['loss_mask'][ix][:, qi], device=device)
        anchor = torch.as_tensor(pack['anchor_label_encoded'][ix], device=device)
        anchor_mask = torch.as_tensor(pack['anchor_capacity_state'][ix] == 1, device=device)
        auxiliary_anchor = torch.as_tensor(pack['target_encoded'][ix, cutoff - 1], device=device)
        auxiliary_mask = torch.as_tensor(pack['capacity_state'][ix, cutoff - 1] == 1, device=device)
        main, _, _ = batch_losses(model(**data), target, mask, anchor, anchor_mask,
                                  denominators[0], denominators[1])
        auxiliary, _, _ = batch_losses(model(**data, cutoff=cutoff), target, mask,
                                       auxiliary_anchor, auxiliary_mask, denominators[0], denominators[2])
        loss = main + .25 * auxiliary
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('NONFINITE_SOURCE_BOTH_LOSS')
        loss.backward()
        loss_value += float(loss.detach())
    gradient = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
            raise FloatingPointError('INVALID_SOURCE_GRADIENT_' + name)
        gradient[name] = parameter.grad.detach().clone()
    counts = dict(sample_presentations=len(index), main_query_labels=denominators[0],
                  main_anchor_labels=denominators[1], auxiliary_query_labels=denominators[0],
                  auxiliary_anchor_labels=denominators[2], auxiliary_cutoff=cutoff)
    return gradient, loss_value, counts


@torch.no_grad()
def apply_sgd(model, gradient, lr):
    for name, parameter in model.named_parameters():
        parameter.add_(gradient[name], alpha=-lr)
        if not bool(torch.isfinite(parameter).all()):
            raise FloatingPointError('NONFINITE_SGD_PARAMETER_' + name)


@torch.no_grad()
def predict(model, pack, device):
    model.eval()
    queries, anchors = [], []
    for start in range(0, len(pack['ids']), c.MICROBATCH):
        output = model(**c.inputs(pack, slice(start, start + c.MICROBATCH), device))
        queries.append(output['queries'].cpu().numpy())
        anchors.append(output['anchor'].cpu().numpy())
    result, anchor = np.concatenate(queries), np.concatenate(anchors)
    if not np.isfinite(result).all() or not np.isfinite(anchor).all():
        raise FloatingPointError('NONFINITE_PREDICTION')
    return result, anchor


def score_predictions(queries, pack):
    return metrics.score(metrics.dense_from_queries(queries), pack['target_encoded'],
                         pack['score_mask'], pack['domains'], pack['ids'])


def domain_scores(queries, pack):
    result = {}
    for domain, index in c.clients(pack).items():
        subset = {key: value[index] for key, value in pack.items()
                  if isinstance(value, np.ndarray) and value.ndim and len(value) == len(pack['ids'])}
        result[domain] = score_predictions(queries[index], subset)[0]
    return result


def fit(row, device='cuda'):
    lock_sha = c.verify_lock()
    unit = c.unit_name(row)
    directory = c.PRIVATE / 'fits' / unit
    receipt_path = c.fit_path(row)
    if receipt_path.exists():
        receipt = c.read(receipt_path)
        assert receipt['lock_sha256'] == lock_sha
        assert all(receipt[key] == value for key, value in row.items())
        assert c.sha(directory / 'selected.pt') == receipt['selected_sha256']
        return receipt
    directory.mkdir(parents=True, exist_ok=True)
    context = 'full' if row['phase'] == 'formal' else 'proxy'
    train = load_context(row['fold'], context, 'train')
    val = load_context(row['fold'], context, 'val')
    client_indices = c.clients(train)
    assert len(client_indices) == (9 if context == 'full' else 5)
    weights = {name: len(index) / len(train['ids']) for name, index in client_indices.items()}
    model, identity = c.build(row['architecture'], row['seed'], device)
    arm, lr = row['arm'], row['lr']
    adam = None
    if arm.startswith('CENT_ADAM'):
        adam = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .999), eps=1e-8,
                                 weight_decay=0.)
    last_path = directory / 'last.pt'
    if last_path.exists():
        state = torch.load(last_path, map_location='cpu', weights_only=False)
        assert state['lock_sha256'] == lock_sha and state['row'] == row
        if adam is not None:
            adam.load_state_dict(state['adam_optimizer'])
    else:
        state = dict(row=row, lock_sha256=lock_sha, global_model_identity=identity,
                     global_model=cpu_state(model), round=0, step=0, client=0, active=None,
                     server_optimizer=None, adam_optimizer=None,
                     global_control=parameter_zeros(model),
                     client_controls={client: parameter_zeros(model) for client in client_indices},
                     weighted_delta=parameter_zeros(model), gradient_equivalents=0,
                     optimizer_updates=0, server_updates=0, sample_presentations=0,
                     labels={key: 0 for key in ('main_query_labels', 'main_anchor_labels',
                                               'auxiliary_query_labels', 'auxiliary_anchor_labels')},
                     history=[], best_score=None, best_round=None, elapsed_seconds=0.,
                     seen_validation_best_score=None, seen_validation_best_round=None,
                     communication=dict(model_download_bytes=0, model_upload_bytes=0,
                                        control_download_bytes=0, control_upload_bytes=0),
                     server_diagnostics=[])
    clients = sorted(client_indices)
    parameter_names = set(dict(model.named_parameters()))
    payload_bytes = sum(value.numel() * value.element_size() for value in model.parameters())
    snapshot_time = time.perf_counter()

    def snapshot():
        nonlocal snapshot_time
        state['elapsed_seconds'] += time.perf_counter() - snapshot_time
        state['adam_optimizer'] = adam.state_dict() if adam is not None else None
        c.atomic_torch(last_path, state)
        snapshot_time = time.perf_counter()

    def count(ledger):
        state['gradient_equivalents'] += 1
        state['sample_presentations'] += ledger['sample_presentations']
        for key in state['labels']:
            state['labels'][key] += ledger[key]

    while state['round'] < c.ROUNDS:
        round_index = state['round']
        if arm.startswith('CENT_'):
            model.load_state_dict(state['global_model'], strict=True)
            while state['step'] < c.LOCAL_STEPS:
                step = state['step']
                aggregate = {name: torch.zeros_like(value) for name, value in model.named_parameters()}
                for client in clients:
                    batch = batch_indices(client_indices[client], row['seed'], row['fold'], context,
                                          client, round_index, step)
                    gradient, _, ledger = objective_gradient(model, train, batch, row['seed'], row['fold'],
                                                             context, client, round_index, step, device)
                    for name in aggregate:
                        aggregate[name].add_(gradient[name], alpha=weights[client])
                    count(ledger)
                if adam is None:
                    apply_sgd(model, aggregate, lr)
                else:
                    adam.zero_grad(set_to_none=True)
                    for name, parameter in model.named_parameters():
                        parameter.grad = aggregate[name]
                    adam.step()
                    assert all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())
                state['optimizer_updates'] += 1
                state['step'] += 1
                state['global_model'] = cpu_state(model)
                snapshot()
        else:
            while state['client'] < len(clients):
                client = clients[state['client']]
                if state['active'] is None:
                    state['active'] = {name: value.clone() for name, value in state['global_model'].items()}
                    state['communication']['model_download_bytes'] += payload_bytes
                    if arm == 'SCAFFOLD':
                        state['communication']['control_download_bytes'] += payload_bytes
                model.load_state_dict(state['active'], strict=True)
                while state['step'] < c.LOCAL_STEPS:
                    step = state['step']
                    batch = batch_indices(client_indices[client], row['seed'], row['fold'], context,
                                          client, round_index, step)
                    gradient, _, ledger = objective_gradient(model, train, batch, row['seed'], row['fold'],
                                                             context, client, round_index, step, device)
                    for name, parameter in model.named_parameters():
                        if arm == 'FEDPROX':
                            gradient[name].add_(parameter.detach() - state['global_model'][name].to(device),
                                                alpha=row['mu'])
                        elif arm == 'SCAFFOLD':
                            gradient[name].sub_(state['client_controls'][client][name].to(device))
                            gradient[name].add_(state['global_control'][name].to(device))
                    apply_sgd(model, gradient, lr)
                    count(ledger)
                    state['optimizer_updates'] += 1
                    state['step'] += 1
                    state['active'] = cpu_state(model)
                    snapshot()
                for name in parameter_names:
                    delta = state['active'][name] - state['global_model'][name]
                    state['weighted_delta'][name].add_(delta, alpha=weights[client])
                    if arm == 'SCAFFOLD':
                        state['client_controls'][client][name] = (state['client_controls'][client][name]
                            - state['global_control'][name] - delta / (c.LOCAL_STEPS * lr))
                state['communication']['model_upload_bytes'] += payload_bytes
                if arm == 'SCAFFOLD':
                    state['communication']['control_upload_bytes'] += payload_bytes
                state['client'] += 1
                state['step'], state['active'] = 0, None
                snapshot()
            if arm == 'FEDADAM':
                state['global_model'], state['server_optimizer'], ledger = server_fedadam(
                    state['global_model'], state['weighted_delta'], state['server_optimizer'],
                    server_lr=row['server_lr'])
                state['server_diagnostics'].append(dict(round=round_index + 1, **ledger))
            else:
                state['global_model'] = server_fedavg(state['global_model'], state['weighted_delta'])
            for name in parameter_names:
                state['weighted_delta'][name].zero_()
                if arm == 'SCAFFOLD':
                    state['global_control'][name] = sum(
                        (weights[client] * state['client_controls'][client][name] for client in clients),
                        torch.zeros_like(state['global_control'][name]))
            state['server_updates'] += 1
        state['round'] += 1
        state['step'], state['client'] = 0, 0
        state['active'] = None
        model.load_state_dict(state['global_model'], strict=True)
        queries, anchors = predict(model, val, device)
        scores, cells = score_predictions(queries, val)
        per_domain = domain_scores(queries, val)
        score = (sum(per_domain[name]['full']['MAPE'] for name in c.HOLDOUT) / len(c.HOLDOUT)
                 if context == 'proxy' else scores['full']['point_MAPE'])
        assert math.isfinite(score)
        if context == 'proxy':
            selected = state['best_score'] is None or score < state['best_score'] - 1e-12
        else:
            selected = state['round'] == row['selected_round']
        if selected:
            state['best_score'], state['best_round'] = score, state['round']
            c.atomic_torch(directory / 'selected.pt', dict(lock_sha256=lock_sha, unit=unit,
                           row=row, round=state['round'], global_model=state['global_model']))
            c.save_arrays(directory / 'validation.npz', queries=queries, anchors=anchors,
                          ids=val['ids'], domains=val['domains'], target_encoded=val['target_encoded'],
                          score_mask=val['score_mask'])
            c.write(directory / 'validation_scores.json', dict(metrics=scores, cells=cells,
                                                              domain_metrics=per_domain))
        if context == 'full' and (state['seen_validation_best_score'] is None
                                 or score < state['seen_validation_best_score'] - 1e-12):
            state['seen_validation_best_score'] = score
            state['seen_validation_best_round'] = state['round']
            c.atomic_torch(directory / 'seen_validation_selected.pt', dict(
                lock_sha256=lock_sha, unit=unit, row=row, round=state['round'],
                global_model=state['global_model'], selection_track='seen_source_validation_secondary'))
            c.save_arrays(directory / 'seen_validation_selected.npz', queries=queries, anchors=anchors,
                          ids=val['ids'], domains=val['domains'], target_encoded=val['target_encoded'],
                          score_mask=val['score_mask'])
        state['history'].append(dict(round=state['round'], validation_MAPE=score, selected=selected,
                                     domain_MAPE={name: value['full']['MAPE'] for name, value in per_domain.items()},
                                     best_round=state['best_round'], optimizer_updates=state['optimizer_updates'],
                                     gradient_equivalents=state['gradient_equivalents']))
        snapshot()
        c.write(directory / 'history.json', state['history'])
        print(json.dumps(dict(unit=unit, round=state['round'], source_score=score,
                              gradient_equivalents=state['gradient_equivalents'])), flush=True)
    assert state['gradient_equivalents'] == c.ROUNDS * c.LOCAL_STEPS * len(clients)
    receipt = dict(status='COMPLETE', unit=unit, **row, training_context=context,
                   rounds=c.ROUNDS, gradient_equivalents=state['gradient_equivalents'],
                   optimizer_updates=state['optimizer_updates'], server_updates=state['server_updates'],
                   sample_presentations=state['sample_presentations'], label_presentations=state['labels'],
                   training_seconds=state['elapsed_seconds'], best_round=state['best_round'],
                   selected_source_score=state['best_score'], selected_sha256=c.sha(directory / 'selected.pt'),
                   validation_archive_sha256=c.sha(directory / 'validation.npz'),
                   history_sha256=c.sha(directory / 'history.json'), lock_sha256=lock_sha,
                   client_training_batteries={name: len(ix) for name, ix in client_indices.items()},
                   client_weights=weights, communication=state['communication'],
                   communication_accounting='logical_FP32_parameter_payload_bytes_no_transport_overhead',
                   target_labels_read=0, source_selection=('joint_four_unseen_source_domain_equal_MAPE'
                     if context == 'proxy' else 'round_from_source_proxy_only_same_client_val_logged'),
                   model_identity=identity, environment=dict(python=platform.python_version(),
                     torch=torch.__version__, gpu=torch.cuda.get_device_name() if str(device).startswith('cuda') else 'cpu'),
                   max_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None)
    if context == 'full':
        receipt['secondary_seen_validation_selection'] = dict(
            round=state['seen_validation_best_round'], score=state['seen_validation_best_score'],
            selected_sha256=c.sha(directory / 'seen_validation_selected.pt'),
            validation_archive_sha256=c.sha(directory / 'seen_validation_selected.npz'),
            rule='K100_source_native_point_weighted_MAPE_no_update0', target_used_for_selection=False)
    c.write(receipt_path, receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--row-json', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    c.math_flags()
    fit(json.loads(args.row_json), args.device)
