"""Source-only task-gradient consistency with explicit small-client probes."""
from __future__ import annotations

import itertools
import numpy as np
import torch

from . import common as c
from . import parameter_groups as groups
from .train import objective_gradient


def vectors_for(model, pack, index, fold, client, tag, device):
    _, loss, counts = objective_gradient(model, pack, index, fold, client,
                                         0, c.stable_seed(tag) % 100000, device)
    vectors, receipt = groups.gradient_vectors(model)
    random_vectors, random_receipt = groups.gradient_vectors(model, groups.matched_random_layout(20261113))
    return vectors, receipt, random_vectors, random_receipt, dict(loss=loss, **counts)


def analyze(device='cuda'):
    seal = c.read(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status'] == 'ALL15_FORMAL_SOURCE_SELECTIONS_SEALED'
    outputs = []
    for fold in c.FOLDS:
        pack = c.load_role(fold, 'train')
        clients = c.clients(pack)
        contexts = [('INITIAL', None)]
        for path in sorted((c.PUBLIC / 'fits').glob('*.json')):
            receipt = c.read(path)
            if receipt['fold'] == fold and receipt['arm'] != 'LOCAL':
                contexts.append((receipt['arm'], receipt))
        for arm, receipt in contexts:
            output_path = c.PRIVATE / 'source_diagnostics' / f'{fold}__{arm}.json'
            if output_path.exists():
                outputs.append(c.read(output_path))
                continue
            model, identity = c.build(device)
            if receipt is not None:
                selected = c.PRIVATE / 'fits' / receipt['unit'] / 'selected.pt'
                assert c.sha(selected) == receipt['selected_sha256']
                state = torch.load(selected, map_location='cpu', weights_only=False)
                model.load_state_dict(state['global_model'], strict=True)
            gradients, consistency, supports = {}, {}, {}
            for client, indices in clients.items():
                rng = np.random.default_rng(c.stable_seed('diagnostics', fold, client))
                sample1 = indices[rng.integers(0, len(indices), c.BATCH)]
                sample2 = indices[rng.integers(0, len(indices), c.BATCH)]
                first = vectors_for(model, pack, sample1, fold, client, 'probe1', device)
                second = vectors_for(model, pack, sample2, fold, client, 'probe2', device)
                gradients[client] = first
                consistency[client] = dict(
                    independent_batch_cosines=groups.group_cosines(first[0], second[0], first[1], second[1]),
                    different_dropout_seed=True, unique_train_batteries=len(indices))
                supports[client] = dict(first=first[4], second=second[4])
                if len(indices) <= 8:
                    complete = vectors_for(model, pack, indices, fold, client, 'small_complete', device)
                    leave_one = []
                    for held in range(len(indices)):
                        remain = np.delete(indices, held)
                        if not len(remain):
                            continue
                        probe = vectors_for(model, pack, remain, fold, client, 'small_loo', device)
                        leave_one.append(groups.group_cosines(complete[0], probe[0], complete[1], probe[1]))
                    consistency[client]['leave_one_battery_out_cosines'] = leave_one
                    consistency[client]['small_client_limit'] = 'finite_existing_batteries_only_no_population_uncertainty_claim'
            pairs = []
            for first_name, second_name in itertools.combinations(sorted(clients), 2):
                first, second = gradients[first_name], gradients[second_name]
                pairs.append(dict(first=first_name, second=second_name,
                                  semantic=groups.group_cosines(first[0], second[0], first[1], second[1]),
                                  matched_random=groups.group_cosines(first[2], second[2], first[3], second[3])))
            result = dict(fold=fold, arm=arm, parameter_point='same_global_state_for_all_clients',
                          model_identity=identity, gradients_include_prox_or_control_terms=False,
                          supports=supports, within_client_consistency=consistency, cross_client_pairs=pairs,
                          semantic_partition_is_not_R_N_exclusive=True, optimizer_updates=0,
                          target_data_reads=0, random_partition_seed=20261113)
            c.write(output_path, result)
            outputs.append(result)
            del model
    summary = []
    for result in outputs:
        for group in groups.GROUPS:
            values = [row['semantic'][group]['cosine'] for row in result['cross_client_pairs']]
            finite = [value for value in values if value is not None]
            random = [row['matched_random'][group]['cosine'] for row in result['cross_client_pairs']]
            random = [value for value in random if value is not None]
            within = [row['independent_batch_cosines'][group]['cosine']
                      for row in result['within_client_consistency'].values()]
            within = [value for value in within if value is not None]
            summary.append(dict(fold=result['fold'], arm=result['arm'], group=group,
                                pairs=len(finite), mean_cosine=float(np.mean(finite)) if finite else None,
                                negative_pairs=sum(value < 0 for value in finite),
                                matched_random_mean_cosine=float(np.mean(random)) if random else None,
                                mean_within_client_batch_cosine=float(np.mean(within)) if within else None))
    c.write(c.PUBLIC / 'SOURCE_GRADIENT_DIAGNOSTICS.json', dict(status='COMPLETE_SOURCE_ONLY_DIAGNOSTICS',
            summary=summary, contexts=len(outputs), target_data_reads=0, optimizer_updates=0))
    c.write(c.PUBLIC / 'SOURCE_ANALYSES_SEALED.json', dict(status='SOURCE_ANALYSES_COMPLETE_BEFORE_TARGET',
            source_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
            diagnostic_sha256=c.sha(c.PUBLIC / 'SOURCE_GRADIENT_DIAGNOSTICS.json')))


if __name__ == '__main__':
    c.math_flags()
    analyze()
