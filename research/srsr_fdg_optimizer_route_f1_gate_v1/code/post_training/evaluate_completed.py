"""Evaluate both fixed source-selected tracks after the complete source seal.

This is a separately registered post-lock tool. It never updates a model and
never selects a model, track, hyperparameter, or reporting cohort on targets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import io
import math
from pathlib import Path
import re
import sys
import time
import traceback
import numpy as np


FOLDS = ('UL_PUR', 'RWTH', 'ISU_ILCC')
SEEDS = (2024, 3407)
CELLS = (('CENT_SGD', 'SR-111'), ('CENT_ADAM0', 'SR-111'),
         ('FEDAVG', 'SR-111'), ('FEDADAM', 'SR-111'),
         ('CENT_SGD', 'SR-000'), ('FEDAVG', 'SR-000'))
TRACKS = ('proxy_round_primary', 'seen_validation_secondary')
WINDOWS = ('full', 'near', 'mid', 'far800', 'far1000', 'tail')
RISKS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
BOOTSTRAPS = 10000
BOOTSTRAP_SEED = 20261113
COMPARISONS = {
    'optimizer_gain': {('CENT_SGD', 'SR-111'): 1., ('CENT_ADAM0', 'SR-111'): -1.},
    'federation_cost': {('FEDAVG', 'SR-111'): 1., ('CENT_SGD', 'SR-111'): -1.},
    'adaptive_gain': {('FEDAVG', 'SR-111'): 1., ('FEDADAM', 'SR-111'): -1.},
    'routing_interaction': {('FEDAVG', 'SR-000'): 1., ('CENT_SGD', 'SR-000'): -1.,
                            ('FEDAVG', 'SR-111'): -1., ('CENT_SGD', 'SR-111'): 1.}}
PAIRS = dict(COMPARISONS)
PAIRS.update(central_routing_gain={('CENT_SGD', 'SR-000'): 1., ('CENT_SGD', 'SR-111'): -1.},
             federated_routing_gain={('FEDAVG', 'SR-000'): 1., ('FEDAVG', 'SR-111'): -1.})
HISTORICAL_SHA = 'ab18240b8028fcc2e7f1149c69c443bc7e299f140ae4cf5ebf3b64bba210561a'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def scalar_mean(values):
    return float(np.mean(values)) if len(values) else None


def same_array(first, second):
    first, second = np.asarray(first), np.asarray(second)
    return np.array_equal(first, second, equal_nan=first.dtype.kind in 'fc')


def safe_unit(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.+\-]+', value), 'SAFE_SOURCE_UNIT_REQUIRED')
    return value


def write_csv(c, path, rows):
    if not rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('', encoding='utf-8')
        return
    fields = list(rows[0])
    require(all(set(row) == set(fields) for row in rows), 'AGGREGATE_CSV_SCHEMA_CHANGED')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.incoming')
    temporary.write_text(stream.getvalue(), encoding='utf-8')
    temporary.replace(path)


def verify_readiness(c):
    lock_sha = c.verify_lock()
    seal = c.verify_source_seal()
    choice_path = c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json'
    choices = c.read(choice_path)
    require(choices['target_used_for_selection'] is False and choices['lock_sha256'] == lock_sha,
            'SOURCE_ONLY_FORMAL_CHOICES_REQUIRED')
    pairs = {safe_unit(row['formal']): safe_unit(row['proxy']) for row in choices['source_pairs']}
    require(len(pairs) == len(choices['source_pairs']) == 36, 'EXACT_36_FORMAL_PROXY_PAIRS_REQUIRED')
    require(set(pairs) == set(choices['formal_units']) == set(seal['formal_receipts']),
            'CHOICES_AND_COMPLETE_SOURCE_SEAL_DISAGREE')
    expected = {(fold, seed, arm, architecture) for fold in FOLDS for seed in SEEDS
                for arm, architecture in CELLS}
    receipts, observed = [], set()
    for unit, proxy_unit in sorted(pairs.items()):
        path = c.PUBLIC / 'fits' / (unit + '.json')
        require(c.sha(path) == choices['formal_units'][unit] == seal['formal_receipts'][unit],
                'FORMAL_SOURCE_RECEIPT_SHA_CHANGED')
        receipt = c.read(path)
        identity = (receipt['fold'], int(receipt['seed']), receipt['arm'], receipt['architecture'])
        require(identity in expected and identity not in observed and receipt['unit'] == unit
                and receipt['phase'] == 'formal' and receipt['status'] == 'COMPLETE'
                and receipt['lock_sha256'] == lock_sha and receipt['target_labels_read'] == 0,
                'REGISTERED_COMPLETE_FORMAL_MODEL_REQUIRED')
        require(receipt['source_proxy_unit'] == proxy_unit, 'FORMAL_PROXY_BINDING_CHANGED')
        proxy_path = c.PUBLIC / 'proxies' / (proxy_unit + '.json')
        require(c.sha(proxy_path) == receipt['source_proxy_receipt_sha256'], 'PROXY_SELECTION_RECEIPT_CHANGED')
        proxy = c.read(proxy_path)
        require(proxy['best_round'] == receipt['selected_round'] == receipt['best_round']
                and 1 <= receipt['best_round'] <= c.ROUNDS, 'SOURCE_PROXY_ROUND_TRANSFER_CHANGED')
        secondary = receipt['secondary_seen_validation_selection']
        require(secondary['target_used_for_selection'] is False and 1 <= secondary['round'] <= c.ROUNDS,
                'FIXED_SECONDARY_SOURCE_SELECTION_REQUIRED')
        directory = c.PRIVATE / 'fits' / unit
        for name, digest in (('selected.pt', receipt['selected_sha256']),
                             ('validation.npz', receipt['validation_archive_sha256']),
                             ('seen_validation_selected.pt', secondary['selected_sha256']),
                             ('seen_validation_selected.npz', secondary['validation_archive_sha256'])):
            require(c.sha(directory / name) == digest, 'SELECTED_SOURCE_ARTIFACT_CHANGED_' + name)
        observed.add(identity)
        receipts.append(receipt)
    require(observed == expected, 'COMPLETE_SIX_CELL_THREE_FOLD_TWO_SEED_MATRIX_REQUIRED')
    return receipts, dict(lock_sha256=lock_sha, source_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
                         source_choices_sha256=c.sha(choice_path))


def verify_registration(c, registration, source_proof):
    spec = c.read(registration)
    require(spec['analysis_code_sha256'] == c.sha(Path(__file__))
            and spec['source_seal_sha256'] == source_proof['source_seal_sha256']
            and tuple(spec['tracks']) == TRACKS and spec['target_used_for_selection'] is False
            and spec['bootstrap_replicates'] == BOOTSTRAPS and spec['bootstrap_seed'] == BOOTSTRAP_SEED,
            'PRE_TARGET_POST_LOCK_EVALUATION_REGISTRATION_REQUIRED')
    return c.sha(registration)


def checkpoint_details(receipt, track):
    if track == TRACKS[0]:
        return 'selected.pt', receipt['selected_sha256'], receipt['best_round'], 'validation.npz', receipt['validation_archive_sha256']
    secondary = receipt['secondary_seen_validation_selection']
    return ('seen_validation_selected.pt', secondary['selected_sha256'], secondary['round'],
            'seen_validation_selected.npz', secondary['validation_archive_sha256'])


def load_selected(c, receipt, track, torch):
    filename, digest, round_index, _, _ = checkpoint_details(receipt, track)
    path = c.PRIVATE / 'fits' / receipt['unit'] / filename
    require(c.sha(path) == digest, 'SELECTED_CHECKPOINT_CHANGED')
    selected = torch.load(path, map_location='cpu', weights_only=False)
    require(selected['lock_sha256'] == receipt['lock_sha256'] and selected['unit'] == receipt['unit']
            and selected['round'] == round_index and c.unit_name(selected['row']) == receipt['unit']
            and all(receipt[name] == value for name, value in selected['row'].items()),
            'SELECTED_CHECKPOINT_IDENTITY_CHANGED')
    if track == TRACKS[1]:
        require(selected['selection_track'] == 'seen_source_validation_secondary', 'SECONDARY_TRACK_CHANGED')
    return selected


def checked_scores(train, independent, queries, pack):
    original, original_cells = train.score_predictions(queries, pack)
    replay, cells = independent.independent_score(queries, pack)
    difference = max(independent._crosscheck(replay, original), independent._crosscheck(cells, original_cells))
    require(difference == 0., 'INDEPENDENT_NATIVE_ARRAY_SCORE_REPLAY_NOT_EXACT')
    return replay, cells, difference


def store_prediction(c, independent, directory, role, queries, anchors, pack):
    path = directory / (role + '_predictions.npz')
    dense = independent.interpolate_queries(queries)
    c.save_arrays(path, queries=queries, query_positions=c.QUERY, dense_encoded=dense,
        prediction_native=independent.native(dense), predicted_anchor_encoded=anchors,
        predicted_anchor_native=independent.native(anchors), ids=pack['ids'], domains=pack['domains'],
        target_encoded=pack['target_encoded'], target_native=independent.native(pack['target_encoded']),
        original_score_mask=pack['score_mask'], effective_score_mask=independent.effective_mask(
            pack['target_encoded'], pack['score_mask']), loss_mask=pack['loss_mask'],
        anchor_label_encoded=pack['anchor_label_encoded'], anchor_label_native=independent.native(pack['anchor_label_encoded']),
        anchor_label_mask=pack['anchor_capacity_state'] == 1)
    return path


def verify_stored_prediction(independent, path, pack, expected_scores, expected_cells):
    with np.load(path, allow_pickle=False) as archive:
        for name in ('ids', 'domains', 'target_encoded'):
            require(same_array(archive[name], pack[name]), 'SAVED_PREDICTION_ALIGNMENT_CHANGED_' + name)
        require(np.array_equal(archive['original_score_mask'], pack['score_mask']), 'SAVED_SCORE_SUPPORT_CHANGED')
        scores, cells = independent.independent_score(archive['queries'], pack)
        require(np.array_equal(archive['dense_encoded'], independent.interpolate_queries(archive['queries'])),
                'SERIALIZED_INTERPOLATED_PREDICTION_CHANGED')
        require(np.array_equal(archive['prediction_native'], independent.native(archive['dense_encoded'])),
                'SERIALIZED_NATIVE_PREDICTION_CHANGED')
        require(same_array(archive['target_native'], independent.native(pack['target_encoded']))
                and np.array_equal(archive['effective_score_mask'], independent.effective_mask(
                    pack['target_encoded'], pack['score_mask'])), 'SERIALIZED_TARGET_OR_EFFECTIVE_MASK_CHANGED')
    difference = max(independent._crosscheck(scores, expected_scores), independent._crosscheck(cells, expected_cells))
    require(difference == 0., 'SERIALIZED_ARRAY_REPLAY_NOT_EXACT')
    return difference


def seed_average_cells(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['track'], row['arm'], row['architecture'], row['domain'], row['window'], row['battery_id'])].append(row)
    result = []
    for key, values in sorted(groups.items()):
        require({row['seed'] for row in values} == set(SEEDS) and len(values) == 2,
                'EACH_PAIRED_BATTERY_REQUIRES_BOTH_FIXED_SEEDS')
        require(len({row['points'] for row in values}) == 1, 'TWO_SEED_SCORE_SUPPORT_CHANGED')
        track, arm, architecture, domain, window, battery_id = key
        result.append(dict(track=track, arm=arm, architecture=architecture, domain=domain,
            window=window, battery_id=battery_id, points=values[0]['points'], seeds_averaged=2,
            **{metric: float(np.mean([row[metric] for row in values])) for metric in RISKS}))
    return result


def aggregate_seed_averages(rows):
    result = []
    for track in TRACKS:
        for arm, architecture in CELLS:
            for window in WINDOWS:
                selected = [r for r in rows if (r['track'], r['arm'], r['architecture'], r['window']) ==
                            (track, arm, architecture, window)]
                domains = [domain for domain in FOLDS if any(r['domain'] == domain for r in selected)]
                domain_risks = {domain: {metric: scalar_mean([r[metric] for r in selected if r['domain'] == domain])
                                         for metric in RISKS} for domain in domains}
                points = sum(r['points'] for r in selected)
                result.append(dict(track=track, arm=arm, architecture=architecture, window=window,
                    supported_domains=len(domains), cells=len(selected), points=points,
                    **{metric: scalar_mean([domain_risks[domain][metric] for domain in domains]) for metric in RISKS},
                    cell_equal_MAPE=scalar_mean([r['MAPE'] for r in selected]),
                    cell_equal_MAE=scalar_mean([r['MAE'] for r in selected]),
                    cell_equal_RMSE=scalar_mean([r['RMSE'] for r in selected]),
                    point_MAPE=float(sum(r['MAPE'] * r['points'] for r in selected) / points) if points else None))
    return result


def paired_vectors(rows, track, window, coefficients, metric):
    lookup = defaultdict(dict)
    for row in rows:
        cell = (row['arm'], row['architecture'])
        if row['track'] == track and row['window'] == window and cell in coefficients:
            lookup[cell][row['domain'], row['battery_id']] = row
    supports = [set(lookup[cell]) for cell in coefficients]
    require(supports and all(values == supports[0] for values in supports), 'FIXED_MATCHED_BATTERY_SUPPORT_REQUIRED')
    result = {}
    for domain in FOLDS:
        identities = sorted(key for key in supports[0] if key[0] == domain)
        if identities:
            result[domain] = (identities, np.asarray([
                sum(coefficient * lookup[cell][identity][metric] for cell, coefficient in coefficients.items())
                for identity in identities], np.float64))
    return result


def bootstrap_domain_equal(vectors, replicates=BOOTSTRAPS, seed=BOOTSTRAP_SEED):
    if not vectors:
        return dict(estimate=None, CI95_low=None, CI95_high=None, CI98_75_low=None, CI98_75_high=None)
    rng = np.random.default_rng(seed)
    samples, means = [], []
    for domain in FOLDS:
        if domain not in vectors:
            continue
        values = np.asarray(vectors[domain][1], np.float64)
        require(values.ndim == 1 and len(values) and np.isfinite(values).all(), 'FINITE_PAIRED_RISKS_REQUIRED')
        means.append(float(values.mean()))
        indices = rng.integers(0, len(values), size=(replicates, len(values)))
        samples.append(values[indices].mean(axis=1))
    bootstrap = np.mean(samples, axis=0)
    quantiles = np.quantile(bootstrap, [.025, .975, .00625, .99375], method='linear')
    return dict(estimate=float(np.mean(means)), CI95_low=float(quantiles[0]), CI95_high=float(quantiles[1]),
                CI98_75_low=float(quantiles[2]), CI98_75_high=float(quantiles[3]))


def comparison_tables(rows, raw_seed_rows=None):
    primary, per_domain, per_seed, improvement, near_tail, leave_one = [], [], [], [], [], []
    for track in TRACKS:
        for name, coefficients in PAIRS.items():
            for window in WINDOWS:
                for metric in ('MAPE', 'MAE', 'RMSE'):
                    vectors = paired_vectors(rows, track, window, coefficients, metric)
                    total = sum(len(values) for _, values in vectors.values())
                    positive = sum(int((values > 0).sum()) for _, values in vectors.values())
                    negative = sum(int((values < 0).sum()) for _, values in vectors.values())
                    ties = total - positive - negative
                    improvement.append(dict(track=track, comparison=name, window=window, metric=metric,
                        cells=total, positive_contrast_cells=positive, negative_contrast_cells=negative, tied_cells=ties,
                        positive_fraction=positive / total if total else None,
                        negative_fraction=negative / total if total else None,
                        candidate_improved_fraction=(negative if name == 'federation_cost' else positive) / total if total else None,
                        fraction_semantics='positive_interaction_fraction' if name == 'routing_interaction' else 'prediction_risk_improvement',
                        estimate=scalar_mean([float(values.mean()) for _, values in vectors.values()])))
                    if name in COMPARISONS:
                        effect = bootstrap_domain_equal(vectors)
                        primary.append(dict(track=track, comparison=name, window=window, metric=metric,
                            primary_family_member=track == TRACKS[0] and window == 'full' and metric == 'MAPE',
                            supported_domains=len(vectors), cells=total, **effect))
                        for domain in FOLDS:
                            values = vectors[domain][1] if domain in vectors else np.asarray([])
                            per_domain.append(dict(track=track, comparison=name, window=window, metric=metric,
                                domain=domain, cells=len(values), estimate=scalar_mean(values)))
                        for omitted in FOLDS:
                            kept = [values.mean() for domain, (_, values) in vectors.items() if domain != omitted]
                            leave_one.append(dict(track=track, comparison=name, window=window, metric=metric,
                                omitted_domain=omitted, supported_domains_remaining=len(kept), estimate=scalar_mean(kept)))
            for metric in ('MAPE', 'MAE', 'RMSE'):
                near = paired_vectors(rows, track, 'near', coefficients, metric)
                tail = paired_vectors(rows, track, 'tail', coefficients, metric)
                for domain in FOLDS:
                    a = dict(zip(*near[domain])) if domain in near else {}
                    b = dict(zip(*tail[domain])) if domain in tail else {}
                    identities = sorted(set(a) & set(b))
                    av, bv = np.asarray([a[key] for key in identities]), np.asarray([b[key] for key in identities])
                    near_tail.append(dict(track=track, comparison=name, domain=domain, metric=metric,
                        common_cells=len(identities), near_supported_cells=len(a), tail_supported_cells=len(b),
                        near_contrast_mean=scalar_mean(av), tail_contrast_mean=scalar_mean(bv),
                        opposite_direction_cells=int(((av * bv) < 0).sum()),
                        opposite_direction_fraction=float(((av * bv) < 0).mean()) if len(identities) else None))
    if raw_seed_rows is not None:
        for seed in SEEDS:
            seed_rows = [row for row in raw_seed_rows if row['seed'] == seed]
            for track in TRACKS:
                for name, coefficients in COMPARISONS.items():
                    for window in WINDOWS:
                        for metric in ('MAPE', 'MAE', 'RMSE'):
                            vectors = paired_vectors(seed_rows, track, window, coefficients, metric)
                            for domain in FOLDS:
                                values = vectors[domain][1] if domain in vectors else np.asarray([])
                                per_seed.append(dict(track=track, comparison=name, seed=seed, window=window,
                                    metric=metric, domain=domain, cells=len(values), estimate=scalar_mean(values)))
    return dict(primary=primary, per_domain=per_domain, improvements=improvement, near_tail=near_tail,
                leave_one_domain=leave_one, per_seed=per_seed)


class Evaluation:
    def __init__(self, c, data, train, independent, device):
        self.c, self.data, self.train, self.independent, self.device = c, data, train, independent, device
        self.packs = {}
        self.journal_path = c.PRIVATE / 'EVALUATION_ATTEMPTS.json'
        self.journal = c.read(self.journal_path) if self.journal_path.exists() else dict(attempts=[])

    def pack(self, fold, role):
        key = fold, role
        if key not in self.packs:
            if role == 'test':
                access_path = self.c.PRIVATE / ('TARGET_INPUT_ACCESS_' + fold + '.json')
                replay_sha = self.c.sha(self.c.PUBLIC / 'SOURCE_FORWARD_REPLAYS_SEALED.json')
                if access_path.exists():
                    require(self.c.read(access_path)['source_replay_seal_sha256'] == replay_sha,
                            'ORIGINAL_TARGET_ACCESS_SOURCE_REPLAY_SEAL_CHANGED')
                else:
                    self.c.write(access_path, dict(status='TARGET_LOAD_AUTHORIZED_AFTER_72_SOURCE_REPLAYS',
                        attempted_utc=utc(), source_replay_seal_sha256=replay_sha))
            self.packs[key] = self.data.load_context(fold, 'full', role)
        return self.packs[key]

    def model(self, receipt, track):
        import torch
        selected = load_selected(self.c, receipt, track, torch)
        model, _ = self.c.build(receipt['architecture'], receipt['seed'], self.device)
        require(sum(parameter.numel() for parameter in model.parameters()) == 100525, 'FIXED_MODEL_PARAMETER_COUNT_CHANGED')
        model.load_state_dict(selected['global_model'], strict=True)
        model.eval()
        return model

    def role(self, receipt, track, role):
        c, unit = self.c, receipt['unit']
        public = c.PUBLIC / ('source_replays' if role == 'source' else 'evaluations') / (unit + '__' + track + '.json')
        directory = c.PRIVATE / 'evaluation' / unit / track
        selected_name, selected_sha, round_index, saved_name, saved_sha = checkpoint_details(receipt, track)
        pack = self.pack(receipt['fold'], 'val' if role == 'source' else 'test')
        archive_path = directory / (role + '_predictions.npz')
        score_path = directory / (role + '_scores.json')
        if public.exists():
            previous = c.read(public)
            require(previous['selected_checkpoint_sha256'] == selected_sha
                    and previous['analysis_code_sha256'] == c.sha(Path(__file__))
                    and previous['input_archive_sha256'] == pack['archive_sha256']
                    and previous['prediction_archive_sha256'] == c.sha(archive_path)
                    and previous['private_scores_sha256'] == c.sha(score_path), 'CACHED_EVALUATION_IDENTITY_CHANGED')
            details = c.read(score_path)
            verify_stored_prediction(self.independent, archive_path, pack, details['metrics'], details['cells'])
            return previous, details
        attempt = dict(unit=unit, track=track, role=role, started_utc=utc(), status='RUNNING')
        self.journal['attempts'].append(attempt)
        c.write(self.journal_path, self.journal)
        try:
            queue_started = time.perf_counter()
            model = self.model(receipt, track)
            started = time.perf_counter()
            queries, anchors = self.train.predict(model, pack, self.device)
            seconds = time.perf_counter() - started
            del model
            anchors = np.asarray(anchors).reshape(-1)
            scores, cells, difference = checked_scores(self.train, self.independent, queries, pack)
            source_difference = 0.
            if role == 'source':
                original = c.PRIVATE / 'fits' / unit / saved_name
                require(c.sha(original) == saved_sha, 'TRAINING_SOURCE_PREDICTION_ARCHIVE_CHANGED')
                with np.load(original, allow_pickle=False) as saved:
                    for name in ('ids', 'domains', 'target_encoded', 'score_mask'):
                        require(same_array(saved[name], pack[name]), 'TRAINING_SOURCE_ARRAY_ALIGNMENT_CHANGED_' + name)
                    require(np.array_equal(saved['queries'], queries)
                            and np.array_equal(saved['anchors'].reshape(-1), anchors), 'SOURCE_FORWARD_REPLAY_NOT_EXACT')
                expected_score = (receipt['selected_source_score'] if track == TRACKS[0]
                                  else receipt['secondary_seen_validation_selection']['score'])
                require(scores['full']['point_MAPE'] == expected_score, 'SOURCE_LOGGED_VALIDATION_SCORE_CHANGED')
                if track == TRACKS[0]:
                    saved_scores = c.read(c.PRIVATE / 'fits' / unit / 'validation_scores.json')
                    source_difference = max(self.independent._crosscheck(scores, saved_scores['metrics']),
                                            self.independent._crosscheck(cells, saved_scores['cells']))
                    require(source_difference == 0., 'PRIMARY_SOURCE_SCORE_REPLAY_NOT_EXACT')
            archived = store_prediction(c, self.independent, directory, role, queries, anchors, pack)
            serialized_difference = verify_stored_prediction(self.independent, archived, pack, scores, cells)
            details = dict(metrics=scores, cells=cells, independent_array_max_abs_difference=difference,
                           source_score_max_abs_difference=source_difference,
                           serialized_array_max_abs_difference=serialized_difference, inference_seconds=seconds)
            c.write(score_path, details)
            public_row = dict(status='SOURCE_REPLAY_COMPLETE' if role == 'source' else 'TARGET_EVALUATED_AFTER_ALL_SOURCE_SEALS',
                role=role, unit=unit, fold=receipt['fold'], seed=receipt['seed'], arm=receipt['arm'],
                architecture=receipt['architecture'], track=track, round=round_index,
                selected_checkpoint=selected_name, selected_checkpoint_sha256=selected_sha,
                lock_sha256=receipt['lock_sha256'], analysis_code_sha256=c.sha(Path(__file__)),
                input_archive_sha256=pack['archive_sha256'], prediction_archive_sha256=c.sha(archived),
                private_scores_sha256=c.sha(score_path), metrics=scores,
                independent_array_max_abs_difference=difference,
                serialized_array_max_abs_difference=serialized_difference,
                exact_source_forward_replay=role == 'source', inference_seconds=seconds,
                queue_seconds=time.perf_counter() - queue_started,
                target_used_for_selection=False, completed_utc=utc())
            c.write(public, public_row)
            attempt.update(status='COMPLETE', completed_utc=utc(), receipt_sha256=c.sha(public))
            c.write(self.journal_path, self.journal)
            return public_row, details
        except Exception as error:
            attempt.update(status='FAILED', completed_utc=utc(), error_type=type(error).__name__,
                           private_traceback=traceback.format_exc())
            c.write(self.journal_path, self.journal)
            raise


def historical_reference(c):
    path = c.ROOT / 'results/srsr_federated_domain_generalization_f0_v1/HISTORICAL_CENTRAL_REFERENCE.json'
    if not path.exists() or c.sha(path) != HISTORICAL_SHA:
        return dict(status='HISTORICAL_REFERENCE_UNAVAILABLE_OR_IDENTITY_CHANGED', expected_sha256=HISTORICAL_SHA,
                    new_training=0, used_for_model_or_track_selection=False)
    old = c.read(path)
    require(old['status'] == 'COMPLETE_THREE_HISTORICAL_CENTRAL_REFERENCES'
            and old['target_used_for_selection'] is False and old['new_training'] == 0,
            'AUTHENTICATED_PREVIOUS_HISTORICAL_REFERENCE_REQUIRED')
    rows = [{key: row[key] for key in ('fold', 'seed', 'role', 'window', 'cells', 'points', 'MAPE', 'MAE', 'RMSE')}
            for row in old['rows']]
    return dict(status='CERTIFIED_OLD_F0_HISTORICAL_REFERENCE_ONLY', source_sha256=HISTORICAL_SHA,
        reference_model='historical_central_AdamW_SR111_seed2024', rows=rows, new_training=0,
        used_for_model_or_track_selection=False,
        protocol_differences=['optimizer_and_weight_decay', 'client_loss_ratio_aggregation',
                             'batch_composition_and_sample_visits', 'source_selection_and_training_budget'],
        comparison_scope='descriptive_old_protocol_secondary_reference')


def cost_records(c):
    rows = []
    for category in ('proxies', 'fits'):
        for path in sorted((c.PUBLIC / category).glob('*.json')):
            row = c.read(path)
            if row.get('status') != 'COMPLETE':
                continue
            communication = row['communication']
            rows.append(dict(unit=row['unit'], phase=row['phase'], fold=row['fold'], seed=row['seed'],
                arm=row['arm'], architecture=row['architecture'], rounds=row['rounds'],
                optimizer_updates=row['optimizer_updates'], server_updates=row['server_updates'],
                gradient_equivalents=row['gradient_equivalents'], sample_presentations=row['sample_presentations'],
                training_seconds=row['training_seconds'], max_cuda_allocated_bytes=row['max_cuda_allocated_bytes'],
                model_download_bytes=communication['model_download_bytes'], model_upload_bytes=communication['model_upload_bytes'],
                control_download_bytes=communication['control_download_bytes'], control_upload_bytes=communication['control_upload_bytes'],
                main_query_labels=row['label_presentations']['main_query_labels'],
                main_anchor_labels=row['label_presentations']['main_anchor_labels'],
                auxiliary_query_labels=row['label_presentations']['auxiliary_query_labels'],
                auxiliary_anchor_labels=row['label_presentations']['auxiliary_anchor_labels']))
    controller_path = c.PRIVATE / 'CONTROLLER.json'
    attempts = c.read(controller_path).get('attempts', []) if controller_path.exists() else []
    return rows, dict(successful_receipts=len(rows), formal_receipts=sum(row['phase'] == 'formal' for row in rows),
        source_proxy_receipts=sum(row['phase'] != 'formal' for row in rows),
        optimizer_updates=sum(row['optimizer_updates'] for row in rows),
        server_updates=sum(row['server_updates'] for row in rows),
        gradient_equivalents=sum(row['gradient_equivalents'] for row in rows),
        sample_presentations=sum(row['sample_presentations'] for row in rows),
        worker_training_seconds_sum=sum(row['training_seconds'] for row in rows),
        logical_model_download_bytes=sum(row['model_download_bytes'] for row in rows),
        logical_model_upload_bytes=sum(row['model_upload_bytes'] for row in rows),
        recorded_worker_attempts=len(attempts), failed_worker_attempts=sum(
            row.get('exit_code') not in (None, 0) for row in attempts),
        communication_scope='logical_array_bytes_single_host_simulation_no_WAN_measurement',
        worker_sum_is_exclusive_gpu_time=False, evaluation_training_updates=0)


def execute(root, device='cuda', registration=None):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    c = importlib.import_module('scripts.srsr_fdg_optimizer_gate_v1.common')
    data = importlib.import_module('scripts.srsr_fdg_optimizer_gate_v1.data')
    train = importlib.import_module('scripts.srsr_fdg_optimizer_gate_v1.train')
    independent = importlib.import_module('scripts.srsr_fdg_f0_v1.evaluate')
    locking = importlib.import_module('scripts.common_flow_state_encoder_factorial.common')
    require(c.ROOT.resolve() == root, 'REQUESTED_PROJECT_ROOT_AND_IMPORTED_CODE_DISAGREE')
    with locking.process_lock(c.PRIVATE / 'evaluation_execution.lock'):
        return execute_locked(c, data, train, independent, device, registration)


def execute_locked(c, data, train, independent, device='cuda', registration=None):
    invocation_started = time.perf_counter()
    c.math_flags()
    receipts, proof = verify_readiness(c)
    registration = Path(registration) if registration else c.PUBLIC / 'EVALUATION_POST_LOCK_SPEC.json'
    proof['evaluation_registration_sha256'] = verify_registration(c, registration, proof)
    runner = Evaluation(c, data, train, independent, device)
    source_records = []
    for receipt in receipts:
        for track in TRACKS:
            row, _ = runner.role(receipt, track, 'source')
            source_records.append(row)
    replay_seal_path = c.PUBLIC / 'SOURCE_FORWARD_REPLAYS_SEALED.json'
    replay_seal = dict(
        status='ALL72_SOURCE_TRACK_REPLAYS_COMPLETE_BEFORE_NEW_TARGET_ACCESS', **proof,
        source_replays=72, exact_source_forward_replays=72,
        receipts={row['unit'] + '__' + row['track']: c.sha(c.PUBLIC / 'source_replays' /
                  (row['unit'] + '__' + row['track'] + '.json')) for row in source_records})
    if replay_seal_path.exists():
        previous = c.read(replay_seal_path)
        require(all(previous[key] == value for key, value in replay_seal.items()), 'ORIGINAL_SOURCE_REPLAY_SEAL_CHANGED')
    else:
        c.write(replay_seal_path, dict(replay_seal, completed_utc=utc()))
    c.verify_source_seal()
    target_records, target_cells, fold_rows = [], [], []
    for receipt in receipts:
        for track in TRACKS:
            row, details = runner.role(receipt, track, 'target')
            target_records.append(row)
            metadata = dict(track=track, arm=receipt['arm'], architecture=receipt['architecture'],
                            fold=receipt['fold'], seed=receipt['seed'])
            target_cells.extend(dict(cell, **metadata) for cell in details['cells'])
            for window in WINDOWS:
                score = details['metrics'][window]
                fold_rows.append(dict(metadata, window=window, cells=score['cells'], points=score['points'],
                                      **{metric: score[metric] for metric in RISKS}, point_MAPE=score['point_MAPE']))
    seed_means = seed_average_cells(target_cells)
    c.write(c.PRIVATE / 'evaluation/TARGET_PAIRED_CELL_RISKS.json', dict(cells=seed_means, seeds_averaged=list(SEEDS)))
    macro = aggregate_seed_averages(seed_means)
    comparisons = comparison_tables(seed_means, target_cells)
    per_seed = []
    for seed in SEEDS:
        selected = [dict(row, seeds_averaged=1) for row in target_cells if row['seed'] == seed]
        per_seed.extend(dict(row, seed=seed) for row in aggregate_seed_averages(selected))
    write_csv(c, c.PUBLIC / 'TARGET_FOLD_SEED_WINDOW_METRICS.csv', fold_rows)
    write_csv(c, c.PUBLIC / 'TARGET_MACRO_SEED_AVERAGED.csv', macro)
    write_csv(c, c.PUBLIC / 'TARGET_MACRO_BY_SEED.csv', per_seed)
    for name, rows in comparisons.items():
        write_csv(c, c.PUBLIC / ('TARGET_' + name.upper() + '.csv'), rows)
    costs, cost_summary = cost_records(c)
    write_csv(c, c.PUBLIC / 'TRAINING_COSTS.csv', costs)
    c.write(c.PUBLIC / 'TRAINING_COST_SUMMARY.json', cost_summary)
    c.write(c.PUBLIC / 'HISTORICAL_PROTOCOL_REFERENCE.json', historical_reference(c))
    all_rows = source_records + target_records
    maximum = max(row['independent_array_max_abs_difference'] for row in all_rows)
    require(maximum == 0. and len(target_records) == 72, 'ALL72_EXACT_TARGET_REPLAYS_REQUIRED')
    result = dict(status='COMPLETE_36_FORMAL_MODELS_BOTH_SOURCE_SELECTED_TRACKS', **proof,
        analysis_code_sha256=c.sha(Path(__file__)), source_replays=72, target_evaluations=72,
        formal_models=36, tracks=list(TRACKS), target_used_for_selection=False,
        target_model_or_track_selection_performed=False, macro_rows=macro,
        conditional_bootstrap=dict(replicates=BOOTSTRAPS, seed=BOOTSTRAP_SEED,
            paired_unit='battery_with_two_fitted_seed_risks_averaged_first', domain_order=list(FOLDS),
            domains_fixed=True, ordinary_interval=.95, four_comparison_bonferroni_interval=.9875,
            primary_comparison_family_size=4, secondary_track_inference='descriptive_parallel_track',
            simultaneous_scope='four_primary_track_full_trajectory_MAPE_contrasts',
            other_windows_metrics_and_secondary_track_intervals='descriptive',
            covers_training_randomness_or_historical_search=False),
        independent_array_max_abs_difference=maximum, new_training_updates=0,
        current_invocation_seconds=time.perf_counter() - invocation_started,
        successful_forward_attempts=sum(row['status'] == 'COMPLETE' for row in runner.journal['attempts']),
        failed_forward_attempts=sum(row['status'] == 'FAILED' for row in runner.journal['attempts']),
        incomplete_forward_attempts=sum(row['status'] == 'RUNNING' for row in runner.journal['attempts']),
        inference_seconds=sum(row['inference_seconds'] for row in all_rows),
        training_cost=cost_summary, completed_utc=utc())
    c.write(c.PUBLIC / 'FINAL_RESULTS.json', result)
    return dict(status=result['status'], formal_models=36, source_replays=72, target_evaluations=72,
                independent_array_max_abs_difference=maximum, new_training_updates=0)


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--registration', type=Path)
    args = parser.parse_args()
    print(json.dumps(execute(args.root, args.device, args.registration)))
