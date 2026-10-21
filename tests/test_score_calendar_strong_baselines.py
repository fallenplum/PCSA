"""Artificial saved-array and mocked-barrier tests; zero model/data execution."""
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.autonomous_research_20261020 import score_calendar_strong_baselines as m


def prefix(uid, role='val', condition=('TYPE', '50', '24')):
    return m.data.PrefixRecord(uid, condition, role, np.array([1., .99, .98, .97]),
                               np.array([0., 30., 60., 90.]), condition[0], float(condition[1]), float(condition[2]))


def target(uid, indices=(30, 120), values=(1., 1.), mask=(True, True)):
    return m.data.TargetRecord(uid, np.array(indices, dtype=np.int64), np.array(values, dtype=float),
                               np.array(mask, dtype=bool), 'artificial_only')


def test_hand_values_full_bias_window_cross_rmse_and_zero_support():
    p, t = prefix('PRIVATE_SYN_A'), target('PRIVATE_SYN_A')
    prediction = np.array([2., 4.])
    production = m.metrics.cell_metrics(p, t, prediction)
    independent = m.independent_cell({'uid': p.uid, 'condition': p.condition}, t.indices, t.ratio, t.mask, prediction)
    assert m.compare_trees(production, independent)['status'] == 'PASS'
    assert independent['full']['mse'] == 5
    assert independent['full']['level_mse'] == 4
    assert independent['full']['residual_mse'] == 1
    assert independent['near']['cross_mse'] == -4
    assert independent['middle']['cross_mse'] == 4
    assert independent['full']['rmse'] == pytest.approx(np.sqrt(5))
    assert independent['extended']['support'] == 0 and independent['extended']['mae'] is None


def test_condition_macro_and_unsupported_registered_cell_retained():
    rows = []
    for uid, cond, error in [('A', ('X', '50', '24'), 1.), ('B', ('X', '50', '24'), 2.),
                              ('C', ('Y', '50', '24'), 4.)]:
        rows.append(m.independent_cell({'uid': uid, 'condition': cond}, [1], [1.], [True], [1. + error])['full'])
    rows.append(m.independent_cell({'uid': 'D', 'condition': ('X', '50', '24')}, [], [], [], [])['full'])
    aliases = {('X', '50', '24'): 'G013', ('Y', '50', '24'): 'G042'}
    result = m.independent_aggregate(rows, aliases)
    assert result['overall']['registered_cells'] == 4 and result['overall']['supported_cells'] == 3
    assert result['overall']['mae'] == 2.75
    assert set(result['by_anonymous_condition']) == {'G013', 'G042'}
    assert m.compare_trees(result, m.metrics.aggregate_condition_equal(rows, aliases))['status'] == 'PASS'


def test_independent_pair_formula_uses_condition_not_cell_micro_mean():
    refs, news = [], []
    for uid, cond, old, new in [('A', ('X', '50', '24'), 4., 1.),
                                ('B', ('X', '50', '24'), 4., 1.),
                                ('C', ('Y', '50', '24'), 4., 5.)]:
        refs.append(m.independent_cell({'uid': uid, 'condition': cond}, [30], [1.], [True], [1. + old]))
        news.append(m.independent_cell({'uid': uid, 'condition': cond}, [30], [1.], [True], [1. + new]))
    old = {w: [r[w] for r in refs] for w in m.WINDOWS}
    new = {w: [r[w] for r in news] for w in m.WINDOWS}
    aliases = {('X', '50', '24'): 'G013', ('Y', '50', '24'): 'G042'}
    records = {name: {role: (new if name != 'HOLD' else old) for role in ('train', 'val')}
               for name in {name for pair in m.PAIRS for name in pair}}
    actual = m.all_comparisons(records, aliases)
    independent = m.independent_comparisons(records, aliases)
    assert actual['val']['LINEAR_VS_HOLD']['full']['absolute_mae_gain'] == 1
    assert actual['val']['LINEAR_VS_HOLD']['full']['improved_cell_fraction'] == 2/3
    assert m.compare_trees(actual, independent)['status'] == 'PASS'


def test_seed_risks_not_prediction_ensemble_and_support_drift_rejected():
    a = m.independent_cell({'uid': 'A', 'condition': ('X', '50', '24')}, [30, 120], [1., 1.], [True, True], [2., 4.])
    b = m.independent_cell({'uid': 'A', 'condition': ('X', '50', '24')}, [30, 120], [1., 1.], [True, True], [0., -2.])
    seeds = [{w: [r] for w, r in source.items()} for source in (a, b)]
    mean = m.independent_seed_mean(seeds)
    assert mean['full'][0]['mae'] == 2 and mean['full'][0]['bias'] == 0
    assert mean['full'][0]['level_mse'] == 4
    assert m.compare_trees(mean, m.metrics.mean_seed_risks(seeds))['status'] == 'PASS'
    broken = copy.deepcopy(seeds); broken[1]['full'][0]['support'] = 3
    with pytest.raises(RuntimeError, match='SUPPORT_DRIFT'):
        m.independent_seed_mean(broken)


def test_canonical_registered_aliases_preserved_and_identity_drift_rejected():
    prefixes = [prefix('A'), prefix('B', condition=('OTHER', '50', '24'))]
    aliases = m.canonical_aliases(prefixes, {'canonical_condition_aliases': {'A': 'G032', 'B': 'G004'}})
    assert aliases[prefixes[0].condition] == 'G032'
    with pytest.raises(RuntimeError, match='NONUNIQUE_CONDITION_ALIAS'):
        m.canonical_aliases(prefixes, {'canonical_condition_aliases': {'A': 'G032', 'B': 'G032'}})


def grid_file(path, prefixes, offset=0.):
    values = np.repeat(np.array([p.q_ratio[-1] for p in prefixes])[:, None], 7306, axis=1)
    values[:, 1:] += offset
    np.savez_compressed(path, prediction=values, uids=np.array([p.uid for p in prefixes]),
                        roles=np.array([p.role for p in prefixes]), grid_days=np.arange(7306),
                        anchors=np.array([p.q_ratio[-1] for p in prefixes]))


def test_grid_support_anchor_and_cohort_drift_rejected(tmp_path):
    ps = [prefix('A')]; path = tmp_path / 'grid.npz'; grid_file(path, ps)
    assert m.load_grid(path, ps).shape == (1, 7306)
    with pytest.raises(RuntimeError, match='COHORT'):
        m.load_grid(path, [prefix('B')])
    with np.load(path) as z:
        saved = {key: z[key].copy() for key in z.files}
    saved['prediction'][0, 0] = 0
    np.savez_compressed(path, **saved)
    with pytest.raises(RuntimeError, match='ANCHOR'):
        m.load_grid(path, ps)


def test_missing_prediction_barrier_rejects_before_targets(monkeypatch, tmp_path):
    monkeypatch.setattr(m.runner, 'verify_lock', lambda *a: ({}, {}, None, [], None))
    def forbidden(*a, **kw):
        raise AssertionError('real target access forbidden')
    monkeypatch.setattr(m.data, 'load_train_targets', forbidden)
    monkeypatch.setattr(m.data, 'load_validation_targets', forbidden)
    with pytest.raises(RuntimeError, match='BARRIER_REQUIRED_BEFORE_TARGETS'):
        m.score_all('lock', 'f' * 40, tmp_path / 'private', tmp_path / 'public')
    assert not (tmp_path / 'private/scoring').exists()


def test_explicit_pcsa_publication_all_twelve_raw_blobs_and_lf(monkeypatch, tmp_path):
    monkeypatch.setattr(m.runner, 'ROOT', tmp_path)
    public = tmp_path / 'results/artifical'; public.mkdir(parents=True)
    paths = [public / 'EXECUTION_LOCK.json', public / 'PREDICTION_COMPLETION.json']
    paths += [public / u['unit_id'] / 'receipt.json' for u in m.runner.units()]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'{"artificial":true}\n')
    commit = 'a' * 40; calls = []
    def git(*args):
        calls.append(args)
        if args[0] == 'show':
            return (tmp_path / args[1].split(':', 1)[1]).read_bytes()
        assert args == ('ls-remote', m.REMOTE, 'refs/heads/' + m.BRANCH)
        return (commit + '\trefs/heads/' + m.BRANCH + '\n').encode()
    monkeypatch.setattr(m.runner, 'git', git)
    proof = m.verify_publication(commit, public)
    assert proof['raw_byte_checks'] == 12 and len(calls) == 13
    original = git
    def crlf(*args):
        body = original(*args)
        return body.replace(b'\n', b'\r\n') if args[0] == 'show' else body
    monkeypatch.setattr(m.runner, 'git', crlf)
    with pytest.raises(RuntimeError, match='RAW_BYTES_CHANGED'):
        m.verify_publication(commit, public)


def mock_environment(tmp_path, monkeypatch):
    private, public = tmp_path / 'private', tmp_path / 'public'
    private.mkdir(); public.mkdir()
    ps = [prefix('PRIVATE_ONLY_A', 'train'), prefix('PRIVATE_ONLY_B', 'val'), prefix('PRIVATE_ONLY_C', 'val')]
    source = SimpleNamespace(access_log=[])
    ident = {'artificial_scorer': 'mock_hash'}
    monkeypatch.setattr(m, 'identity', lambda: ident)
    lock = {'code_sha256': ident, 'budget': {'local_parameter_estimates': 483, 'shared_parameter_fits': 6}}
    own = {'canonical_condition_aliases': {p.uid: 'G032' for p in ps}}
    monkeypatch.setattr(m.runner, 'verify_lock', lambda *a: (lock, own, source, ps, None))
    receipts = {}
    for i, unit in enumerate(m.runner.units()):
        name = unit['unit_id']; (private / name).mkdir()
        grid_file(private / name / 'prefix_grid_predictions.npz', ps, i * .001)
        receipt = dict(prediction_pack_sha256=m.runner.sha(private / name / 'prefix_grid_predictions.npz'),
                       consumption={'artificial_model_fits': 0})
        m.runner.write(public / name / 'receipt.json', receipt); receipts[name] = receipt
    m.runner.write(public / 'EXECUTION_LOCK.json', lock)
    m.runner.write(public / 'PREDICTION_COMPLETION.json', dict(status='ALL_TEN_BASELINE_UNITS_AND_FIXED_GRIDS_FROZEN',
        scope=m.runner.SCOPE, lock_sha256='mock_lock', units=10, test_or_pending_accesses=0, final_comparative_scoring_calls=0,
        receipt_sha256={name: m.runner.sha(public / name / 'receipt.json') for name in receipts},
        prediction_pack_sha256={name: receipt['prediction_pack_sha256'] for name, receipt in receipts.items()}))
    monkeypatch.setattr(m.runner, 'checked_receipt', lambda name, *a: receipts[name])
    monkeypatch.setattr(m, 'verify_publication', lambda *a: {'status': 'ARTIFICIAL_MOCK_PUBLICATION'})
    ts = {ps[0].uid: target(ps[0].uid), ps[1].uid: target(ps[1].uid), ps[2].uid: target(ps[2].uid, (), (), ())}
    calls = []
    def training(bound, subset):
        calls.append('train'); source.access_log.append({'role': 'train', 'decoded_artifact': 'TARGETS.json'})
        return {p.uid: ts[p.uid] for p in subset}
    def validation(bound, subset, *, purpose):
        assert purpose == 'frozen_source_validation_reporting'
        calls.append('val'); source.access_log.append({'role': 'val', 'decoded_artifact': 'TARGETS.json'})
        return {p.uid: ts[p.uid] for p in subset}
    monkeypatch.setattr(m.data, 'load_train_targets', training)
    monkeypatch.setattr(m.data, 'load_validation_targets', validation)
    return private, public, calls


def test_artificial_full_ten_pack_scoring_recomputation_and_no_retry(monkeypatch, tmp_path):
    private, public, calls = mock_environment(tmp_path, monkeypatch)
    result = m.score_all('mock_lock', 'a' * 40, private, public)
    assert result['independent_recomputation_status'] == 'PASS' and calls == ['train', 'val']
    stored = m.runner.read(public / 'RESULTS.json')
    assert stored['roles']['val']['models']['ET']['windows']['full']['overall']['registered_cells'] == 2
    assert stored['roles']['val']['models']['ET']['windows']['full']['overall']['supported_cells'] == 1
    assert len(stored['roles']['val']['models']) == 12
    assert len(stored['comparisons']['val']) == 9
    assert m.runner.read(public / 'RECOMPUTATION.json')['failed_comparisons'] == 0
    published = b''.join(p.read_bytes() for p in public.glob('*.json'))
    assert b'PRIVATE_ONLY_' not in published and str(private).encode() not in published
    with pytest.raises(FileExistsError):
        m.score_all('mock_lock', 'a' * 40, private, public)
    assert calls == ['train', 'val']


def test_publication_rejection_before_targets_or_scoring_claim(monkeypatch, tmp_path):
    private, public, calls = mock_environment(tmp_path, monkeypatch)
    def forbidden(*a):
        raise RuntimeError('ARTIFICIAL_PUBLICATION_MISSING')
    monkeypatch.setattr(m, 'verify_publication', forbidden)
    with pytest.raises(RuntimeError, match='PUBLICATION_MISSING'):
        m.score_all('mock_lock', 'a' * 40, private, public)
    assert calls == [] and not (private / 'scoring').exists()


def test_scoring_failure_records_private_error_no_automatic_retry(monkeypatch, tmp_path):
    private, public, calls = mock_environment(tmp_path, monkeypatch)
    def failure(*a):
        calls.append('failed_train'); raise RuntimeError('PRIVATE_ONLY_ERROR_C:/private')
    monkeypatch.setattr(m.data, 'load_train_targets', failure)
    with pytest.raises(RuntimeError, match='PRIVATE_ONLY_ERROR'):
        m.score_all('mock_lock', 'a' * 40, private, public)
    assert 'PRIVATE_ONLY_ERROR' in (private / 'scoring/FAILURE.json').read_text()
    assert 'PRIVATE_ONLY_ERROR' not in (public / 'SCORING_DONE.json').read_text()
    with pytest.raises(FileExistsError):
        m.score_all('mock_lock', 'a' * 40, private, public)
    assert calls == ['failed_train']


def test_saved_array_drift_detected_without_model_forward(monkeypatch, tmp_path):
    private, public, _ = mock_environment(tmp_path, monkeypatch)
    m.score_all('mock_lock', 'a' * 40, private, public)
    path = private / 'scoring/SCORED_ARRAYS.npz'
    with np.load(path) as pack:
        arrays = {key: pack[key].copy() for key in pack.files}
    arrays['prediction_HOLD'][0, 0] += 1
    np.savez_compressed(path, **arrays)
    with pytest.raises(RuntimeError, match='RECOMPUTATION_FAILED'):
        m.verify_saved_arrays(private / 'scoring', public, write_report=False)
