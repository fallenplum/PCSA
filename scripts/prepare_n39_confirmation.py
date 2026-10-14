"""Freeze seed/domain confirmation, chiefly for the stronger capacity control."""
from n39_common import *
from summarize_n39 import collect, paired
import time


def main():
    path = ROOT / 'configs/N39_CONFIRMATION_LOCK.json'
    assert not path.exists(), 'CONFIRMATION_ALREADY_FROZEN'
    initial = json.loads(LOCK.read_text())
    revision = json.loads((ROOT / 'configs/N39_REVISION_LOCK.json').read_text())
    rows = collect()
    assert len([r for r in rows if r['stage'] == 'screen']) == 16
    result = paired(rows, 'D3', 'D0', 'screen')
    rule = initial['expansion_rule']
    assert result['mean_gain_pp'] >= rule['mean_gain_vs_D0_pp'] and result['positive_domains'] >= 3 and result['worst_domain_gain_pp'] >= -.25
    arrays = list(initial['fold_arrays'])
    extra_path = ROOT.parent / '_n36_change_context_worktree/cache/fold_corpora/UL_PUR.npz'
    extra_contract = initial['source_contracts']['outer_UL_PUR__inner_CALCE']
    assert sha(extra_path) == extra_contract['corpus_sha256']
    arrays.append({'outer': 'UL_PUR', 'sha256': sha(extra_path), 'bytes': extra_path.stat().st_size})
    sources = dict(revision['source_code_sha256'])
    for rel in ['scripts/prepare_n39_confirmation.py', 'scripts/run_n39_confirmation.py', 'scripts/summarize_n39.py']:
        sources[rel] = sha(ROOT / rel)
    lock = {k: initial[k] for k in ['parent_pcsa_head', 'tasks', 'training', 'prediction', 'source_contracts', 'expansion_rule']}
    lock.update(protocol='N39_FIXED_SEED_AND_SOURCE_DOMAIN_CONFIRMATION_V1', created_at_unix=time.time(),
        screen_lock_sha256=sha(LOCK), revision_lock_sha256=sha(ROOT / 'configs/N39_REVISION_LOCK.json'),
        initial_D3_vs_D0=result, confirmation_purpose='Confirm the best enhanced MLP capacity control; this is not evidence for a joint-decoder mechanism.',
        base_cells=['D0', 'D3'], optional_revision_cells=['D1R', 'D3R'],
        optional_revision_rule='Include both revision cells only if D1R passes its predeclared four-domain gate against D0 and D3R.',
        seeds=[42, 2024, 3407], new_confirmation_seeds=[42, 3407],
        seed2024_reuse='Use already completed screen/revision fits; no duplicate seed2024 fit on initial tasks.',
        extra_tasks=initial['extra_source_internal_tasks'],
        extra_domain_gate={'mean_gain_vs_D0_pp': .05, 'positive_domains': 3, 'positive_seed_means': 2, 'worst_domain_gain_pp': -.25},
        extra_domain_rule='Only run two added domains after three-seed confirmation passes the above risk/stability gate.',
        fold_arrays=arrays, extra_UL_PUR_cache_source=str(extra_path),
        capacity={**initial['capacity'], **revision['capacity']}, source_code_sha256=sources,
        structural_revision_rounds=1, outer_test_for_screening=False, old_results_modified=False)
    jwrite(path, lock)
    print(json.dumps({'status': 'CONFIRMATION_FROZEN', 'D3_screen_gain': result,
                      'lock_sha256': sha(path), 'initial_seed_confirmation_new_fits': 16,
                      'extra_fits_if_stable': 12}), flush=True)


if __name__ == '__main__':
    main()
