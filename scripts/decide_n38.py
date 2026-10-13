"""Apply the already frozen screening thresholds after complete results."""
from n38_common import *
from summarize_n38 import collect, compare


def main():
    screen, revision = collect('screen'), collect('revision')
    assert len(screen) == 16 and len(revision) == 8
    lock = json.loads((ROOT / 'configs/N38_REVISION_LOCK.json').read_text())
    rule = lock['expansion_rule']
    base = compare(screen + revision, 'A2R', 'A0')
    matched = compare(revision, 'A2R', 'A3R')
    checks = {'mean_gain_vs_A0': base['mean_gain_pp'] >= rule['mean_gain_vs_A0_pp'],
              'positive_domains_vs_A0': base['positive_domains'] >= rule['positive_domains_vs_A0'],
              'worst_domain_vs_A0': base['worst_domain_gain_pp'] >= rule['worst_gain_vs_A0_pp'],
              'mean_gain_vs_matched_single_scale': matched['mean_gain_pp'] >= rule['mean_gain_vs_A3R_pp'],
              'positive_domains_vs_matched_single_scale': matched['positive_domains'] >= rule['positive_domains_vs_A3R']}
    expand = all(checks.values())
    decision = {'status': 'EXPAND_REGISTERED_REVISION' if expand else 'STOP_CURRENT_MULTISCALE_FAMILY',
        'actual_forecasting_fits': 24, 'initial_screen_fits': 16, 'revision_fits': 8,
        'structural_revision_rounds': 1, 'revision_candidate': 'A2R', 'revision_checks': checks,
        'revision_vs_A0': base, 'revision_vs_A3R': matched,
        'single_scale_revision_vs_A0': compare(screen + revision, 'A3R', 'A0'),
        'expand_three_seeds_and_more_domains': expand,
        'multi_seed_or_extra_domain_results_exist': False,
        'recommended_model': 'A2R_PROVISIONAL' if expand else 'EXISTING_SADT',
        'six_existing_baselines_modified': False, 'N37_or_previous_results_modified': False,
        'independent_outer_confirmation_or_new_main_table_claim': False,
        'conclusion': 'Averaged gain is insufficient without stable domain directions and matched-control superiority.'}
    jwrite(OUT / 'FINAL_DECISION.json', decision)
    cwrite(OUT / 'revision/PAIRED_COMPARISONS.csv', [base, matched, compare(screen + revision, 'A3R', 'A0')])
    rows = []
    for task in TASKS:
        key = taskname(task)
        r = {'task': key, 'inner_domain': task['inner_holdout']}
        for cell in ('A0', 'A2R', 'A3R'):
            values = [x for x in screen + revision if x['task'] == key and x['cell'] == cell]
            assert len(values) == 1
            r[cell] = values[0]['inner_holdout_mape_percent']
        r['A2R_gain_vs_A0_pp'] = r['A0'] - r['A2R']
        r['A2R_gain_vs_A3R_pp'] = r['A3R'] - r['A2R']
        rows.append(r)
    cwrite(OUT / 'REVISION_DOMAIN_RESULTS.csv', rows)
    print(json.dumps(decision))


if __name__ == '__main__':
    main()
