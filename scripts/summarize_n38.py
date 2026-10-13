"""Summarize completed forecasting artifacts without training or reselection."""
from n38_common import *
import argparse


def collect(stage):
    rows = []
    for path in sorted((OUT / stage).glob('*/*/seed*/manifest.json')):
        m = json.loads(path.read_text())
        if m['status'] == 'COMPLETE':
            rows.append(m['summary_row'])
    return rows


def compare(rows, candidate, control):
    a = {(r['task'], r['seed']): r for r in rows if r['cell'] == candidate}
    b = {(r['task'], r['seed']): r for r in rows if r['cell'] == control}
    keys = sorted(set(a) & set(b))
    gains = [b[k]['inner_holdout_mape_percent'] - a[k]['inner_holdout_mape_percent'] for k in keys]
    domains = sorted({a[k]['inner_domain'] for k in keys})
    dg = [np.mean([g for k, g in zip(keys, gains) if a[k]['inner_domain'] == d]) for d in domains]
    seedg = [np.mean([g for k, g in zip(keys, gains) if k[1] == s]) for s in sorted({k[1] for k in keys})]
    return {'candidate': candidate, 'control': control, 'pairs': len(keys),
        'mean_gain_pp': float(np.mean(gains)) if gains else None,
        'positive_pairs': int(sum(g > 0 for g in gains)), 'unique_domains': len(domains),
        'positive_domains': int(sum(g > 0 for g in dg)),
        'worst_domain_gain_pp': float(min(dg)) if dg else None,
        'positive_seed_means': int(sum(g > 0 for g in seedg))}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', default='screen')
    args = parser.parse_args(); rows = collect(args.stage)
    lock = json.loads(LOCK.read_text())
    out = OUT / args.stage
    cwrite(out / 'ALL_COMPLETED_METRICS.csv', rows)
    pairs = [compare(rows, cell, 'A0') for cell in sorted({r['cell'] for r in rows}) if cell != 'A0']
    if any(r['cell'] == 'A2' for r in rows):
        pairs.extend([compare(rows, 'A2', 'A1'), compare(rows, 'A2', 'A3')])
    cwrite(out / 'PAIRED_COMPARISONS.csv', pairs)
    repro = []
    for row in rows:
        if row['cell'] != 'A0' or row['seed'] != 2024:
            continue
        oldpath = ROOT / 'results/n36/P2/A0' / row['task'] / 'seed2024/manifest.json'
        if not oldpath.exists():
            continue
        old = json.loads(oldpath.read_text())['summary_row']
        diff = abs(row['inner_holdout_mape_percent'] - old['inner_holdout_mape_percent'])
        repro.append({'task': row['task'], 'previous_mape_percent': old['inner_holdout_mape_percent'],
                      'new_mape_percent': row['inner_holdout_mape_percent'], 'difference_pp': diff,
                      'passed': diff <= lock['baseline_reproduction_tolerance_pp']})
    cwrite(out / 'A0_REPRODUCTION.csv', repro)
    expansion = []
    rule = lock['expansion_rule']
    for cell in ('A1', 'A2'):
        base = compare(rows, cell, 'A0')
        checks = {'complete_four_pairs': base['pairs'] == 4,
            'mean_gain': base['mean_gain_pp'] is not None and base['mean_gain_pp'] >= rule['mean_gain_vs_A0_pp'],
            'positive_domains': base['positive_domains'] >= rule['positive_domains'],
            'negative_transfer_bounded': base['worst_domain_gain_pp'] is not None and base['worst_domain_gain_pp'] >= rule['worst_domain_gain_pp']}
        matched = compare(rows, cell, 'A3')
        if cell == 'A2':
            checks.update(matched_gain=matched['mean_gain_pp'] is not None and matched['mean_gain_pp'] >= rule['A2_mean_gain_vs_A3_pp'],
                          matched_positive_domains=matched['positive_domains'] >= rule['A2_positive_vs_A3'])
        expansion.append({'cell': cell, 'expand': all(checks.values()), 'checks': checks,
                          'baseline': base, 'matched_control': matched})
    jwrite(out / 'SCREEN_DECISION.json', {'complete': len(rows) == 16, 'candidates': expansion,
        'A0_reproduced': len(repro) == 4 and all(r['passed'] for r in repro),
        'source_internal_development': True, 'outer_test_evaluated': False})
    print(json.dumps({'completed_fits': len(rows), 'paired': pairs, 'expansion': expansion}), flush=True)


if __name__ == '__main__':
    main()
