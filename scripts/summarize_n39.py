"""Summarize actual completed N39 fits without changing training or old results."""
from n39_common import *
from collections import defaultdict
import statistics


def collect():
    rows = []
    for p in sorted(OUT.glob('*/*/outer_*__inner_*/seed*/manifest.json')):
        m = json.loads(p.read_text())
        if m['status'] != 'COMPLETE':
            continue
        for name, expected in m['artifact_sha256'].items():
            assert sha(p.parent / name) == expected, (p, name)
        row = dict(m['summary_row'])
        row.update(stage=p.relative_to(OUT).parts[0], run=str(p.parent.relative_to(ROOT)))
        rows.append(row)
    return rows


def paired(rows, candidate, control, stage=None):
    pool = [r for r in rows if stage is None or r['stage'] == stage]
    c = {(r['task'], r['seed']): r for r in pool if r['cell'] == control}
    target = [r for r in pool if r['cell'] == candidate]
    gains, bydomain, byseed = [], defaultdict(list), defaultdict(list)
    for r in target:
        ref = c.get((r['task'], r['seed']))
        if ref is None:
            # Original D0 is reused for the single-seed targeted revision.
            ref = next((v for v in rows if v['cell'] == control and v['task'] == r['task']
                        and v['seed'] == r['seed']), None)
        if ref is not None:
            v = ref['inner_holdout_mape_percent'] - r['inner_holdout_mape_percent']
            gains.append(v); bydomain[r['inner_domain']].append(v); byseed[r['seed']].append(v)
    return {'candidate': candidate, 'control': control, 'stage': stage, 'pairs': len(gains),
            'mean_gain_pp': statistics.mean(gains) if gains else None,
            'positive_pairs': sum(v > 0 for v in gains),
            'positive_domains': sum(statistics.mean(v) > 0 for v in bydomain.values()),
            'unique_domains': len(bydomain),
            'worst_domain_gain_pp': min(map(statistics.mean, bydomain.values())) if gains else None,
            'positive_seed_means': sum(statistics.mean(v) > 0 for v in byseed.values())}


def gate(baseline, control, rule):
    checks = {'four_domains': baseline['unique_domains'] >= 4 and control['unique_domains'] >= 4,
              'mean_gain_vs_D0': baseline['mean_gain_pp'] is not None and baseline['mean_gain_pp'] >= rule['mean_gain_vs_D0_pp'],
              'positive_domains_vs_D0': baseline['positive_domains'] >= rule['positive_domains'],
              'worst_domain': baseline['worst_domain_gain_pp'] is not None and baseline['worst_domain_gain_pp'] >= rule['worst_domain_gain_pp'],
              'mean_gain_vs_control': control['mean_gain_pp'] is not None and control['mean_gain_pp'] >= rule['mean_gain_vs_D3_pp'],
              'positive_domains_vs_control': control['positive_domains'] >= rule['positive_vs_D3']}
    return {'passes': all(checks.values()), 'checks': checks, 'vs_D0': baseline, 'vs_control': control}


def main():
    rows = collect()
    cwrite(OUT / 'ALL_ACTUAL_FITS.csv', rows)
    resources, domains, horizons, diagnostics = [], [], [], []
    groups = defaultdict(list)
    baseline = {(r['task'], r['seed']): r for r in rows if r['cell'] == 'D0'}
    for r in rows:
        groups[(r['stage'], r['cell'])].append(r)
        ref = baseline.get((r['task'], r['seed']))
        domains.append({**{k: r[k] for k in ['stage', 'cell', 'task', 'inner_domain', 'seed']},
                        'mape_percent': r['inner_holdout_mape_percent'],
                        'gain_vs_D0_pp': ref['inner_holdout_mape_percent'] - r['inner_holdout_mape_percent'] if ref else None,
                        'source_val_mape_percent': r['source_val_mape_percent'],
                        'best_epoch': r['best_epoch'], 'epochs_ran': r['epochs_ran'],
                        'inner_battery_count': r['inner_battery_count']})
        run = ROOT / r['run']
        d = json.loads((run / 'selected_decoder_diagnostics.json').read_text())
        diagnostics.append({**{k: r[k] for k in ['stage', 'cell', 'task', 'seed']}, **d})
        import csv
        with (run / 'metrics_by_battery.csv').open(encoding='utf-8-sig', newline='') as f:
            br = list(csv.DictReader(f))
        for label in ['h1_100', 'h101_500', 'h501_plus', 'h1001_plus']:
            values = [float(b[label + '_mape_percent']) for b in br if b.get(label + '_mape_percent')]
            horizons.append({**{k: r[k] for k in ['stage', 'cell', 'task', 'inner_domain', 'seed']},
                             'horizon': label, 'battery_macro_mape_percent': statistics.mean(values) if values else None,
                             'eligible_batteries': len(values),
                             'valid_points': sum(int(b.get(label + '_points', 0)) for b in br)})
    for (stage, cell), g in sorted(groups.items()):
        epoch_times = []
        for r in g:
            import csv
            with (ROOT / r['run'] / 'training_history.csv').open(encoding='utf-8-sig') as f:
                epoch_times.extend(float(v['epoch_seconds']) for v in csv.DictReader(f))
        resources.append({'stage': stage, 'cell': cell, 'completed_fits': len(g),
                          'mean_mape_percent': statistics.mean(v['inner_holdout_mape_percent'] for v in g),
                          'mean_fit_seconds': statistics.mean(v['wall_time_seconds'] for v in g),
                          'mean_epoch_seconds': statistics.mean(epoch_times),
                          'mean_epochs_ran': statistics.mean(v['epochs_ran'] for v in g),
                          'decoder_params': g[0]['decoder_params'], 'active_params': g[0]['active_params'],
                          'total_params': g[0]['total_params'],
                          'max_vram_mb': max(v['peak_vram_bytes'] for v in g) / 1024**2})
    cwrite(OUT / 'DOMAIN_RESULTS.csv', domains)
    cwrite(OUT / 'RESOURCE_SUMMARY.csv', resources)
    cwrite(OUT / 'HORIZON_RESULTS.csv', horizons)
    cwrite(OUT / 'SELECTED_DECODER_DIAGNOSTICS.csv', diagnostics)
    pairs = [paired(rows, a, b, 'screen') for a, b in [('D1', 'D0'), ('D2', 'D0'), ('D3', 'D0'), ('D1', 'D3'), ('D2', 'D3'), ('D2', 'D1')]]
    rev = ROOT / 'configs/N39_REVISION_LOCK.json'
    if rev.exists():
        locked = json.loads(rev.read_text())
        pairs += [paired(rows, locked['candidate'], c, 'revision') for c in ['D0', locked['matched_control']]]
    cwrite(OUT / 'PAIRED_COMPARISONS.csv', pairs)
    rule = json.loads(LOCK.read_text())['expansion_rule']
    decisions = {cell: gate(paired(rows, cell, 'D0', 'screen'), paired(rows, cell, 'D3', 'screen'), rule)
                 for cell in ['D1', 'D2']}
    jwrite(OUT / 'SCREEN_DECISION.json', {'actual_fits': len([r for r in rows if r['stage'] == 'screen']),
                                        'candidate_gates': decisions, 'ranking': sorted(
                                            [r for r in resources if r['stage'] == 'screen'], key=lambda r: r['mean_mape_percent'])})
    print(json.dumps({'actual_completed_fits': len(rows), 'resource_summary': resources,
                      'comparisons': pairs, 'screen_gates': decisions}), flush=True)


if __name__ == '__main__':
    main()
