"""Confirm fixed decoders, then add domains only if seed stability passes."""
from n39_common import *
from run_n39_revision import build as revision_build
from summarize_n39 import collect, paired, gate
import run_n39 as engine
import shutil


def build_confirmed(cell, s, device):
    return revision_build(cell, s, device) if cell in ('D1R', 'D3R') else build(cell, s, device)


def main():
    torch.set_num_threads(4)
    confirmation_path = ROOT / 'configs/N39_CONFIRMATION_LOCK.json'
    lock = json.loads(confirmation_path.read_text())
    for p, h in lock['source_code_sha256'].items():
        assert sha(ROOT / p) == h, ('SOURCE_CHANGED', p)
    assert json.loads((OUT / 'revision/DONE.json').read_text())['fits'] == 8
    rows = collect()
    revision_gate = gate(paired(rows, 'D1R', 'D0', 'revision'), paired(rows, 'D1R', 'D3R', 'revision'), lock['expansion_rule'])
    cells = list(lock['base_cells'])
    if revision_gate['passes']:
        cells += lock['optional_revision_cells']
    selection_path = OUT / 'CONFIRMATION_SELECTION.json'
    selected = {'cells': cells, 'revision_gate': revision_gate, 'lock_sha256': sha(confirmation_path)}
    if selection_path.exists():
        assert json.loads(selection_path.read_text()) == selected
    else:
        jwrite(selection_path, selected)
    engine.LOCK, engine.build = confirmation_path, build_confirmed
    complete = []
    for task in lock['tasks']:
        for s in lock['new_confirmation_seeds']:
            for cell in cells:
                complete.append(engine.fit(task, cell, s, torch.device('cuda'), 'confirmation', lock))
                cwrite(OUT / 'confirmation/ALL_METRICS.csv', complete)
                jwrite(OUT / 'STATUS.json', {'status': 'RUNNING', 'stage': 'confirmation', 'completed_fits': len(complete),
                                            'planned_fits': len(lock['tasks'])*len(lock['new_confirmation_seeds'])*len(cells)})
    jwrite(OUT / 'confirmation/DONE.json', {'status': 'COMPLETE', 'fits': len(complete), 'lock_sha256': sha(confirmation_path)})
    confirmed_rows = [r for r in collect() if r['stage'] in ('screen', 'confirmation') and r['cell'] in ('D0', 'D3')]
    compare = paired(confirmed_rows, 'D3', 'D0')
    rule = lock['extra_domain_gate']
    checks = {'mean_gain': compare['mean_gain_pp'] >= rule['mean_gain_vs_D0_pp'],
              'positive_domains': compare['positive_domains'] >= rule['positive_domains'],
              'positive_seed_means': compare['positive_seed_means'] >= rule['positive_seed_means'],
              'worst_domain': compare['worst_domain_gain_pp'] >= rule['worst_domain_gain_pp']}
    jwrite(OUT / 'EXTRA_DOMAIN_GATE.json', {'passes': all(checks.values()), 'checks': checks, 'three_seed_D3_vs_D0': compare})
    extra = []
    if all(checks.values()):
        source = Path(lock['extra_UL_PUR_cache_source'])
        dest = ROOT / 'cache/fold_corpora/UL_PUR.npz'
        expected = next(v['sha256'] for v in lock['fold_arrays'] if v['outer'] == 'UL_PUR')
        if not dest.exists():
            assert sha(source) == expected
            shutil.copy2(source, dest)
        assert sha(dest) == expected
        for task in lock['extra_tasks']:
            for s in lock['seeds']:
                for cell in cells:
                    extra.append(engine.fit(task, cell, s, torch.device('cuda'), 'extra_domains', lock))
                    cwrite(OUT / 'extra_domains/ALL_METRICS.csv', extra)
                    jwrite(OUT / 'STATUS.json', {'status': 'RUNNING', 'stage': 'extra_domains', 'completed_fits': len(extra),
                                                'planned_fits': len(lock['extra_tasks'])*len(lock['seeds'])*len(cells)})
        jwrite(OUT / 'extra_domains/DONE.json', {'status': 'COMPLETE', 'fits': len(extra), 'lock_sha256': sha(confirmation_path)})
    jwrite(OUT / 'CONFIRMATION_DONE.json', {'status': 'COMPLETE', 'new_seed_fits': len(complete), 'extra_domain_fits': len(extra),
                                          'extra_domain_gate_passed': all(checks.values()), 'cells': cells})
    jwrite(OUT / 'STATUS.json', {'status': 'COMPLETE', 'stage': 'confirmation', 'new_seed_fits': len(complete),
                                'extra_domain_fits': len(extra), 'actual_completed_fits': len(collect())})


if __name__ == '__main__':
    main()
