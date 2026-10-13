"""One targeted structural repair; reuse the original N38 training function."""
from n38_common import *
import run_n38 as train
from src.models.n38_multiscale.revision import RevisedModel
import argparse, time

REVISION = ROOT / 'configs/N38_REVISION_LOCK.json'


def build_revision(cell, s, device):
    if cell == 'A0':
        return build(cell, s, device)
    assert cell in ('A2R', 'A3R')
    prior.seed(s)
    base = prior.n7.build_base(device)
    initial = thash(base.state_dict())
    common = thash({k: v for k, v in base.state_dict().items()
                   if k.startswith(('position', 'history_blocks', 'history_norm', 'direct_head'))})
    rng = torch.get_rng_state()
    crng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    torch.manual_seed(s + 3800)
    model = RevisedModel(cell, base).to(device)
    torch.set_rng_state(rng)
    if crng is not None:
        torch.cuda.set_rng_state_all(crng)
    return model, initial, common


def freeze():
    assert not REVISION.exists()
    decision = json.loads((OUT / 'screen/SCREEN_DECISION.json').read_text())
    assert decision['complete'] and decision['A0_reproduced']
    torch.set_num_threads(4)
    x, p = torch.randn(2, 100, 4, 300), torch.randn(2, 100, 3)
    mask, anchor = torch.ones(2, 100, dtype=torch.bool), torch.ones(2)
    baseline, _, _ = build('A0', 2024, torch.device('cpu'))
    baseline.eval()
    with torch.no_grad():
        ref, _ = baseline(x, p, mask, anchor)
    capacities = {}
    for cell in ('A2R', 'A3R'):
        model, _, common = build_revision(cell, 2024, torch.device('cpu'))
        model.eval()
        with torch.no_grad():
            pred, _ = model(x, p, mask, anchor)
        assert torch.equal(ref, pred), (cell, float((ref - pred).abs().max()))
        pred_with_grad, _ = model(x, p, mask, anchor)
        pred_with_grad.square().mean().backward()
        capacities[cell] = {'total_params': sum(v.numel() for v in model.parameters()),
            'active_params': sum(v.numel() for v in model.parameters() if v.grad is not None),
            'encoder_params': sum(v.numel() for v in model.base.cycle_encoder.parameters()),
            'exact_A0_initial_predictions': True}
    assert abs(capacities['A2R']['encoder_params'] - capacities['A3R']['encoder_params']) / capacities['A2R']['encoder_params'] < .005
    files = ['scripts/run_n38_revision.py', 'src/models/n38_multiscale/revision.py']
    jwrite(REVISION, {'status': 'LOCKED_BEFORE_REVISION_FITS', 'created_at_unix': time.time(),
        'original_lock_sha256': sha(LOCK), 'completed_screen_decision_sha256': sha(OUT / 'screen/SCREEN_DECISION.json'),
        'cells': ['A2R', 'A3R'], 'seed': 2024, 'tasks': TASKS, 'capacity': capacities,
        'change': 'Keep exact original curve convolutions/pooling/projection; add zero-initialized encoder token correction from curve-local and cycle-pyramid interaction.',
        'unchanged': ['input', 'data', 'history Transformer', 'head', 'anchor', 'loss', 'optimizer', 'budget', 'selection', 'metrics'],
        'expansion_rule': {'mean_gain_vs_A0_pp': .05, 'positive_domains_vs_A0': 3,
                           'worst_gain_vs_A0_pp': -.25, 'mean_gain_vs_A3R_pp': .03,
                           'positive_domains_vs_A3R': 3},
        'new_source_code_sha256': {p: sha(ROOT / p) for p in files}, 'no_more_revisions': True})
    print(json.dumps({'status': 'REVISION_READY', 'capacity': capacities, 'revision_lock_sha256': sha(REVISION)}))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=[2024])
    parser.add_argument('--stage', default='revision')
    args = parser.parse_args()
    if args.freeze:
        freeze(); return
    torch.set_num_threads(4)
    rev = json.loads(REVISION.read_text()); lock = json.loads(LOCK.read_text())
    assert rev['original_lock_sha256'] == sha(LOCK)
    for p, h in {**lock['source_code_sha256'], **rev['new_source_code_sha256']}.items():
        assert sha(ROOT / p) == h, p
    lock['source_code_sha256'].update(rev['new_source_code_sha256'])
    train.build = build_revision
    rows = []
    for task in TASKS:
        for s in args.seeds:
            for cell in ('A2R', 'A3R'):
                rows.append(train.fit(task, cell, s, torch.device('cuda'), args.stage, lock))
                cwrite(OUT / args.stage / 'ALL_METRICS.csv', rows)
    jwrite(OUT / args.stage / 'DONE.json', {'status': 'COMPLETE', 'fits': len(rows),
        'original_lock_sha256': sha(LOCK), 'revision_lock_sha256': sha(REVISION)})


if __name__ == '__main__':
    main()
