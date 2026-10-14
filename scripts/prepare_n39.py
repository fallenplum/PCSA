"""One setup pass: reuse four fixed corpora and freeze four decoder cells."""
from n39_common import *
import json, shutil, platform, time


def main():
    torch.set_num_threads(4)
    if LOCK.exists():
        raise RuntimeError('N39_LOCK_ALREADY_EXISTS; use reproduce_n39.py for a new checkout')
    inherited = json.loads((ROOT / 'configs/N38_MULTISCALE_ENCODER_LOCK.json').read_text())
    copied = []
    for outer in sorted({t['outer_fold'] for t in TASKS}):
        source = PARENT / 'cache/fold_corpora' / f'{outer}.npz'
        dest = ROOT / 'cache/fold_corpora' / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(source, dest)
        expected = next(v['corpus_sha256'] for v in inherited['source_contracts'].values()
                        if v['task']['outer_fold'] == outer)
        assert sha(source) == sha(dest) == expected
        copied.append({'outer': outer, 'sha256': expected, 'bytes': dest.stat().st_size})
    capacities, hashes = {}, {}
    x = torch.randn(2, 100, 4, 300)
    p = torch.randn(2, 100, 3)
    m = torch.ones(2, 100, dtype=torch.bool)
    m[1, :3] = False
    a = torch.ones(2)
    for cell in ('D0', 'D1', 'D2', 'D3'):
        model, initial, common = build(cell, 2024, torch.device('cpu'))
        y, _ = model(x, p, m, a)
        assert y.shape == (2, 128) and torch.isfinite(y).all()
        y.square().mean().backward()
        capacities[cell] = {
            'total_params': sum(v.numel() for v in model.parameters()),
            'active_params': sum(v.numel() for v in model.parameters() if v.grad is not None),
            'decoder_params': sum(v.numel() for v in model.base.direct_head.parameters()),
            'encoder_params': sum(v.numel() for v in model.base.cycle_encoder.parameters())}
        hashes[cell] = common
    assert len(set(hashes.values())) == 1
    assert abs(capacities['D2']['decoder_params'] - capacities['D3']['decoder_params']) / capacities['D2']['decoder_params'] < .005
    sources = ['scripts/n39_common.py', 'scripts/prepare_n39.py', 'scripts/run_n39.py',
               'src/models/n39_joint_decoder/__init__.py', 'src/models/n39_joint_decoder/model.py']
    sources += list(inherited['source_code_sha256'])
    lock = {
        'protocol': 'N39_JOINT_TRAJECTORY_DECODER_SCREEN_V1',
        'parent_pcsa_head': '0e68f5b09b566746fa3e5cf7047a4959acf293af',
        'created_at_unix': time.time(), 'tasks': TASKS, 'screen_seed': 2024,
        'confirmation_seeds': [42, 2024, 3407],
        'extra_source_internal_tasks': inherited['extra_source_internal_tasks'],
        'cells': ['D0', 'D1', 'D2', 'D3'],
        'architecture': {'encoder': 'unchanged SADT GlobalConv', 'history_layers': 4,
                        'history_width': 128, 'implicit_width': 96,
                        'coordinate_features': ['h/4900', '(h/4900)^2', 'log(1+h)/log(4901)'],
                        'history_conditioning': 'projected summary + shared history FiLM',
                        'joint_layers': 2, 'joint_heads': 4, 'joint_ffn': 192,
                        'D3_hidden_widths': [384, 359]},
        'training': inherited['training'], 'prediction': inherited['prediction'],
        'source_contracts': inherited['source_contracts'], 'fold_arrays': copied,
        'capacity': capacities, 'shared_initial_encoder_history_hashes': hashes,
        'expansion_rule': {'mean_gain_vs_D0_pp': .05, 'positive_domains': 3,
                           'worst_domain_gain_pp': -.25,
                           'mean_gain_vs_D3_pp': .03, 'positive_vs_D3': 3},
        'revision': 'At most one targeted revision of the best D1/D2 mechanistic candidate, plus a newly matched MLP control. Freeze design after all initial fits and before revision training.',
        'baseline_reproduction_tolerance_pp': 1e-6,
        'old_results_modified': False, 'outer_test_for_screening': False,
        'source_code_sha256': {q: sha(ROOT / q) for q in sorted(set(sources))},
        'environment': {'python': sys.version, 'torch': torch.__version__,
                        'cuda': torch.version.cuda, 'platform': platform.platform(),
                        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    jwrite(LOCK, lock)
    print(json.dumps({'status': 'READY_FOR_TRAINING', 'capacity': capacities,
                      'lock_sha256': sha(LOCK), 'gpu': lock['environment']['gpu']}), flush=True)


if __name__ == '__main__':
    main()
