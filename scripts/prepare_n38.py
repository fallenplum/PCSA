"""Minimal experiment setup: copy existing fold arrays and freeze four cells."""
from n38_common import *
import shutil, platform, time, subprocess


def main():
    torch.set_num_threads(4)
    contracts = json.loads((ROOT / 'configs/N36_LOCK.json').read_text())['source_contracts']
    copied = []
    for outer in sorted({t['outer_fold'] for t in TASKS}):
        source = PARENT / 'cache/fold_corpora' / f'{outer}.npz'
        dest = ROOT / 'cache/fold_corpora' / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(source, dest)
        expected = next(v['corpus_sha256'] for v in contracts.values() if v['task']['outer_fold'] == outer)
        assert sha(source) == sha(dest) == expected
        copied.append({'outer': outer, 'sha256': expected, 'bytes': dest.stat().st_size})
    capacities = {}
    common_hashes = {}
    x = torch.randn(2, 100, 4, 300)
    p = torch.randn(2, 100, 3)
    m = torch.ones(2, 100, dtype=torch.bool)
    m[1, :3] = False
    a = torch.ones(2)
    for cell in ('A0', 'A1', 'A2', 'A3'):
        model, initial, common = build(cell, 2024, torch.device('cpu'))
        q, reps = model(x, p, m, a)
        assert q.shape == (2, 128) and torch.isfinite(q).all()
        q.square().mean().backward()
        capacities[cell] = {'total_params': sum(v.numel() for v in model.parameters()),
            'active_params': sum(v.numel() for v in model.parameters() if v.grad is not None),
            'encoder_params': sum(v.numel() for v in model.base.cycle_encoder.parameters())}
        common_hashes[cell] = common
    assert len(set(common_hashes.values())) == 1
    assert abs(capacities['A2']['encoder_params'] - capacities['A3']['encoder_params']) / capacities['A2']['encoder_params'] < .005
    sources = ['scripts/n38_common.py', 'scripts/prepare_n38.py', 'scripts/run_n38.py',
               'src/models/n38_multiscale/__init__.py', 'src/models/n38_multiscale/model.py',
               'scripts/n35_common.py', 'scripts/n36_common.py',
               'scripts/run_n1a_input_attribution.py', 'scripts/run_n1_candidate_screen.py',
               'scripts/run_n32_local_cycle_attribution.py', 'scripts/run_n7_pretraining_audit.py',
               'scripts/run_n14_source_holdout_coordinates.py', 'src/models/n1_history_query/model.py']
    lock = {'protocol': 'N38_HIERARCHICAL_MULTISCALE_ENCODER_SCREEN_V1',
        'parent_pcsa_head': 'c4422c78fd9e4bc27bd4dc722094a0c14ad39894',
        'created_at_unix': time.time(), 'tasks': TASKS, 'screen_seed': 2024,
        'confirmation_seeds': [42, 2024, 3407],
        'extra_source_internal_tasks': [{'outer_fold': 'MATR', 'inner_holdout': 'HUST'},
                                        {'outer_fold': 'UL_PUR', 'inner_holdout': 'CALCE'}],
        'cells': ['A0', 'A1', 'A2', 'A3'],
        'architecture': {'width': 32, 'curve_blocks': 2, 'curve_kernels': [3, 7, 15],
                         'single_curve_kernels': [9, 9, 9], 'patch_bins': 8,
                         'cycle_scales': [1, 5, 20], 'single_cycle_scales': [1, 1, 1],
                         'cycle_kernel': 5, 'history_layers': 4, 'token_dim': 128},
        'training': {'optimizer': 'AdamW', 'lr': .0003, 'weight_decay': .0001,
                     'batch_size': 32, 'max_epochs': 40, 'patience': 10, 'clip': 1.,
                     'mixed_precision': 'CUDA autocast fp16 forward; fp32 loss',
                     'selection': 'source-validation dataset macro decoded full-future MAPE',
                     'prediction_loss': 'original masked query MSE', 'workers': 0},
        'prediction': {'K': 100, 'horizon': 5000, 'queries': 128,
                       'anchor': 'observed encoded SOH100', 'decode': '.8+.2*encoded',
                       'score': 'all valid future points at array indices 100:5000'},
        'source_contracts': contracts, 'fold_arrays': copied,
        'capacity': capacities, 'shared_initial_history_head_hashes': common_hashes,
        'expansion_rule': {'mean_gain_vs_A0_pp': .05, 'positive_domains': 3,
                           'worst_domain_gain_pp': -.25,
                           'A2_mean_gain_vs_A3_pp': .03, 'A2_positive_vs_A3': 3},
        'revision': 'At most one encoder revision, with its single-scale matched control, if initial cells fail; declare after full screen before revision fits.',
        'old_results_modified': False, 'outer_test_for_screening': False,
        'baseline_reproduction_tolerance_pp': 1e-6,
        'source_code_sha256': {p: sha(ROOT / p) for p in sources},
        'environment': {'python': sys.version, 'torch': torch.__version__,
                        'cuda': torch.version.cuda, 'platform': platform.platform(),
                        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    jwrite(LOCK, lock)
    print(json.dumps({'status': 'READY_FOR_TRAINING', 'capacity': capacities,
                      'lock_sha256': sha(LOCK), 'gpu': lock['environment']['gpu']}), flush=True)


if __name__ == '__main__':
    main()
