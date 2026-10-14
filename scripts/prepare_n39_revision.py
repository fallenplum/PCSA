"""Freeze the one permitted optimization after the full initial screen."""
from n39_common import *
from summarize_n39 import collect, paired
from run_n39_revision import build as revised_build
import time


def main():
    torch.set_num_threads(4)
    revision_path = ROOT / 'configs/N39_REVISION_LOCK.json'
    assert not revision_path.exists(), 'ONLY_ONE_REVISION_ALLOWED'
    rows = collect()
    assert len([r for r in rows if r['stage'] == 'screen']) == 16
    initial = json.loads(LOCK.read_text())
    means = {c: np.mean([r['inner_holdout_mape_percent'] for r in rows if r['cell'] == c]) for c in ['D0', 'D1', 'D2', 'D3']}
    assert means['D1'] < means['D2'], 'This revision is specified for the actual best mechanistic candidate D1'
    x = torch.randn(2, 100, 4, 300); p = torch.randn(2, 100, 3)
    mask = torch.ones(2, 100, dtype=torch.bool); mask[1, :3] = False
    anchor = torch.ones(2)
    original, _, _ = build('D0', 2024, torch.device('cpu'))
    original.eval()
    with torch.no_grad():
        reference, _ = original(x, p, mask, anchor)
    capacities, equivalence, common = {}, {}, {}
    for cell in ['D1R', 'D3R']:
        model, _, h = revised_build(cell, 2024, torch.device('cpu'))
        model.eval()
        with torch.no_grad():
            pred, _ = model(x, p, mask, anchor)
        assert torch.equal(reference, pred), 'ZERO_START_BASELINE_EQUIVALENCE_FAILED'
        equivalence[cell] = float((pred-reference).abs().max())
        model.train(); pred, _ = model(x, p, mask, anchor); pred.square().mean().backward()
        capacities[cell] = {'total_params': sum(v.numel() for v in model.parameters()),
            'active_params': sum(v.numel() for v in model.parameters() if v.grad is not None),
            'decoder_params': sum(v.numel() for v in model.base.direct_head.parameters()),
            'encoder_params': sum(v.numel() for v in model.base.cycle_encoder.parameters())}
        common[cell] = h
    assert len(set(common.values())) == 1
    assert abs(capacities['D1R']['decoder_params']-capacities['D3R']['decoder_params'])/capacities['D1R']['decoder_params'] < .005
    sources = dict(initial['source_code_sha256'])
    for path in ['src/models/n39_joint_decoder/revision.py', 'scripts/prepare_n39_revision.py', 'scripts/run_n39_revision.py']:
        sources[path] = sha(ROOT / path)
    lock = {k: initial[k] for k in ['parent_pcsa_head', 'tasks', 'training', 'prediction', 'fold_arrays', 'source_contracts', 'expansion_rule', 'confirmation_seeds', 'extra_source_internal_tasks']}
    lock.update(protocol='N39_SINGLE_COARSE_JOINT_REFINEMENT_V1', created_at_unix=time.time(),
        screen_lock_sha256=sha(LOCK), revision_round=1, candidate='D1R', matched_control='D3R', cells=['D1R', 'D3R'],
        selected_mechanistic_parent='D1', actual_initial_mean_mape=means,
        rationale='D1 is the better implicit/joint candidate but whole-head replacement is worse than D0. Retain exact global D0 head; condition shared nonlinear future tokens on its coarse trajectory and adjacent changes; use only one future interaction block and a zero-initialized correction readout.',
        architecture={'coarse': 'exact original SADT direct 128->256->128', 'implicit_width': 96,
                      'trajectory_preview': '[coarse_q, coarse_q-coarse_left, coarse_right-coarse_q]',
                      'preview_projection': '3->96', 'joint_blocks': 1, 'joint_heads': 4,
                      'correction_initialization': 'all-zero final linear weight and bias',
                      'matched_correction': '[p,coarse] 256->256->243->128; zero final layer'},
        capacity=capacities, initialization_prediction_max_abs=equivalence,
        shared_initial_encoder_history_hashes=common, source_code_sha256=sources,
        comparison_to_N31='No low-rank basis or smoothing penalty. The correction operates on all 128 nonlinear nodes with trajectory-conditioned future self-attention. Baseline preservation alone is an engineering choice, not a novelty claim.',
        old_results_modified=False, outer_test_for_screening=False)
    jwrite(revision_path, lock)
    print(json.dumps({'status': 'REVISION_FROZEN', 'capacity': capacities, 'exact_zero_start': equivalence,
                      'lock_sha256': sha(revision_path)}), flush=True)


if __name__ == '__main__':
    main()
