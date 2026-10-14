"""Freeze N40 before training; synthetic checks are not forecasting evidence."""
from n40_common import *
import platform, time


def main():
    assert not LOCK.exists(), 'N40_LOCK_ALREADY_EXISTS'
    torch.set_num_threads(4)
    inherited = json.loads((ROOT / 'configs/N39_REVISION_LOCK.json').read_text())
    confirmation = json.loads((ROOT / 'configs/N39_CONFIRMATION_LOCK.json').read_text())
    contracts = confirmation['source_contracts']
    folds = []
    for outer in sorted({v['task']['outer_fold'] for v in contracts.values()}):
        path = ROOT / 'cache/fold_corpora' / f'{outer}.npz'
        expected = next(v['corpus_sha256'] for v in contracts.values() if v['task']['outer_fold'] == outer)
        assert sha(path) == expected
        folds.append({'outer': outer, 'sha256': expected, 'bytes': path.stat().st_size})
    capacities, shared, equivalence, hashes = {}, {}, {}, {}
    generator = torch.Generator().manual_seed(40000)
    x = torch.randn(2,100,4,300, generator=generator)
    physical = torch.randn(2,100,3, generator=generator)
    mask = torch.ones(2,100,dtype=torch.bool); mask[1,:3] = False
    anchor = torch.ones(2)
    reference = None
    for cell in ('E0','E1','E2','E3','E4','E5'):
        model, _, h = build(cell, 2024, torch.device('cpu'))
        model.eval()
        with torch.no_grad():
            prediction, _ = model(x,physical,mask,anchor)
        assert prediction.shape == (2,128) and torch.isfinite(prediction).all()
        if reference is None:
            reference = prediction
        assert torch.equal(reference, prediction), ('ZERO_START_EQUIVALENCE_FAILED', cell)
        equivalence[cell] = float((reference-prediction).abs().max())
        model.train(); prediction,_ = model(x,physical,mask,anchor)
        prediction.square().mean().backward()
        capacities[cell] = {'total_params':sum(p.numel() for p in model.parameters()),
            'active_params':sum(p.numel() for p in model.parameters() if p.grad is not None),
            'decoder_params':sum(p.numel() for p in model.base.direct_head.parameters()),
            'encoder_params':sum(p.numel() for p in model.base.cycle_encoder.parameters())}
        shared[cell], hashes[cell] = h, thash(model.state_dict())
    assert len(set(shared.values())) == 1
    for control in ('E3','E5'):
        assert abs(capacities[control]['decoder_params']-capacities['E4']['decoder_params']) / capacities['E4']['decoder_params'] < .005
    sources = dict(inherited['source_code_sha256'])
    sources['scripts/n39_corrected_metrics.py'] = sha(ROOT / 'scripts/n39_corrected_metrics.py')
    for path in ['scripts/n40_common.py','scripts/run_n40.py','scripts/prepare_n40.py',
                 'src/models/n40_adaptive_refinement/__init__.py','src/models/n40_adaptive_refinement/model.py']:
        sources[path] = sha(ROOT / path)
    lock = {k: inherited[k] for k in ('tasks','extra_source_internal_tasks','training','prediction','confirmation_seeds')}
    lock.update(protocol='N40_PREFIX_CONDITIONED_ADAPTIVE_REFINEMENT_V1',
        parent_pcsa_head='28aa19822b3979e244eb6243edcd6ac1f21d13c8', created_at_unix=time.time(),
        cells=['E0','E1','E2','E3','E4','E5'],screen_seed=2024,
        source_contracts=contracts, fold_arrays=folds, capacity=capacities,
        full_initial_hashes=hashes, shared_initial_encoder_history_hashes=shared,
        zero_start_max_error=equivalence,
        architecture={'coarse':'exact original SADT direct 128->256->128',
            'joint':'exact N39 D1R components; implicit width96 and one future MHA block',
            'MLP':'exact N39 D3R correction 256->256->243->128',
            'E3_route':'two learned global logits; constant across batteries and horizons',
            'E4_route':'softmax(Linear8->2(tanh(Linear128->8(p)+Linear3->8(tau))))',
            'route_feature_generation':'bounded channel FiLM before future attention and before MLP GELU',
            'feature_modulation_bound':.1,'router_hidden':8,
            'single_branch_control':'[p,coarse] 256->384->433->128',
            'correction_readout_initialization':'zero; route logits initially zero',
            'route_inputs':['observed history pooled representation','fixed future coordinates'],
            'forbidden_router_inputs':['dataset ID','future SOH','EOL','held-out domain labels']},
        expansion_rule={'candidate':'E4','mean_gain_vs_E0_pp':.05,
            'positive_domains_vs_E0':3,'worst_gain_vs_E0_pp':-.25,
            'strong_controls':['E1','E2','E3','E5'],
            'mean_gain_vs_each_strong_control_pp':.03,'positive_domains_vs_each_control':3,
            'rule':'All conditions must pass; original four tasks and all results remain in reporting.'},
        revision_rule={'maximum_rounds':1,'requirement':'Freeze after all24 first fits; include matched static and single controls; original prediction loss unchanged.'},
        baseline_reproduction={'cells':{'E0':'D0','E1':'D1R','E2':'D3R'},
            'required_exact_selected_state':True,'mape_tolerance_pp':1e-6},
        old_results_modified=False,outer_test_for_screening=False,
        source_code_sha256=sources,
        environment={'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
            'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0)})
    jwrite(LOCK,lock)
    print(json.dumps({'status':'READY_FOR_TRAINING','capacity':capacities,
        'zero_start_max_error':equivalence,'lock_sha256':sha(LOCK)}),flush=True)


if __name__ == '__main__':
    main()
