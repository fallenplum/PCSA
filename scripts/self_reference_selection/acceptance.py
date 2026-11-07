"""Finite source-only GPU fidelity and dependence checks, with zero updates."""
import sys
import time
import numpy as np
import torch
from . import common as c
from .model import build, selection_kernel
from .views import physical_cell, scalers, construct_views, reference_scale
from .diagnostic import scaled_details, compare_details, comparable_reference
from .evaluate import math_flags, load_archive
from scripts.common_flow_state_encoder_factorial.model import build as original_build
from scripts.signal_only_4lodo_epo.model import parameter_hash


def project_modules():
    result = {}
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        from pathlib import Path
        path = Path(filename).resolve()
        if path.suffix == '.py' and path.is_file() and path.is_relative_to(c.ROOT.resolve()):
            result[path.relative_to(c.ROOT.resolve()).as_posix()] = c.sha(path)
    return result


def run(device='cuda:0'):
    math_flags()
    began = time.perf_counter()
    initializations = {}
    for arm in c.NEW_ARMS:
        for seed in c.SEEDS:
            network, metadata = build(arm, seed, require_canonical=True)
            assert all(p.requires_grad for p in network.parameters())
            initializations[arm + '/' + str(seed)] = metadata
    rows = []
    restored = []
    for fold in c.FOLDS:
        pack = c.load_data(fold, 'val', include_aux_anchors=False)
        indices = c.subset_indices(pack['ids'], 8)
        physical, mask = zip(*(physical_cell(pack['ids'][i]) for i in indices))
        physical, mask = np.stack(physical), np.stack(mask)
        old, ref = scalers(fold)
        R, N, _ = construct_views(physical, mask, old, ref)
        np.testing.assert_array_equal(R, pack['raw'][indices])
        np.testing.assert_array_equal(N, pack['reference'][indices])
        # A single actual source cell exercises forward/gradient equivalence.
        if fold == c.FOLDS[0]:
            network, metadata = build('PM16', c.SEEDS[0])
            original, _ = original_build('PM16', c.SEEDS[0], require_canonical=False)
            original.load_state_dict(network.state_dict(), strict=True)
            network, original = network.to(device).train(), original.to(device).train()
            inputs = dict(raw=torch.tensor(R[:1], device=device), point_mask=torch.tensor(mask[:1], device=device), cutoff=40)
            cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
            a = original(**inputs)
            (a['queries'].square().mean()+a['anchor'].square().mean()).backward()
            after_cpu, after_cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
            torch.set_rng_state(cpu_state);torch.cuda.set_rng_state(cuda_state)
            b = network(**inputs, reference=torch.tensor(N[:1], device=device))
            (b['queries'].square().mean()+b['anchor'].square().mean()).backward()
            torch.testing.assert_close(a['queries'], b['queries'], atol=0, rtol=0)
            assert torch.equal(after_cpu, torch.get_rng_state()) and torch.equal(after_cuda, torch.cuda.get_rng_state())
            for (name, p), (other_name, q) in zip(original.named_parameters(), network.named_parameters()):
                assert name == other_name
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
            del original, network
            # All branches receive supervision through actual nonzero N inputs.
            gradient_rows = []
            for arm in c.NEW_ARMS:
                network, _ = build(arm, c.SEEDS[0]);network = network.to(device).eval()
                out = network(**inputs, reference=torch.tensor(N[:1], device=device))
                (out['queries'].square().mean()+out['anchor'].square().mean()).backward()
                missing = [name for name,p in network.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
                assert not missing, (arm, missing)
                gradient_rows.append(dict(arm=arm, all_parameter_tensors_finite_gradient=True,
                    total_trainable_parameters=sum(p.numel() for p in network.parameters()),
                    local_projection_gradient_norm=float(network.local.mixer.in_proj.weight.grad.norm())))
                del network
        # All eight original selected models, bounded deterministic source subset.
        for seed in c.SEEDS:
            unit = next(u for u in c.units() if u['arm']=='PM16' and u['fold']==fold and u['seed']==seed)
            binding = c.base_binding(unit)
            assert c.sha(binding['selected_path']) == binding['selected_checkpoint_sha256']
            network, _ = build('PM16', seed)
            checkpoint = torch.load(binding['selected_path'], map_location='cpu', weights_only=False)
            network.load_state_dict(checkpoint['model'], strict=True)
            network = network.to(device).eval()
            reference = load_archive(binding['source_archive'])
            parts = {}
            for scale in c.SCALES:
                pieces = []
                for i in range(len(physical)):
                    detail, _ = scaled_details(network, physical[i:i+1], mask[i:i+1], old, ref, scale)
                    pieces.append(detail)
                parts[scale] = {key:(pieces[0][key] if key=='A' else np.concatenate([p[key] for p in pieces])) for key in pieces[0]}
            np.testing.assert_allclose(parts[1.]['queries'], reference['queries'][indices], atol=2e-6, rtol=1e-5)
            restored.append(dict(fold=fold, seed=seed,
                maximum_encoded_difference=float(np.abs(parts[1.]['queries']-reference['queries'][indices]).max()),
                selected_checkpoint_sha256=binding['selected_checkpoint_sha256']))
            for scale in c.SCALES:
                eligible, _, _ = comparable_reference(physical, mask, scale)
                rows.append(dict(fold=fold, seed=seed, scale=scale, cells=len(indices),
                                 sensitivity=compare_details(parts[1.], parts[scale], eligible)))
            del network
        # Untrained SR111 mathematical check uses the same physical cells.
        network, _ = build('SR-111', c.SEEDS[0]);network=network.to(device).eval()
        baseline, _ = scaled_details(network, physical[:1], mask[:1], old, ref, 1.)
        invariance = []
        for scale in (.5, 2.):
            changed, _ = scaled_details(network, physical[:1], mask[:1], old, ref, scale)
            result = compare_details(baseline, changed, np.ones(1, bool))
            for key in ('delta','B','C','kernel'):
                assert result[key]['maximum_absolute_entry'] <= 2e-5
            invariance.append(dict(scale=scale, result=result))
        only_I, _ = scaled_details(network, physical[:1], mask[:1], old, ref, 2., current_only=True)
        # This is explicitly a non-target transformation with no invariance assertion.
        rows.append(dict(fold=fold, arm='SR-111', common_scale_checks=invariance,
                         current_only_sensitivity=compare_details(baseline, only_I, np.ones(1,bool))))
        network.capture_selection=False
        for cutoff in (40,60,80,100):
            with torch.no_grad():
                before=network.forward_physical(physical[:1],mask[:1],old,ref,cutoff=cutoff)
                changed=physical[:1].copy();changed[:,cutoff:]=np.nan
                after=network.forward_physical(changed,mask[:1],old,ref,cutoff=cutoff)
                torch.testing.assert_close(before['queries'],after['queries'],atol=0,rtol=0)
        changed=physical[0].copy();changed[20:,...,2]*=100
        assert reference_scale(changed,mask[0])==reference_scale(physical[0],mask[0])
        del network
    for u in c.units():
        if u['action']=='new_train':
            initializations[u['name']]=initializations[u['arm']+'/'+str(u['seed'])]
    result = dict(status='PASS', optimizer_updates=0, target_arrays_read=0,
        sr000_exact_forward_gradient_rng_restore=True,
        original_selected_source_replays=restored,
        source_sensitivity_rows=rows, gradient_checks=gradient_rows,
        initializations=initializations, shared_trainable_weights=True,
        invalid_inputs_cleared_before_operations=True,
        reference_records_1_to_20_only=True, cutoff_nan_isolation=True,
        local_kernel_semantics='causal_signed_linear_mixing;not_probability',
        restore_atol=2e-6, restore_rtol=1e-5, branch_invariance_absolute_tolerance=2e-5,
        loaded_project_modules_sha256=project_modules(), seconds=time.perf_counter()-began)
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',result)
    print('SR_FINITE_GPU_ACCEPTANCE_PASS',len(initializations),flush=True)
    return result
