import numpy as np
import pytest
import torch
from scipy.integrate import quad_vec
from scipy.linalg import expm

from scripts.signal_only_4lodo_epo.path import describe_prefix, describe_phase
from scripts.signal_only_4lodo_epo.model import (
    EPOBlock, MaskedMamba2, SignalOnlyMamba, antisymmetric_generators,
    build, coupled_affine_operator, parameter_hash, path_omega, unit_bounded,
)
from src.models.battery_mamba_prefix_future.model import serial_ssd_reference

torch.set_num_threads(2)


def _example():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(1, 100, 2, 150, 3)).cumsum(-2) * .02
    mask = np.ones(raw.shape[:-1], dtype=bool)
    path = describe_prefix(raw, mask)
    return (torch.tensor(raw, dtype=torch.float32), torch.tensor(mask),
            torch.tensor(path["features"], dtype=torch.float32), torch.tensor(path["mask"]))


def test_skew_generators_and_commutator_sign():
    torch.manual_seed(3)
    g = antisymmetric_generators(torch.randn(4, 3, 6, dtype=torch.float64))
    torch.testing.assert_close(g.transpose(-1, -2), -g)
    delta = torch.zeros(2, 3, dtype=torch.float64)
    area = torch.zeros(2, 3, dtype=torch.float64)
    area[:, 0] = .5
    omega = path_omega(delta, area, g)
    expected = .5*(g[:, 1]@g[:, 0] - g[:, 0]@g[:, 1])
    torch.testing.assert_close(omega, expected.expand(2, -1, -1, -1))
    torch.testing.assert_close(omega.transpose(-1, -2), -omega)
    epsilon = 1e-4
    ordered = torch.matrix_exp(epsilon*g[:, 1]) @ torch.matrix_exp(epsilon*g[:, 0])
    reversed_order = torch.matrix_exp(epsilon*g[:, 0]) @ torch.matrix_exp(epsilon*g[:, 1])
    torch.testing.assert_close((ordered-reversed_order)/epsilon**2, 2*expected, rtol=1e-3, atol=3e-3)


@pytest.mark.parametrize("q_value", [0., 1e-10, .03, 3.])
def test_augmented_exponential_vs_independent_quadrature(q_value):
    rng = np.random.default_rng(33)
    matrix = rng.normal(size=(4, 4)) * .3
    omega = matrix - matrix.T
    b = rng.normal(size=4)
    q = torch.tensor([q_value], dtype=torch.float64)
    transition, write = coupled_affine_operator(q, torch.tensor(omega[None]), torch.tensor(b[None]))
    m = omega - q_value*np.eye(4)
    expected_w = quad_vec(lambda s: expm((1-s)*m) @ (q_value*b), 0., 1., epsabs=1e-12)[0]
    np.testing.assert_allclose(transition.numpy()[0], expm(m), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(write.numpy()[0], expected_w, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.svd(transition.numpy()[0], compute_uv=False), np.exp(-q_value), atol=2e-12)


def test_random_state_bound_and_row_affine_composition():
    torch.manual_seed(77)
    state = torch.zeros(9, 4, 16, 4, dtype=torch.float64)
    for _ in range(23):
        q = torch.rand(9, 4, dtype=torch.float64)*3
        r = torch.randn(9, 4, 4, 4, dtype=torch.float64)
        omega = (r-r.transpose(-1,-2))*.4
        b = unit_bounded(torch.randn(9, 4, 4, dtype=torch.float64))
        x = unit_bounded(torch.randn(9, 4, 16, dtype=torch.float64))
        transition, write = coupled_affine_operator(q, omega, b)
        assert bool((torch.linalg.vector_norm(write, dim=-1) <= (1-torch.exp(-q))*torch.linalg.vector_norm(b, dim=-1) + 1e-12).all())
        updated = state@transition.transpose(-1,-2)+x[..., :, None]*write[..., None, :]
        assert bool((torch.linalg.matrix_norm(updated, ord="fro") <= 1+1e-12).all())
        if _:
            composed_t = transition @ prev_t
            composed_u = prev_u @ transition.transpose(-1,-2) + x[..., :, None]*write[..., None, :]
            torch.testing.assert_close(updated, older @ composed_t.transpose(-1,-2) + composed_u, atol=2e-12, rtol=2e-12)
        older, prev_t, prev_u = state, transition, x[..., :, None]*write[..., None, :]
        state = updated


def test_masked_epo_invalid_and_static_are_identity():
    torch.manual_seed(42)
    block = EPOBlock("B3").double().eval()
    value = torch.randn(3, 7, 64, dtype=torch.float64)
    descriptors = torch.randn(3, 7, 16, dtype=torch.float64)*.1
    descriptors[..., -1] = 1.
    descriptors[:, 3, 9:] = 0.  # valid static token: absolute part remains
    valid = torch.ones(3, 7, dtype=torch.bool)
    valid[:, 5] = False
    descriptors[:, 5] = 0.
    result, states, q = block(value, valid, descriptors, return_states=True)
    torch.testing.assert_close(states[:, 3], states[:, 2], atol=0., rtol=0.)
    torch.testing.assert_close(states[:, 5], states[:, 4], atol=0., rtol=0.)
    assert bool((q[:, 3] == 0).all()) and bool((result[:, 5] == 0).all())
    assert bool((torch.linalg.matrix_norm(states, ord="fro") <= 1+1e-12).all())


def test_invalid_descriptor_nan_is_sanitized_before_backward():
    torch.manual_seed(15)
    block = EPOBlock("B3").double()
    value = torch.randn(2, 5, 64, dtype=torch.float64)
    descriptors = torch.randn(2, 5, 16, dtype=torch.float64)*.1
    descriptors[..., -1] = .4
    valid = torch.ones(2, 5, dtype=torch.bool)
    valid[:, 2] = False
    descriptors[:, 2] = float("nan")
    output = block(value, valid, descriptors)
    assert bool(torch.isfinite(output).all())
    output.square().mean().backward()
    for name, parameter in block.named_parameters():
        assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), name


def test_B3_B4_same_initial_parameters_and_B2_minus72():
    b3, s3 = build("B3", 42)
    b4, s4 = build("B4", 42)
    b2, s2 = build("B2", 42)
    assert s3["initial_state_sha256"] == s4["initial_state_sha256"]
    assert s3["parameters"] - s2["parameters"] == 72
    for name, value in b3.state_dict().items():
        torch.testing.assert_close(value, b4.state_dict()[name], atol=0., rtol=0.)
        if name != "local.generator_entries":
            torch.testing.assert_close(value, b2.state_dict()[name], atol=0., rtol=0.)
    for arm in ("B0", "B1", "B2"):
        model, spec = build(arm, 42)
        assert spec["head_initial_sha256"] == s3["head_initial_sha256"]
        assert spec["history_initial_sha256"] == s3["history_initial_sha256"]


@pytest.mark.parametrize("arm", ["B0", "B1", "B2", "B3", "B4"])
def test_full_model_finite_shape_and_learned_boundary(arm):
    model = SignalOnlyMamba(arm, 42).eval()
    raw, mask, features, path_mask = _example()
    with torch.no_grad():
        output = model(raw, mask, features, path_mask, torch.tensor([100., 101., 5000.]))
        prediction, anchor = output["queries"], output["anchor"]
    assert prediction.shape == (1, 3) and anchor.shape == (1,)
    assert bool(torch.isfinite(prediction).all())
    torch.testing.assert_close(prediction[:, 0], anchor, atol=0., rtol=0.)


def test_path_output_collinear_insertion_invariance():
    rng = np.random.default_rng(11)
    points = rng.normal(size=(5, 3)).cumsum(0)
    refined = np.vstack([p + f*(q-p) for p, q in zip(points[:-1], points[1:]) for f in (0., .3, .8)] + [points[-1]])
    a = describe_phase(points, np.ones(len(points), dtype=bool))
    b = describe_phase(refined, np.ones(len(refined), dtype=bool))
    model = SignalOnlyMamba("B3", 42).double().eval()
    features_a = torch.tensor(a["features"]).reshape(1,1,1,15,16).expand(1,100,2,-1,-1)
    features_b = torch.tensor(b["features"]).reshape(1,1,1,15,16).expand(1,100,2,-1,-1)
    valid = torch.ones(1,100,2,15, dtype=torch.bool)
    raw_a = torch.zeros(1,100,2,150,3,dtype=torch.float64)
    raw_b = torch.zeros_like(raw_a)
    mask_a = torch.zeros(raw_a.shape[:-1],dtype=torch.bool)
    mask_b = torch.zeros_like(mask_a)
    raw_a[..., :len(points), :] = torch.tensor(points)
    raw_b[..., :len(refined), :] = torch.tensor(refined)
    mask_a[..., :len(points)] = True
    mask_b[..., :len(refined)] = True
    with torch.no_grad():
        za, _, _ = model.encode_prefix(raw_a,mask_a,features_a,valid)
        zb, _, _ = model.encode_prefix(raw_b,mask_b,features_b,valid)
        out_a = model(raw_a,mask_a,features_a,valid)
        out_b = model(raw_b,mask_b,features_b,valid)
    torch.testing.assert_close(za,zb,atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(out_a["queries"],out_b["queries"],atol=1e-11,rtol=1e-11)


def test_gradients_reach_expected_parameters_after_zero_readout_update():
    torch.manual_seed(40)
    model = SignalOnlyMamba("B3",42).train()
    raw, mask, features, path_mask = _example()
    # Pure synthetic updates only; no real train/validation battery is used.
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4)
    seen = set()
    for _ in range(3):
        optimizer.zero_grad()
        output = model(raw,mask,features,path_mask,torch.tensor([101.,401.,1501.]))
        prediction, anchor = output["queries"], output["anchor"]
        loss = (prediction-torch.tensor([[.9,.8,.6]])).square().mean()+(anchor-.92).square().mean()
        loss.backward()
        for name,parameter in model.named_parameters():
            assert parameter.grad is not None, name
            assert bool(torch.isfinite(parameter.grad).all()),name
            if bool((parameter.grad != 0).any()):
                seen.add(name)
        optimizer.step()
    assert seen == set(dict(model.named_parameters())), sorted(set(dict(model.named_parameters()))-seen)


def test_checkpoint_restore_matches_independent_model():
    model = SignalOnlyMamba("B4",42).eval()
    restored = SignalOnlyMamba("B4",999).eval()
    restored.load_state_dict(model.state_dict())
    raw,mask,features,path_mask = _example()
    with torch.no_grad():
        out_a = model(raw,mask,features,path_mask)
        out_b = restored(raw,mask,features,path_mask)
        a,anchor_a = out_a["queries"], out_a["anchor"]
        b,anchor_b = out_b["queries"], out_b["anchor"]
    torch.testing.assert_close(a,b,atol=0.,rtol=0.)
    torch.testing.assert_close(anchor_a,anchor_b,atol=0.,rtol=0.)
    assert parameter_hash(model) == parameter_hash(restored)


def test_masked_mamba_matches_explicit_ssd_recurrence():
    torch.manual_seed(13)
    block=MaskedMamba2(d_model=64,d_state=4,expand=1,headdim=16).double().eval()
    value=torch.randn(2,8,64,dtype=torch.float64)
    valid=torch.ones(2,8,dtype=torch.bool)
    valid[:,3]=False
    with torch.no_grad():
        u=torch.where(valid[...,None],value,0.)
        z,xbc,dt=torch.split(block.in_proj(u),[64,72,4],-1)
        xbc=torch.nn.functional.silu(block.conv1d(xbc.transpose(1,2))[:,:,:8].transpose(1,2))
        xbc=torch.where(valid[...,None],xbc,0.)
        x,b,c=torch.split(xbc,[64,4,4],-1)
        delta=torch.where(valid[...,None],torch.nn.functional.softplus(dt+block.dt_bias),0.)
        output=serial_ssd_reference(x.reshape(2,8,4,16),delta,-block.A_log.exp(),b,c,block.D)
        expected=block.out_proj(block.norm(output.reshape(2,8,64),z))
        expected=torch.where(valid[...,None],expected,0.)
        actual=block(value,valid)
    torch.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-10)


def test_missing_nan_does_not_enter_model_and_static_differs_from_missing():
    model=SignalOnlyMamba("B3",42).eval()
    raw=torch.full((1,100,2,150,3),float("nan"))
    mask=torch.zeros(raw.shape[:-1],dtype=torch.bool)
    features=torch.zeros(1,100,2,1,16)
    path_mask=torch.zeros(1,100,2,1,dtype=torch.bool)
    with torch.no_grad():
        output=model(raw,mask,features,path_mask)
        pred,anchor=output["queries"],output["anchor"]
    assert bool(torch.isfinite(pred).all()) and bool(torch.isfinite(anchor).all())
    raw[:,:,0,:,]=2.
    mask[:,:,0,:]=True
    features[:,:,0,0,:9]=2.
    path_mask[:,:,0,0]=True
    with torch.no_grad():
        z_static,_,_=model.encode_prefix(raw,mask,features,path_mask)
        z_missing,_,_=model.encode_prefix(torch.full_like(raw,float("nan")),torch.zeros_like(mask),torch.zeros_like(features),torch.zeros_like(path_mask))
    assert not torch.allclose(z_static,z_missing)
