import copy
import torch
import pytest
from src.models.m4_local_mixing import M4Model, VARIANTS, spec
from src.models.m1_state_audit import M1Model
from scripts.m0_common import set_seed, module_hash


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(4)
    set_seed(2024)


def inputs():
    return (torch.randn(2, 100, 4, 300, device="cuda"), torch.randn(2, 100, 3, device="cuda"),
            torch.ones(2, 100, dtype=torch.bool, device="cuda"), torch.randn(2, 100, device="cuda"))


def test_full_control_matches_original_official_reset():
    a = M1Model("R2_NO_SSM", {}).cuda().eval()
    set_seed(2024)
    b = M4Model("L1_B1_D1").cuda().eval()
    x = inputs()
    with torch.no_grad():
        ya, yb = a(*x).trajectory_queries, b(*x).trajectory_queries
    torch.testing.assert_close(ya, yb, atol=1e-5, rtol=1e-5)


def test_shared_initialization_rng_and_capacity():
    shared, rng, cuda_rng, counts = [], [], [], []
    for v in VARIANTS:
        set_seed(2024)
        m = M4Model(v)
        shared.append((module_hash(m.base.core.cycle_encoder), module_hash(m.base.core.direct_head),
                       m.base.core.position.detach().clone()))
        rng.append(torch.get_rng_state())
        cuda_rng.append(torch.cuda.get_rng_state_all())
        counts.append(sum(p.numel() for p in m.parameters() if p.requires_grad))
    for item in shared:
        assert item[:2] == shared[0][:2] and torch.equal(item[2], shared[0][2])
    assert all(torch.equal(r, rng[0]) for r in rng)
    assert all(all(torch.equal(a, b) for a, b in zip(r, cuda_rng[0])) for r in cuda_rng)
    assert max(abs(c / counts[0] - 1) for c in counts) < .01


@pytest.mark.parametrize("variant", VARIANTS)
def test_all_trainable_parameters_participate_amp_and_anchor(variant):
    m = M4Model(variant).cuda()
    x = inputs()
    with torch.autocast("cuda", dtype=torch.float16):
        out = m(*x)
        loss = out.trajectory_queries.float().square().mean()
    assert out.trajectory_queries.shape == (2, 128)
    assert m.full_trajectory(out).shape == (2, 5000)
    loss.backward()
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.abs().sum() > 0, name
    assert all(not b.mixer.A_log.requires_grad for b in m.base.mamba.blocks)
    # Only one direct addition of SOH100; the encoder does not consume prefix.
    m.eval()
    xx = list(x)
    xx[3] = x[3].clone()
    xx[3][:, 99] += .25
    with torch.no_grad():
        a, b = m(*x).trajectory_queries, m(*xx).trajectory_queries
    torch.testing.assert_close(b - a, torch.full_like(a, .25), atol=1e-6, rtol=0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_dependency_and_static_coefficients(variant):
    m = M4Model(variant).cuda().eval().base.mamba.blocks[0].mixer
    u = torch.randn(2, 100, 128, device="cuda")
    changed = u.clone()
    changed[:, 20] += 10
    nearby = u.clone()
    nearby[:, 49] += 10
    with torch.no_grad():
        a, far, near = m(u), m(changed), m(nearby)
        t1, t2 = m.terms(u), m.terms(torch.randn_like(u))
    assert torch.equal(a[:, 50], far[:, 50])
    if spec(variant)["local"]:
        assert not torch.allclose(a[:, 50], near[:, 50], atol=1e-7)
    else:
        assert torch.equal(a[:, 50], near[:, 50])
    if spec(variant)["bc"] == "static":
        assert torch.equal(t1[2], t2[2]) and torch.equal(t1[3], t2[3])
    if spec(variant)["delta"] == "static":
        assert torch.equal(t1[4], t2[4])
    else:
        assert not torch.equal(t1[4], t2[4])


def test_factorial_coefficient_signs_and_no_interaction_if_additive():
    from scripts.audit_m4_local_mixing import factorial_coefficients
    errors = {f"L{l}_B{b}_D{d}": 4 - .2*l - .1*b - .3*d for l in (0, 1) for b in (0, 1) for d in (0, 1)}
    coefs = factorial_coefficients()
    for k, expected in {"MAIN_LOCAL": .2, "MAIN_BC": .1, "MAIN_DELTA": .3,
                        "INTERACTION_LOCAL_BC": 0, "INTERACTION_LOCAL_DELTA": 0,
                        "INTERACTION_BC_DELTA": 0, "INTERACTION_THREE": 0}.items():
        assert abs(sum(errors[v] * w for v, w in coefs[k].items()) - expected) < 1e-12


def test_cooperative_interaction_is_positive():
    from scripts.audit_m4_local_mixing import factorial_coefficients
    errors = {f"L{l}_B{b}_D{d}": 4 - .2*l*b for l in (0, 1) for b in (0, 1) for d in (0, 1)}
    c = factorial_coefficients()["INTERACTION_LOCAL_BC"]
    assert abs(sum(errors[v]*w for v, w in c.items()) - .2) < 1e-12
