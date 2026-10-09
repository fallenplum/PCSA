import torch
import pytest
from src.models.m5_local_gating import M5Model, VARIANTS, spec
from src.models.m4_local_mixing import M4Model
from scripts.m0_common import set_seed, module_hash


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(4)
    set_seed(2024)


def inputs():
    return (torch.randn(2, 100, 4, 300, device="cuda"), torch.randn(2, 100, 3, device="cuda"),
            torch.ones(2, 100, dtype=torch.bool, device="cuda"), torch.randn(2, 100, device="cuda"))


@pytest.mark.parametrize("variant,old", [("A", "L1_B1_D1"), ("B", "L0_B1_D1")])
def test_gate_on_exactly_matches_m4(variant, old):
    a = M4Model(old).cuda().eval()
    set_seed(2024)
    b = M5Model(variant).cuda().eval()
    assert module_hash(a.base) == module_hash(b.base)
    x = inputs()
    with torch.no_grad():
        torch.testing.assert_close(a(*x).trajectory_queries, b(*x).trajectory_queries, atol=0, rtol=0)


@pytest.mark.parametrize("seed", [2024, 42, 3407])
def test_shared_initialization_rng_capacity_and_active_rows(seed):
    models, cpu_rng, cuda_rng = [], [], []
    for v in VARIANTS:
        set_seed(seed)
        before = torch.cuda.get_rng_state_all()
        m = M5Model(v)
        after = torch.cuda.get_rng_state_all()
        assert all(torch.equal(a, b) for a, b in zip(before, after))
        models.append(m)
        cpu_rng.append(torch.get_rng_state())
        cuda_rng.append(after)
    assert all(torch.equal(x, cpu_rng[0]) for x in cpu_rng)
    assert all(all(torch.equal(a, b) for a, b in zip(x, cuda_rng[0])) for x in cuda_rng)
    counts = [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in models]
    assert counts == [631424, 630912, 631424, 630912]
    for m in models:
        assert module_hash(m.base.core.cycle_encoder) == module_hash(models[0].base.core.cycle_encoder)
        assert module_hash(m.base.core.direct_head) == module_hash(models[0].base.core.direct_head)
        assert torch.equal(m.base.core.position, models[0].base.core.position)
    for i in range(4):
        a, b, c, d = [m.base.mamba.blocks[i].mixer for m in models]
        assert torch.equal(a.in_proj.weight[256:], c.in_proj.weight)
        assert torch.equal(b.in_proj.weight[256:], d.in_proj.weight)
        assert torch.equal(a.conv_weight, c.conv_weight)
        assert torch.equal(b.conv_weight, d.conv_weight)
        assert module_hash(b.compensators["local"]) == module_hash(d.compensators["local"])
        assert module_hash(c.compensators["gate"]) == module_hash(d.compensators["gate"])


@pytest.mark.parametrize("variant", VARIANTS)
def test_trainable_gradients_amp_anchor(variant):
    m = M5Model(variant).cuda()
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
    m.eval()
    changed = list(x)
    changed[3] = x[3].clone()
    changed[3][:, 99] += .25
    with torch.no_grad():
        a, b = m(*x).trajectory_queries, m(*changed).trajectory_queries
    torch.testing.assert_close(b-a, torch.full_like(a, .25), atol=1e-6, rtol=0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_temporal_dependency_and_plain_norm(variant):
    m = M5Model(variant).cuda().eval().base.mamba.blocks[0].mixer
    u = torch.randn(2, 100, 128, device="cuda")
    far, near = u.clone(), u.clone()
    far[:, 20] += 10
    near[:, 49] += 10
    with torch.no_grad():
        a, b, c = m(u), m(far), m(near)
        z, x, bb, cc, dt = m.terms(u)
    assert torch.equal(a[:, 50], b[:, 50])
    assert (not torch.allclose(a[:, 50], c[:, 50], atol=1e-7)) if spec(variant)["local"] else torch.equal(a[:, 50], c[:, 50])
    assert (z is not None) == spec(variant)["z_gate"]
    assert bb.shape[-1] == cc.shape[-1] == 64 and dt.shape[-1] == 4
    y = torch.randn(2, 100, 256, device="cuda")
    zz = torch.randn_like(y) if z is not None else None
    v = y if zz is None else y * torch.nn.functional.silu(zz)
    reference = v * torch.rsqrt(v.square().mean(-1, keepdim=True)+m.norm.eps) * m.norm.weight
    torch.testing.assert_close(m.norm(y, zz), reference, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("variant", ["C", "D"])
def test_ungated_padding_and_gap_rejection(variant):
    m = M5Model(variant).cuda().eval()
    curves, physical, mask, prefix = inputs()
    mask[:, 70:] = False
    changed_curves, changed_physical = curves.clone(), physical.clone()
    changed_curves[:, 70:] = 12345
    changed_physical[:, 70:] = -12345
    with torch.no_grad():
        a = m.base.encode_history(curves, physical, mask)
        b = m.base.encode_history(changed_curves, changed_physical, mask)
    torch.testing.assert_close(a[:, :70], b[:, :70], atol=0, rtol=0)
    assert torch.equal(a[:, 70:], torch.zeros_like(a[:, 70:]))
    mask[:, 10] = False
    with pytest.raises(ValueError, match="non-contiguous"):
        m.base.encode_history(curves, physical, mask)


def test_effect_sign_and_interaction():
    from scripts.audit_m5_local_gating import factorial_coefficients
    coefs = factorial_coefficients()
    errors = {"A": 3.7, "B": 3.9, "C": 3.8, "D": 4.0}
    for label, expected in [("MAIN_LOCAL", .2), ("MAIN_GATE", .1), ("INTERACTION_LOCAL_GATE", 0.)]:
        assert abs(sum(errors[v]*w for v,w in coefs[label].items())-expected) < 1e-12
    errors["A"] -= .3
    assert abs(sum(errors[v]*w for v,w in coefs["INTERACTION_LOCAL_GATE"].items())-.3) < 1e-12
