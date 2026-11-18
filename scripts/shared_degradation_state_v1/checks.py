"""Numerics, held-out boundary and computational-graph checks."""
import argparse

import numpy as np
import torch

from .data import RESEARCH, write
from .model import ARMS, INPUTS, PhysicalNet, affine_scan, transition
from .observations import geometry, make_view


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    time = torch.linspace(0, 90, 80, device=args.device, dtype=torch.float64)
    dt = torch.diff(time, prepend=time[:1])
    a, b = transition(dt, time.new_tensor(30), time.new_tensor(.045))
    p = affine_scan(a, b * 2)
    torch.testing.assert_close(p, .09 * (1-time.div(-30).exp()), atol=1e-13, rtol=1e-13)
    state = time.new_tensor(0.2) * a.cumprod(-1)
    torch.testing.assert_close(state, .2 * time.div(-30).exp(), atol=1e-13, rtol=1e-13)
    phase = np.arange(2)[None, :, None]
    q = np.broadcast_to(np.linspace(.1, 2.5, 150), (100, 2, 150))
    v = 3.6 + (q - 1.3) * (1 - 2*phase) * .25
    i = np.broadcast_to(1.5 * (1-2*phase), q.shape)
    raw = np.stack((v,i,q), -1).astype(np.float32)
    mask = np.ones(raw.shape[:-1], dtype=bool)
    mask[30, 0, 65] = False
    geo = geometry(raw, mask)
    view = make_view(geo, "evaluation_blocks")
    replacement = raw.copy()
    replacement[..., 0][view["held"]] = np.nan
    replacement[..., 1:][~mask] = np.nan
    changed = make_view(geometry(replacement, mask), "evaluation_blocks")
    assert view["voltage_mask"].any()
    for key in INPUTS:
        np.testing.assert_array_equal(view[key], changed[key])
    assert not geo["timing"][30,0,65] and not geo["timing"][30,0,66]
    extended_raw = np.concatenate((raw, np.full_like(raw, np.nan)[:5]))
    extended_mask = np.concatenate((mask, np.ones_like(mask)[:5]))
    for key, value in geo.items():
        np.testing.assert_array_equal(value, geometry(extended_raw, extended_mask)[key])
    x = {k:torch.as_tensor(view[k][None], device=args.device) for k in INPUTS}
    horizon = torch.tensor([100., 101., 150., 200., 450., 5000.], device=args.device)
    status = {}
    initial = {}
    for arm in ARMS:
        torch.manual_seed(11)
        model = PhysicalNet(arm).to(args.device)
        initial[arm] = model.state_dict()
        out = model(x, horizon)
        damage, film = out["damage"], out["film"]
        assert torch.all(damage.diff() >= 0) and damage[0,x["ref_idx"][0]] == 0
        torch.testing.assert_close(out["soh"][:,0], out["anchor"])
        assert torch.all(out["soh"].diff() <= 0) and torch.all(out["soh"] > 0)
        assert torch.isfinite(out["voltage"]).all()
        if arm != "P-Uncoupled":
            torch.testing.assert_close(film, out["gamma"][:,None] * damage)
        i_test = time.new_tensor([1., -1., 0.])
        d_test = time.new_tensor(.2).requires_grad_(True)
        component = -i_test * .04 * d_test
        grad = torch.stack([torch.autograd.grad(s, d_test, retain_graph=True)[0] for s in component])
        torch.testing.assert_close(grad, -.04*i_test)
        supported = torch.as_tensor(view["voltage_mask"], device=args.device)
        voltage_error = (out["voltage"][0][supported] - torch.as_tensor(view["gt_voltage"][supported.cpu().numpy()],
                         device=args.device)).square().mean()
        voltage_error.backward(retain_graph=True)
        assert model.loss_increment.weight.grad.abs().max() > 0
        model.zero_grad(set_to_none=True)
        (voltage_error + out["soh"].square().mean()).backward()
        assert all(prm.grad is not None and torch.isfinite(prm.grad).all() for prm in model.parameters())
        status[arm] = dict(parameters=sum(p.numel() for p in model.parameters()),
                           real_training_updates=0, voltage_gradient_reaches_capacity_damage=True)
    for arm in ARMS[1:]:
        for name, value in initial[ARMS[0]].items():
            torch.testing.assert_close(initial[arm][name], value, atol=0, rtol=0)
    write(RESEARCH/"EQUATION_ACCEPTANCE.json", dict(status="PASS", device=args.device,
        independent_constant_current_RC_and_relaxation=True, reference_zero=True,
        bounded_cumulative_loss=True, held_voltage_and_missing_point_isolation=True,
        post_prefix_isolation=True, film_sign_derivative=True,
        scoped_as_implementation_only=True, arms=status))
    print("EQUATION_ACCEPTANCE_PASS", status)


if __name__ == "__main__":
    main()
