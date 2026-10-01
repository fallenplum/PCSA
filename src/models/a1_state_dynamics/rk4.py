from __future__ import annotations

import math

import torch


def rk4_step(vector_field, state: torch.Tensor, context: torch.Tensor, du: float) -> torch.Tensor:
    """One deterministic fixed-step RK4 update in normalized time u."""
    h = float(du)
    k1 = vector_field(state, context)
    k2 = vector_field(state + 0.5 * h * k1, context)
    k3 = vector_field(state + 0.5 * h * k2, context)
    k4 = vector_field(state + h * k3, context)
    return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rollout_fixed_rk4(vector_field, initial_state: torch.Tensor, context: torch.Tensor, hmax: int = 5000, anchors: int = 128, max_step: int = 10):
    """Roll from u=0 to fixed 128 anchors with <=10 physical-cycle steps."""
    positions = torch.linspace(0.0, 1.0, anchors, device=initial_state.device, dtype=initial_state.dtype)
    state = initial_state
    states = [state]
    rates = []
    for idx in range(1, anchors):
        delta_cycles = float((positions[idx] - positions[idx - 1]).detach().cpu()) * hmax
        n_steps = max(1, int(math.ceil(delta_cycles / max_step)))
        du = float((positions[idx] - positions[idx - 1]).detach().cpu()) / n_steps
        for _ in range(n_steps):
            state = rk4_step(vector_field, state, context, du)
        states.append(state)
        d, r = vector_field.rates(state, context)
        rates.append(torch.stack([d, r], dim=-1))
    return torch.stack(states, dim=1), torch.stack(rates, dim=1)
