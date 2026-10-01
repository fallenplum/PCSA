from __future__ import annotations

import math

import torch


def rk4_step(vector_field, state: torch.Tensor, context: torch.Tensor, h_cycles: float) -> torch.Tensor:
    h = float(h_cycles)
    # Evaluate the four RK stages in one batched vector-field call. This keeps
    # the exact RK4 update while avoiding four small GPU kernel launches.
    k1 = vector_field(state, context)
    k2_input = state + 0.5 * h * k1
    k2 = vector_field(k2_input, context)
    k3_input = state + 0.5 * h * k2
    k3 = vector_field(k3_input, context)
    k4 = vector_field(state + h * k3, context)
    return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rollout_physical_cycles(vector_field, initial_state: torch.Tensor, context: torch.Tensor, hmax: int = 5000, anchors: int = 128, max_step: int = 10):
    """Integrate from tau=0 to tau=1..4900, all positions in physical cycles."""
    n_future = hmax - 100
    # Keep the physical query grid in float32 even inside AMP. Build its scalar
    # schedule on CPU to avoid synchronizing the GPU at every query.
    tau_cpu = torch.linspace(1.0, float(n_future), anchors, dtype=torch.float32)
    tau = tau_cpu.to(initial_state.device)
    previous = 0.0
    state = initial_state.float()
    states = []
    rates = []
    for current in tau_cpu.tolist():
        delta = current - previous
        n_steps = max(1, int(math.ceil(delta / max_step)))
        h = delta / n_steps
        for _ in range(n_steps):
            state = rk4_step(vector_field, state, context, h)
        states.append(state)
        d, r, chi_dot = vector_field.rates(state, context)
        rates.append(torch.stack([d, r, chi_dot], dim=-1))
        previous = current
    return torch.stack(states, dim=1), torch.stack(rates, dim=1), tau
