import math

import torch

from src.models.a1_state_dynamics.rk4 import rk4_step


def test_rk4_explicit_step():
    y = rk4_step(lambda state, context: state, torch.ones(1, 1), torch.zeros(1, 1), 0.1)
    assert abs(float(y.item()) - math.exp(0.1)) < 2e-5
