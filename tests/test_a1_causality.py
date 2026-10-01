import torch

from src.models.a1_state_dynamics import A1StateDynamics


def test_state_encoder_is_causal():
    torch.manual_seed(2024)
    model = A1StateDynamics().eval()
    x = torch.randn(1, 100, 3)
    y = x.clone(); y[:, 60:] += 3.0
    with torch.no_grad():
        a = model.state_encoder(x)
        b = model.state_encoder(y)
    assert torch.equal(a[:, :60], b[:, :60])
