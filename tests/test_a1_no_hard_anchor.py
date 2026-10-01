import torch

from src.models.a1_state_dynamics import A1StateDynamics


def test_future_initial_q_is_predicted_state():
    torch.manual_seed(2024)
    model = A1StateDynamics().eval()
    obs = torch.randn(2, 100, 3)
    context = torch.randn(2, 100, 3)
    with torch.no_grad():
        out = model(obs, context)
    assert torch.allclose(out["future_states"][:, 0, 0], out["state_seq"][:, -1, 0], atol=1e-7, rtol=0)
    assert not torch.equal(out["future_states"][:, 0, 0], obs[:, -1, 0])
