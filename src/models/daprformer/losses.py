from __future__ import annotations

import torch
import torch.nn.functional as F


QUANTILES = (0.1, 0.5, 0.9)


def pinball_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    quantiles = torch.tensor(QUANTILES, dtype=prediction.dtype, device=prediction.device).view(1, -1)
    error = target.view(-1, 1) - prediction
    return torch.maximum(quantiles * error, (quantiles - 1.0) * error).mean()


def load_balance_loss(router_probabilities: torch.Tensor, top_indices: torch.Tensor) -> torch.Tensor:
    """Switch-style soft importance x hard load penalty, shifted to zero at uniform load."""
    experts = router_probabilities.shape[1]
    importance = router_probabilities.mean(dim=0)
    assignments = F.one_hot(top_indices, num_classes=experts).to(router_probabilities.dtype)
    load = assignments.mean(dim=(0, 1))
    return experts * torch.sum(importance * load)


def expert_diversity_loss(expert_outputs: torch.Tensor) -> torch.Tensor:
    """Penalize squared cosine similarity between distinct expert outputs."""
    experts = expert_outputs.shape[1]
    if experts < 2:
        return expert_outputs.new_zeros(())
    normalized = F.normalize(expert_outputs, dim=-1, eps=1e-6)
    similarity = torch.einsum("bmd,bnd->bmn", normalized, normalized)
    off_diagonal = ~torch.eye(experts, dtype=torch.bool, device=expert_outputs.device)
    return similarity[:, off_diagonal].square().mean()
