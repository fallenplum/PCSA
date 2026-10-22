"""Matched deterministic observers, not a stochastic RSSM or a physical identifier.

Both arms have identical trainable modules and initialization. GENERIC passes the
current observation to the GRU; INNOVATION subtracts its pre-update prediction.
The decoder remains available for the same auxiliary observation objective in
both arms. This module supplies tensors only, with no loss or training loop.

The external 45-D reference and 46-D observations are already prepared prefix
features. Missing records are not observations of zero and do not advance state.
The reference uses the earliest five slots: those slots are known-reference
warmup, not causal next-observation supervision.
Positions are record offsets, not certified physical cycle distances.
"""
from __future__ import annotations

import torch
from torch import nn

ARMS = ("GENERIC", "INNOVATION")


class ObservationStateAudit(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("arm must be GENERIC or INNOVATION")
        self.arm = arm
        self.reference_encoder = nn.Sequential(nn.Linear(45, 16), nn.SiLU())
        self.initial_state = nn.Linear(16, 32)
        self.prior = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32))
        self.observation_decoder = nn.Sequential(
            nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 46)
        )
        self.update = nn.GRUCell(62, 32)
        self.direct_head = nn.Sequential(
            nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128)
        )
        self.register_buffer("query_positions", torch.linspace(100, 4999, 128))

    def _validate(self, observations, reference, mask, anchor):
        if not all(isinstance(x, torch.Tensor) for x in (observations, reference, mask, anchor)):
            raise ValueError("all inputs must be tensors")
        if observations.ndim != 3 or observations.shape[1:] != (100, 46):
            raise ValueError("observations must have exactly shape [B,100,46]")
        batch = observations.shape[0]
        if batch == 0 or reference.shape != (batch, 45) or mask.shape != (batch, 100) or anchor.shape != (batch,):
            raise ValueError("nonempty common batch and exact reference/mask/anchor shapes required")
        if mask.dtype != torch.bool:
            raise ValueError("mask must be boolean")
        parameter = self.initial_state.weight
        if any(x.device != parameter.device for x in (observations, reference, mask, anchor)):
            raise ValueError("inputs and model must use the same device")
        if any(not x.is_floating_point() or x.dtype != parameter.dtype for x in (observations, reference, anchor)):
            raise ValueError("numeric inputs must use the model floating dtype")
        if not bool(mask[:, 99].all()) or not bool(mask[:, :5].any(dim=1).all()):
            raise ValueError("record 99 and at least one of the earliest five slots must be valid")
        if not bool(torch.isfinite(reference).all()) or not bool(torch.isfinite(anchor).all()):
            raise ValueError("reference and anchor must be finite")
        # Mask before any arithmetic: NaN/Inf in invalid slots never becomes a signal.
        clean = observations.masked_fill(~mask.unsqueeze(-1), 0)
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("valid observations must be finite")
        return clean

    def forward(self, observations, reference, mask, anchor):
        """Return anchored [B,128] predictions and pre-update audit tensors.

        prior_prediction[:,t] is decoded before the update consumes observation t.
        The reference already includes slots 0..4, so those predictions are only
        warmup outputs, not causal next-observation predictions. aux_mask is true
        only at t>=5 when both the preceding and current records are valid. With
        a fixed, prefix-five reference, later predictions have no direct path
        from their current observation into this pre-update decoder.
        No future observation, action, reward or external identity is accepted.
        """
        clean = self._validate(observations, reference, mask, anchor)
        condition = self.reference_encoder(reference)
        state = self.initial_state(condition)
        priors, predictions, posteriors, update_observations = [], [], [], []
        for t in range(100):
            prior = state + self.prior(state)
            prediction = self.observation_decoder(torch.cat((prior, condition), dim=-1))
            value = clean[:, t] if self.arm == "GENERIC" else clean[:, t] - prediction
            value = value.masked_fill(~mask[:, t, None], 0)
            candidate = self.update(torch.cat((value, condition), dim=-1), prior)
            state = torch.where(mask[:, t, None], candidate, state)
            priors.append(prior)
            predictions.append(prediction)
            posteriors.append(state)
            update_observations.append(value)
        states = torch.stack(posteriors, dim=1)
        selected_states = states.masked_fill(~mask.unsqueeze(-1), 0)
        mean = selected_states.sum(dim=1) / mask.sum(dim=1, keepdim=True).to(states.dtype)
        last_index = torch.arange(100, device=mask.device).expand_as(mask).masked_fill(~mask, -1).amax(dim=1)
        last = states[torch.arange(states.shape[0], device=states.device), last_index]
        queries = self.direct_head(torch.cat((last, mean), dim=-1)) + anchor[:, None]
        auxiliary_mask = torch.zeros_like(mask)
        auxiliary_mask[:, 5:] = mask[:, 4:-1] & mask[:, 5:]
        return queries, {
            "prior_prediction": torch.stack(predictions, dim=1),
            "aux_mask": auxiliary_mask,
            "prior_states": torch.stack(priors, dim=1),
            "posterior_states": states,
            "update_observation": torch.stack(update_observations, dim=1),
            "condition": condition,
            "last_state": last,
            "mean_state": mean,
        }


def build_local(arm: str, seed: int) -> ObservationStateAudit:
    """Construct on CPU reproducibly, restoring caller CPU RNG; CUDA untouched."""
    if arm not in ARMS or isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("a registered arm and integer seed are required")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        # torch.manual_seed would also touch CUDA generators. Only CPU modules
        # are constructed here, so seed the CPU generator directly instead.
        torch.default_generator.manual_seed(seed)
        return ObservationStateAudit(arm)
