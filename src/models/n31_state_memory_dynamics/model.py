"""Matched N31 history-memory and future-dynamics components.

The module deliberately keeps the N30 SADT input contract and direct anchored
head.  New history branches only replace or augment the four Transformer
history blocks; D1--D3 are zero-start residual corrections on top of the exact
SADT path.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[3]
XLSTM_ROOT = ROOT / "cache" / "n31_dependencies"
if str(XLSTM_ROOT) not in sys.path:
    sys.path.insert(0, str(XLSTM_ROOT))


def _official_xlstm(d_model: int = 128, blocks: int = 4, dropout: float = 0.1) -> nn.Module:
    """Construct the official NX-AI mLSTM stack.

    The 2.5 projection factor gives a history parameter budget close to the
    H0 four-layer Transformer while retaining the official matrix-memory cell.
    """
    from xlstm import xLSTMBlockStack, xLSTMBlockStackConfig, mLSTMBlockConfig, mLSTMLayerConfig

    config = xLSTMBlockStackConfig(
        mlstm_block=mLSTMBlockConfig(
            mlstm=mLSTMLayerConfig(
                conv1d_kernel_size=4,
                qkv_proj_blocksize=4,
                num_heads=4,
                proj_factor=2.5,
            )
        ),
        slstm_block=None,
        context_length=100,
        num_blocks=blocks,
        embedding_dim=d_model,
        add_post_blocks_norm=False,
        dropout=dropout,
    )
    return xLSTMBlockStack(config)


class CapacityMatchedGRU(nn.Module):
    """Four-layer GRU control with a hidden projection to the shared width."""

    def __init__(self, d_model: int = 128, hidden: int = 152, layers: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.gru = nn.GRU(d_model, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.projection = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x * mask.to(x.dtype).unsqueeze(-1)
        y, _ = self.gru(x)
        return self.projection(y) * mask.to(y.dtype).unsqueeze(-1)


class LocalTemporalBlock(nn.Module):
    def __init__(self, d_model: int = 128, hidden: int = 288) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.expand = nn.Conv1d(d_model, hidden, kernel_size=1)
        self.contract = nn.Conv1d(hidden, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(x.dtype).unsqueeze(1)
        y = self.depthwise(x.transpose(1, 2) * m)
        y = self.contract(F.gelu(self.expand(y))).transpose(1, 2)
        y = (x + y) * mask.to(x.dtype).unsqueeze(-1)
        return self.norm(y) * mask.to(x.dtype).unsqueeze(-1)


class LocalTemporalControl(nn.Module):
    """Seven local convolutional residual blocks, matched to the xLSTM branch."""

    def __init__(self, d_model: int = 128, blocks: int = 7, hidden: int = 288) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([LocalTemporalBlock(d_model, hidden) for _ in range(blocks)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = x
        for block in self.blocks:
            y = block(y, mask)
        return y


class FixedRK4(nn.Module):
    """Fixed-step differentiable RK4 solver used by D1."""

    def __init__(self, vector_field: nn.Module, steps: int = 16) -> None:
        super().__init__()
        self.vector_field = vector_field
        self.steps = steps
        self.nfe = 0

    def forward(self, z0: torch.Tensor) -> torch.Tensor:
        dt = z0.new_tensor(1.0 / self.steps)
        states = [z0]
        z = z0
        self.nfe = 0
        for i in range(self.steps):
            t = z0.new_full((z.shape[0], 1), float(i) / self.steps)
            k1 = self.vector_field(torch.cat([z, t], dim=-1)); self.nfe += 1
            k2 = self.vector_field(torch.cat([z + 0.5 * dt * k1, t + 0.5 * dt], dim=-1)); self.nfe += 1
            k3 = self.vector_field(torch.cat([z + 0.5 * dt * k2, t + 0.5 * dt], dim=-1)); self.nfe += 1
            k4 = self.vector_field(torch.cat([z + dt * k3, t + dt], dim=-1)); self.nfe += 1
            z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            states.append(z)
        return torch.stack(states, dim=1)


class ODEResidual(nn.Module):
    def __init__(self, d_model: int = 128, latent: int = 32, hidden: int = 64, steps: int = 16) -> None:
        super().__init__()
        self.state_projection = nn.Linear(d_model, latent)
        self.vector_field = nn.Sequential(nn.Linear(latent + 1, hidden), nn.Tanh(), nn.Linear(hidden, latent))
        self.readout = nn.Linear(latent, 1)
        self.solver = FixedRK4(self.vector_field, steps=steps)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.last_nfe = 0

    def forward(self, history: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        # Solver and readout are explicitly FP32 as required by N31.0.
        h = history.float()
        z0 = self.state_projection(h)
        states = self.solver(z0)
        self.last_nfe = self.solver.nfe
        # Global query positions are uniform in the locked protocol; interpolate
        # the fixed RK4 grid to the 128 registered query positions.
        states_q = F.interpolate(states.transpose(1, 2), size=tau.numel(), mode="linear", align_corners=True).transpose(1, 2)
        delta = self.readout(states_q).squeeze(-1) - self.readout(z0).squeeze(-1).unsqueeze(-1)
        return self.alpha * delta.to(history.dtype)


class MLPResidual(nn.Module):
    def __init__(self, d_model: int = 128, hidden: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_model + 1, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, history: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        b, _ = history.shape
        tq = tau.view(1, -1, 1).expand(b, -1, -1)
        h = history.unsqueeze(1).expand(-1, tau.numel(), -1)
        values = self.mlp(torch.cat([h, tq], dim=-1)).squeeze(-1)
        zero = self.mlp(torch.cat([history, torch.zeros((b, 1), device=history.device, dtype=history.dtype)], dim=-1)).squeeze(-1)
        return self.alpha * (values - zero.unsqueeze(-1))


class SmoothResidual(nn.Module):
    def __init__(self, d_model: int = 128, hidden: int = 56, knots: int = 17) -> None:
        super().__init__()
        self.knots = knots
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, knots))
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, history: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        values = self.mlp(history)
        values = values - values[:, :1]
        return self.alpha * F.interpolate(values.unsqueeze(1), size=tau.numel(), mode="linear", align_corners=True).squeeze(1).to(history.dtype)


class N31StateMemoryDynamicsModel(nn.Module):
    """N31 cells sharing the exact N30 SADT input and anchored head."""

    CELLS = {"C0_SADT", "M1_XLSTM", "M1C_GRU", "M2_TXLSTM", "M2C_TCONV", "D1_NODE", "D2_MLP", "D3_SMOOTH"}

    def __init__(self, cell: str, base: nn.Module, d_model: int = 128) -> None:
        super().__init__()
        if cell not in self.CELLS:
            raise ValueError(cell)
        self.cell = cell
        self.base = base
        self.d_model = d_model
        if cell == "M1_XLSTM":
            self.history_memory = _official_xlstm(d_model=d_model)
        elif cell == "M1C_GRU":
            self.history_memory = CapacityMatchedGRU(d_model=d_model)
        elif cell == "M2_TXLSTM":
            self.history_memory = _official_xlstm(d_model=d_model)
            self.memory_norm = nn.LayerNorm(d_model)
            self.memory_projection = nn.Linear(d_model, d_model, bias=False)
            self.alpha = nn.Parameter(torch.zeros(()))
        elif cell == "M2C_TCONV":
            self.history_memory = LocalTemporalControl(d_model=d_model)
            self.memory_norm = nn.LayerNorm(d_model)
            self.memory_projection = nn.Linear(d_model, d_model, bias=False)
            self.alpha = nn.Parameter(torch.zeros(()))
        elif cell == "D1_NODE":
            self.dynamics = ODEResidual(d_model=d_model)
        elif cell == "D2_MLP":
            self.dynamics = MLPResidual(d_model=d_model)
        elif cell == "D3_SMOOTH":
            self.dynamics = SmoothResidual(d_model=d_model)

        positions = self.base.query_positions.detach().float()
        tau = (positions - positions[0]) / (positions[-1] - positions[0]).clamp_min(1e-6)
        self.register_buffer("query_tau", tau, persistent=True)

    def _transformer_tokens(self, curves: torch.Tensor, physical: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.base.cycle_encoder(curves, physical) + self.base.position[:, :curves.shape[1]]
        padding = ~mask.bool()
        for block in self.base.history_blocks:
            h, _, _ = block(h, padding)
        return self.base.history_norm(h) * mask.to(h.dtype).unsqueeze(-1)

    @staticmethod
    def _pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = mask.to(h.dtype).unsqueeze(-1)
        return (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, mask: torch.Tensor, anchor: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        if self.cell == "C0_SADT" or self.cell.startswith("D"):
            base_output = self.base(curves, physical, mask)
            raw_queries = base_output.trajectory_queries
            history = base_output.history
        else:
            transformer_tokens = self._transformer_tokens(curves, physical, mask)
            transformer_pool = self._pool(transformer_tokens, mask)
            if self.cell == "M1_XLSTM" or self.cell == "M1C_GRU":
                tokens = self.base.cycle_encoder(curves, physical) + self.base.position[:, :curves.shape[1]]
                # xLSTM's official stack does not implement the N1 padding-mask
                # argument.  Zero padded cycle tokens before the stack so that
                # the replacement remains equivalent on valid prefixes.
                tokens = tokens * mask.to(tokens.dtype).unsqueeze(-1)
                if self.cell == "M1_XLSTM":
                    memory_tokens = self.history_memory(tokens)
                else:
                    memory_tokens = self.history_memory(tokens, mask)
                history = self.base.history_norm(memory_tokens) * mask.to(memory_tokens.dtype).unsqueeze(-1)
                pooled = self._pool(history, mask)
            else:
                tokens = self.base.cycle_encoder(curves, physical) + self.base.position[:, :curves.shape[1]]
                tokens = tokens * mask.to(tokens.dtype).unsqueeze(-1)
                if self.cell == "M2_TXLSTM":
                    memory_tokens = self.history_memory(tokens)
                else:
                    memory_tokens = self.history_memory(tokens, mask)
                memory_pool = self._pool(self.memory_norm(memory_tokens), mask)
                fused = transformer_pool + self.alpha * self.memory_projection(memory_pool)
                raw_queries = self.base.direct_head(fused)
                history = transformer_tokens
                return raw_queries + anchor.to(raw_queries.dtype).unsqueeze(-1), {"alpha": self.alpha.detach(), "initial_equivalence": True}
            raw_queries = self.base.direct_head(pooled)

        if self.cell.startswith("D"):
            history_pool = self._pool(history, mask)
            correction = self.dynamics(history_pool, self.query_tau.to(history_pool.device, history_pool.dtype))
            diag = {"alpha": self.dynamics.alpha.detach(), "ode_nfe": getattr(self.dynamics, "last_nfe", 0), "correction_abs_mean": correction.detach().abs().mean()}
            raw_queries = raw_queries + correction
        else:
            diag = {"initial_equivalence": self.cell in {"M2_TXLSTM", "M2C_TCONV"}}
        return raw_queries + anchor.to(raw_queries.dtype).unsqueeze(-1), diag


