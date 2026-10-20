"""Four SOH-only baselines for a source-validation qualification experiment.

All models see exactly the 100 finite, source-standardized SOH observations
``S`` and the separately supplied encoded SOH100 anchor ``z100``. The caller
owns source-only fitting of that standardization. No RAW, domain identity,
future labels, masks, valid lengths, lifetime, or future controls enter these
forward methods. Their 128 output columns correspond to a fixed query grid.

BS_MLP preserves the historical HCLD_BS/N46 SOH MLP architecture and ordinary
initialization: 100 -> 128 -> 128, GELU and dropout 0.1, plus the anchor once.
The convolutional and Transformer models are alternative strong baselines,
not parameter-matched mechanism ablations. Their temporal mixing is over the
entire observed prefix, not a claim of autonomous physical state dynamics.

FITS_CORE is a clean-room implementation of the official FITS spectral core
(ICLR 2024, https://github.com/VEWOXIC/FITS/blob/main/models/FITS.py): instance
mean/sample-variance normalization, the first eight complex rFFT frequencies,
an 8 -> 400 complex linear map, zero padding to 2501 frequencies, length-5000
irFFT and length-ratio compensation 50. The result is converted back to the
shared encoded target coordinate relative to the last observed S. Complex
weights start as an ordinary real Linear cast to complex64, as in that code.

Differences from the original FITS experiment are deliberate: only the 128
future queries receive the caller's masked MSE, with no backcast loss; the
frequency cutoff is fixed at eight without search; selection uses source-
validation real-SOH MAE, and this module never accesses a test set. The shared
observed SOH100 anchor is explicit. No extra zero-at-h=0 constraint is imposed.
The FFT/complex path uses float32/complex64, including inside outer autocast.
The caller should train all four baselines in FP32; complex GradScaler paths
are not part of this implementation.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn

ARMS = SUPPORTED_ARMS = ("BS_MLP", "SOH_TCN", "SOH_TRANSFORMER", "FITS_CORE")
PREFIX_LENGTH = 100
QUERY_COUNT = 128
JOINT_LENGTH = 5000
FITS_CUTOFF = 8
FITS_LENGTH_RATIO = JOINT_LENGTH / PREFIX_LENGTH
FITS_OUTPUT_FREQUENCIES = int(FITS_CUTOFF * FITS_LENGTH_RATIO)
FITS_VARIANCE_EPSILON = 1e-5
ENCODED_SOH_SCALE = 0.2


def trainable_parameter_count(model: nn.Module) -> int:
    """Count trainable tensor elements; one complex scalar counts as one."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def real_parameter_count(model: nn.Module) -> int:
    """Count real scalar degrees: one complex scalar has two real components."""
    return sum(p.numel() * (2 if p.is_complex() else 1)
               for p in model.parameters() if p.requires_grad)


def _positions(query_positions: torch.Tensor) -> torch.Tensor:
    q = torch.as_tensor(query_positions, dtype=torch.float32).detach().clone()
    if q.ndim != 1 or q.numel() != QUERY_COUNT or not torch.isfinite(q).all():
        raise ValueError("EXPECTED_128_FINITE_QUERY_POSITIONS")
    if not ((q >= PREFIX_LENGTH) & (q <= JOINT_LENGTH - 1)).all():
        raise ValueError("QUERY_OUTSIDE_FIXED_FUTURE_COORDINATES_100_4999")
    if not (q[1:] > q[:-1]).all():
        raise ValueError("QUERY_POSITIONS_MUST_INCREASE_STRICTLY")
    return q


class _AnchoredBaseline(nn.Module):
    def __init__(self, arm: str, query_positions: torch.Tensor, soh_std: float):
        super().__init__()
        std = torch.as_tensor(soh_std, dtype=torch.float32).detach().clone()
        if std.numel() != 1 or not torch.isfinite(std).all() or not (std > 0).all():
            raise ValueError("EXPECTED_POSITIVE_FINITE_SOURCE_SOH_STD_SCALAR")
        self.arm = arm
        self.register_buffer("query_positions", _positions(query_positions))
        self.register_buffer("soh_std", std.reshape(()))

    @staticmethod
    def _inputs(S: torch.Tensor, z100: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if S.ndim != 2 or S.shape[1] != PREFIX_LENGTH or S.shape[0] == 0:
            raise ValueError("EXPECTED_NONEMPTY_SOH_PREFIX_B_100")
        if z100.ndim != 1 or z100.shape[0] != S.shape[0]:
            raise ValueError("EXPECTED_ENCODED_ANCHOR_B")
        if S.device != z100.device:
            raise ValueError("PREFIX_AND_ANCHOR_DEVICE_MISMATCH")
        if not torch.isfinite(S).all() or not torch.isfinite(z100).all():
            raise ValueError("NONFINITE_OBSERVED_PREFIX_OR_ANCHOR")
        return S.float(), z100.float()


class AnchoredBSMLP(_AnchoredBaseline):
    """Historical 29,440-parameter SOH MLP, with no new normalization/head."""

    def __init__(self, query_positions: torch.Tensor, soh_std: float):
        super().__init__("BS_MLP", query_positions, soh_std)
        self.net = nn.Sequential(
            nn.Linear(PREFIX_LENGTH, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, QUERY_COUNT),
        )

    def forward(self, S: torch.Tensor, z100: torch.Tensor) -> torch.Tensor:
        S, z100 = self._inputs(S, z100)
        return self.net(S).float() + z100[:, None]


class _TemporalResidualBlock(nn.Module):
    def __init__(self, dilation: int):
        super().__init__()
        # Symmetric padding mixes observed slots only. No post-prefix samples
        # are present, so this is not a future autoregressive causal mask.
        self.net = nn.Sequential(
            nn.Conv1d(64, 64, 3, dilation=dilation, padding=dilation),
            nn.GELU(), nn.Dropout(0.1),
            nn.Conv1d(64, 64, 3, dilation=dilation, padding=dilation),
            nn.GELU(), nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AnchoredSOHTCN(_AnchoredBaseline):
    """Width-64 prefix TCN, three two-convolution residual blocks (1/2/4)."""

    def __init__(self, query_positions: torch.Tensor, soh_std: float):
        super().__init__("SOH_TCN", query_positions, soh_std)
        self.input_projection = nn.Conv1d(1, 64, kernel_size=1)
        self.blocks = nn.Sequential(*[_TemporalResidualBlock(d) for d in (1, 2, 4)])
        self.head = nn.Linear(64, QUERY_COUNT)

    def forward(self, S: torch.Tensor, z100: torch.Tensor) -> torch.Tensor:
        S, z100 = self._inputs(S, z100)
        tokens = self.blocks(self.input_projection(S[:, None, :]))
        return self.head(tokens.mean(-1)).float() + z100[:, None]


def _sinusoidal_positions(length: int, width: int) -> torch.Tensor:
    positions = torch.arange(length, dtype=torch.float32)[:, None]
    frequencies = torch.exp(torch.arange(0, width, 2, dtype=torch.float32)
                            * (-math.log(10000.0) / width))
    result = torch.zeros(length, width, dtype=torch.float32)
    result[:, 0::2] = torch.sin(positions * frequencies)
    result[:, 1::2] = torch.cos(positions * frequencies)
    return result


class AnchoredSOHTransformer(_AnchoredBaseline):
    """Two 64-wide, four-head prefix encoder layers; fixed PE and mean pool."""

    def __init__(self, query_positions: torch.Tensor, soh_std: float):
        super().__init__("SOH_TRANSFORMER", query_positions, soh_std)
        self.input_projection = nn.Linear(1, 64)
        self.register_buffer("position_encoding", _sinusoidal_positions(PREFIX_LENGTH, 64))
        # Separate construction gives the two learned layers distinct initial
        # tensors, rather than cloning an identical initialized encoder layer.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=256, dropout=0.1,
                activation="gelu", batch_first=True, norm_first=False,
            ) for _ in range(2)
        ])
        self.head = nn.Linear(64, QUERY_COUNT)

    def forward(self, S: torch.Tensor, z100: torch.Tensor) -> torch.Tensor:
        S, z100 = self._inputs(S, z100)
        tokens = self.input_projection(S[:, :, None]) + self.position_encoding[None]
        for layer in self.layers:
            tokens = layer(tokens)
        return self.head(tokens.mean(1)).float() + z100[:, None]


class AnchoredFITSCore(_AnchoredBaseline):
    """Fixed-cutoff complex spectral linear forecast, anchored in SOH units.

    A default trained complex bias may give a nonzero forecast correction even
    for a constant prefix. The variance epsilon makes this finite; there is no
    invented persistence override or h=0 constraint. Tensor-element parameter
    count is 3,600 complex numbers, corresponding to 7,200 real components.
    """

    def __init__(self, query_positions: torch.Tensor, soh_std: float):
        super().__init__("FITS_CORE", query_positions, soh_std)
        self.frequency_interpolation = nn.Linear(
            FITS_CUTOFF, FITS_OUTPUT_FREQUENCIES,
        ).to(dtype=torch.complex64)

    def forecast_standardized_soh(self, S: torch.Tensor) -> torch.Tensor:
        """Return all 5000 standardized-SOH positions, using observed S only."""
        # Explicit float32 protects length-100 FFT from a caller's FP16 context.
        with torch.autocast(device_type=S.device.type, enabled=False):
            x = S.float()
            mean = x.mean(dim=1, keepdim=True)
            scale = (x.var(dim=1, keepdim=True, unbiased=True)
                     + FITS_VARIANCE_EPSILON).sqrt()
            normalized = (x - mean) / scale
            retained = torch.fft.rfft(normalized, dim=1)[:, :FITS_CUTOFF]
            interpolated = self.frequency_interpolation(retained)
            padded = nn.functional.pad(
                interpolated, (0, JOINT_LENGTH // 2 + 1 - FITS_OUTPUT_FREQUENCIES),
            )
            joint = torch.fft.irfft(padded, n=JOINT_LENGTH, dim=1)
            return joint * FITS_LENGTH_RATIO * scale + mean

    def forward(self, S: torch.Tensor, z100: torch.Tensor) -> torch.Tensor:
        S, z100 = self._inputs(S, z100)
        joint = self.forecast_standardized_soh(S)
        lower = self.query_positions.floor().long()
        upper = (lower + 1).clamp(max=JOINT_LENGTH - 1)
        weight = self.query_positions - lower
        at_query = joint[:, lower] * (1.0 - weight) + joint[:, upper] * weight
        return z100[:, None] + (at_query - S[:, -1, None]) * (self.soh_std / ENCODED_SOH_SCALE)


def build_model(
    arm: str, seed: int, query_positions: torch.Tensor, soh_std: float,
) -> nn.Module:
    """Construct a CPU model without consuming the caller's CPU/CUDA RNG.

    No optimizer or data access occurs here. Device movement, train/eval mode,
    loader order, supervision, source selection and checkpoints are caller-owned.
    """
    constructors: dict[str, Callable[..., nn.Module]] = {
        "BS_MLP": AnchoredBSMLP,
        "SOH_TCN": AnchoredSOHTCN,
        "SOH_TRANSFORMER": AnchoredSOHTransformer,
        "FITS_CORE": AnchoredFITSCore,
    }
    if arm not in constructors:
        raise ValueError(f"UNKNOWN_SOH_ONLY_BASELINE:{arm}")
    with torch.random.fork_rng(devices=[]):
        # torch.manual_seed also touches CUDA generators. Seed only CPU here;
        # all constructors create CPU parameters before the caller moves them.
        torch.random.default_generator.manual_seed(int(seed))
        return constructors[arm](query_positions, soh_std)
