from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_ROOT = PROJECT_ROOT / "third_party" / "BatteryMFormer"
for root in (PROJECT_ROOT, OFFICIAL_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from models.BatteryMFormer import Model as BatteryMFormer  # noqa: E402
from scripts.evaluate_cross_backbone_ensemble import (  # noqa: E402
    feature_key,
    load_model,
)


EVENT_NAMES = (
    "activation",
    "linear_fade",
    "knee",
    "late_acceleration",
    "recovery",
)


def _get(config: object, name: str, default: object) -> object:
    return getattr(config, name, default)


class HypothesisPatchEncoder(nn.Module):
    """Tokenize expert trajectories with level, velocity, and curvature."""

    def __init__(
        self,
        expert_count: int,
        anchor_count: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.expert_count = expert_count
        self.anchor_count = anchor_count
        self.projection = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.expert_embedding = nn.Parameter(
            torch.empty(1, expert_count, 1, hidden_dim)
        )
        self.position_embedding = nn.Parameter(
            torch.empty(1, 1, anchor_count, hidden_dim)
        )
        nn.init.normal_(self.expert_embedding, std=0.02)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, hypotheses: torch.Tensor) -> torch.Tensor:
        batch, experts, horizon = hypotheses.shape
        if experts != self.expert_count:
            raise ValueError(f"Expected {self.expert_count} experts, got {experts}")
        level = F.adaptive_avg_pool1d(
            hypotheses.reshape(batch * experts, 1, horizon),
            self.anchor_count,
        ).reshape(batch, experts, self.anchor_count)
        velocity = F.pad(level[..., 1:] - level[..., :-1], (1, 0))
        curvature = F.pad(velocity[..., 1:] - velocity[..., :-1], (1, 0))
        tokens = self.projection(torch.stack([level, velocity, curvature], dim=-1))
        return tokens + self.expert_embedding + self.position_embedding


class EventAlignedFusion(nn.Module):
    """Fuse visible source tokens and causal expert hypotheses by events."""

    def __init__(
        self,
        source_dims: list[int],
        hidden_dim: int,
        heads: int,
        layers: int,
        dropout: float,
        expert_count: int,
        hypothesis_anchors: int,
        correction_anchors: int,
        max_correction: float,
    ) -> None:
        super().__init__()
        self.event_count = len(EVENT_NAMES)
        self.correction_anchors = correction_anchors
        self.max_correction = max_correction
        self.source_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(source_dim),
                    nn.Linear(source_dim, hidden_dim),
                    nn.GELU(),
                )
                for source_dim in source_dims
            ]
        )
        self.source_embeddings = nn.Parameter(
            torch.empty(1, len(source_dims), 1, hidden_dim)
        )
        nn.init.normal_(self.source_embeddings, std=0.02)
        self.hypothesis_encoder = HypothesisPatchEncoder(
            expert_count,
            hypothesis_anchors,
            hidden_dim,
        )
        self.event_queries = nn.Parameter(
            torch.empty(1, self.event_count, hidden_dim)
        )
        nn.init.normal_(self.event_queries, std=0.02)
        self.event_attention = nn.MultiheadAttention(
            hidden_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        event_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_mixer = nn.TransformerEncoder(
            event_layer,
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.correction_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * self.event_count),
            nn.Linear(hidden_dim * self.event_count, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, correction_anchors),
        )
        self.event_descriptor_head = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in EVENT_NAMES
            ]
        )
        nn.init.zeros_(self.correction_head[-1].weight)
        nn.init.zeros_(self.correction_head[-1].bias)

    def forward(
        self,
        source_tokens: list[torch.Tensor],
        source_masks: list[torch.Tensor],
        hypotheses: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(source_tokens) != len(self.source_projections):
            raise ValueError("Source token count does not match configured adapters")
        projected = []
        masks = []
        for index, (tokens, mask, projection) in enumerate(
            zip(source_tokens, source_masks, self.source_projections)
        ):
            value = projection(tokens.float())
            value = value + self.source_embeddings[:, index]
            projected.append(value)
            masks.append(mask.bool())
        hypothesis_tokens = self.hypothesis_encoder(hypotheses.float())
        batch = len(hypotheses)
        projected.append(hypothesis_tokens.flatten(1, 2))
        masks.append(
            torch.ones(
                batch,
                hypothesis_tokens.shape[1] * hypothesis_tokens.shape[2],
                dtype=torch.bool,
                device=hypotheses.device,
            )
        )
        memory = torch.cat(projected, dim=1)
        memory_mask = torch.cat(masks, dim=1)
        queries = self.event_queries.expand(batch, -1, -1)
        attended, attention = self.event_attention(
            queries,
            memory,
            memory,
            key_padding_mask=~memory_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        events = self.event_mixer(queries + attended)
        correction_anchors = self.max_correction * torch.tanh(
            self.correction_head(events.flatten(1))
        )
        descriptors = torch.cat(
            [head(events[:, index]) for index, head in enumerate(self.event_descriptor_head)],
            dim=1,
        )
        return correction_anchors, descriptors, attention


class Model(nn.Module):
    """Heterogeneous Degradation Hypothesis Former.

    Four frozen causal predictors provide complete degradation hypotheses.
    Event queries fuse those hypotheses with raw-curve and foundation tokens,
    then one shared bounded correction head refines a robust convex prior.
    """

    def __init__(self, configs: object) -> None:
        super().__init__()
        self.configs = configs
        self.horizon = int(configs.pred_len)
        self.expert_count = 4
        self.base = BatteryMFormer(configs)
        self._load_battery_checkpoint(str(_get(configs, "hdh_init_checkpoint", "")))
        self._freeze(self.base)

        feature_paths = [
            str(value) for value in _get(configs, "hdh_feature_paths", [])
        ]
        run_roots = [str(value) for value in _get(configs, "hdh_run_roots", [])]
        if len(feature_paths) != 3 or len(run_roots) != 3:
            raise ValueError("HDHFormer requires exactly three feature paths and run roots")
        self._file_to_index: dict[str, int] = {}
        feature_cache: dict[str, np.ndarray] = {}
        bank_cache: dict[str, np.lib.npyio.NpzFile] = {}
        self._feature_arrays: list[np.ndarray] = []
        banks = []
        for raw_path in feature_paths:
            path = str((PROJECT_ROOT / raw_path).resolve())
            if path not in bank_cache:
                bank_cache[path] = np.load(path, allow_pickle=False)
            bank = bank_cache[path]
            banks.append(bank)
            key = feature_key(bank)
            cache_key = f"{path}:{key}"
            if cache_key not in feature_cache:
                feature_cache[cache_key] = bank[key]
            self._feature_arrays.append(feature_cache[cache_key])
        reference_names = banks[0]["file_name"]
        for bank in banks[1:]:
            if not np.array_equal(reference_names, bank["file_name"]):
                raise ValueError("Foundation feature banks are not file-aligned")
        self._file_to_index = {
            str(name): index for index, name in enumerate(reference_names)
        }
        self._soh_bank = banks[0]["soh_input"].astype(np.float32)
        cycle_mask = banks[0]["cycle_attn_mask"].astype(bool)
        physical = np.concatenate(
            [self._soh_bank[..., None], banks[0]["cycle_features"]],
            axis=-1,
        ).astype(np.float32)
        train_indices = np.flatnonzero(banks[0]["split"] == "train")
        train_values = physical[train_indices][cycle_mask[train_indices]]
        mean = train_values.mean(axis=0)
        std = train_values.std(axis=0)
        std[std < 1e-6] = 1.0
        self._physical_bank = (physical - mean) / std
        self._physical_bank[~cycle_mask] = 0.0

        self.foundation_experts = nn.ModuleList(
            [
                load_model(bank, (PROJECT_ROOT / root).resolve(), torch.device("cpu"))
                for bank, root in zip(banks, run_roots)
            ]
        )
        for expert in self.foundation_experts:
            self._freeze(expert)
        base_weights = torch.tensor(
            list(_get(configs, "hdh_base_weights", [0.23625, 0.23625, 0.2025, 0.325])),
            dtype=torch.float32,
        )
        if base_weights.shape != (self.expert_count,) or torch.any(base_weights < 0):
            raise ValueError("hdh_base_weights must contain four non-negative values")
        self.register_buffer("base_weights", base_weights / base_weights.sum())

        hidden_dim = int(_get(configs, "hdh_hidden_dim", int(configs.d_model)))
        feature_dims = [int(array.shape[-1]) for array in self._feature_arrays]
        source_dims = [int(configs.d_model), *feature_dims, 3]
        self.fusion = EventAlignedFusion(
            source_dims=source_dims,
            hidden_dim=hidden_dim,
            heads=int(_get(configs, "hdh_heads", configs.n_heads)),
            layers=int(_get(configs, "hdh_event_layers", 2)),
            dropout=float(_get(configs, "hdh_dropout", 0.15)),
            expert_count=self.expert_count,
            hypothesis_anchors=int(_get(configs, "hdh_hypothesis_anchors", 64)),
            correction_anchors=int(_get(configs, "hdh_correction_anchors", 64)),
            max_correction=float(_get(configs, "hdh_max_correction", 0.15)),
        )
        self.last_attention: torch.Tensor | None = None
        self.last_hypotheses: torch.Tensor | None = None
        self.last_correction: torch.Tensor | None = None

    @staticmethod
    def _freeze(module: nn.Module) -> None:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    def _load_battery_checkpoint(self, checkpoint: str) -> None:
        if not checkpoint:
            raise ValueError("HDHFormer requires hdh_init_checkpoint")
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"BatteryMFormer checkpoint not found: {path}")
        from safetensors.torch import load_file

        incompatible = self.base.load_state_dict(
            load_file(str(path), device="cpu"),
            strict=False,
        )
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "BatteryMFormer checkpoint mismatch: "
                f"missing={incompatible.missing_keys[:5]}, "
                f"unexpected={incompatible.unexpected_keys[:5]}"
            )

    def train(self, mode: bool = True) -> Model:
        super().train(mode)
        self.base.eval()
        for expert in self.foundation_experts:
            expert.eval()
        return self

    def _indices(self, file_names: list[str] | tuple[str, ...]) -> np.ndarray:
        try:
            return np.asarray(
                [self._file_to_index[str(name)] for name in file_names],
                dtype=np.int64,
            )
        except KeyError as error:
            raise KeyError(f"HDH feature bank has no battery {error.args[0]}") from error

    def _foundation_hypotheses(
        self,
        indices: np.ndarray,
        visible_mask: torch.Tensor,
        device: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        context = visible_mask.sum(dim=1).clamp_min(1) - 1
        batch_index = np.arange(len(indices))
        baseline = torch.from_numpy(
            self._soh_bank[indices, context.detach().cpu().numpy()]
        ).to(device=device, dtype=torch.float32)
        physical = torch.from_numpy(
            np.array(self._physical_bank[indices], copy=True)
        ).to(device=device, dtype=torch.float32)
        source_tokens = []
        hypotheses = []
        with torch.no_grad():
            for expert, feature_array in zip(
                self.foundation_experts,
                self._feature_arrays,
            ):
                features = torch.from_numpy(
                    np.array(feature_array[indices], copy=True)
                ).to(device=device)
                source_tokens.append(features.float())
                prediction = expert(
                    features,
                    physical,
                    visible_mask,
                    trajectory_baseline=(
                        baseline if expert.use_trajectory_baseline else None
                    ),
                )
                hypotheses.append(prediction.float())
        source_masks = [visible_mask] * len(source_tokens)
        return source_tokens, source_masks, torch.stack(hypotheses, dim=1)

    @staticmethod
    def _event_descriptors(anchor_residual: torch.Tensor) -> torch.Tensor:
        velocity = anchor_residual[:, 1:] - anchor_residual[:, :-1]
        curvature = velocity[:, 1:] - velocity[:, :-1]
        quarter = max(anchor_residual.shape[1] // 4, 1)
        activation = anchor_residual[:, :quarter].amax(dim=1)
        linear = velocity[:, quarter : 2 * quarter].mean(dim=1)
        knee = curvature.amin(dim=1)
        late = velocity[:, -quarter:].mean(dim=1)
        recovery = velocity.amax(dim=1)
        return torch.stack([activation, linear, knee, late, recovery], dim=1)

    def forward(
        self,
        cycle_curve_data: torch.Tensor,
        curve_attn_mask: torch.Tensor,
        soh_trajectory: torch.Tensor | None = None,
        trajectory_mask: torch.Tensor | None = None,
        return_components: bool = False,
        aging_condition_embedding: torch.Tensor | None = None,
        soc_input: torch.Tensor | None = None,
        soh_input: torch.Tensor | None = None,
        cycle_level_features: torch.Tensor | None = None,
        life_labels: torch.Tensor | None = None,
        return_embedding: bool = False,
        file_names: list[str] | tuple[str, ...] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        del return_components, life_labels
        if file_names is None:
            raise ValueError("HDHFormer requires batch file_names")
        visible_mask = curve_attn_mask.bool()
        indices = self._indices(file_names)
        with torch.no_grad():
            battery_output, battery_representation = self.base(
                cycle_curve_data=cycle_curve_data,
                curve_attn_mask=curve_attn_mask,
                aging_condition_embedding=aging_condition_embedding,
                soc_input=soc_input,
                soh_input=soh_input,
                cycle_level_features=cycle_level_features,
                return_embedding=True,
            )
            battery_tokens = self.base.last_source_tokens
            if battery_tokens is None:
                raise RuntimeError("BatteryMFormer did not expose source tokens")
            battery_tokens = battery_tokens.detach()
            battery_output = battery_output.detach().float()
            battery_representation = battery_representation.detach()
        foundation_tokens, foundation_masks, foundation_hypotheses = (
            self._foundation_hypotheses(indices, visible_mask, cycle_curve_data.device)
        )
        hypotheses = torch.cat(
            [foundation_hypotheses, battery_output.unsqueeze(1)],
            dim=1,
        )
        prior = torch.einsum(
            "m,bmh->bh",
            self.base_weights.to(hypotheses),
            hypotheses,
        )
        patch_count = battery_tokens.shape[1] - visible_mask.shape[1]
        battery_mask = torch.cat(
            [
                visible_mask,
                torch.ones(
                    len(visible_mask),
                    patch_count,
                    dtype=torch.bool,
                    device=visible_mask.device,
                ),
            ],
            dim=1,
        )
        physical_tokens = torch.from_numpy(
            np.array(self._physical_bank[indices], copy=True)
        ).to(device=cycle_curve_data.device, dtype=torch.float32)
        correction_anchors, descriptors, attention = self.fusion(
            [battery_tokens, *foundation_tokens, physical_tokens],
            [battery_mask, *foundation_masks, visible_mask],
            hypotheses,
        )
        correction = F.interpolate(
            correction_anchors.unsqueeze(1),
            size=self.horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        output = prior + correction
        self.last_attention = attention.detach()
        self.last_hypotheses = hypotheses.detach()
        self.last_correction = correction.detach()

        if not self.training:
            if return_embedding:
                return output, battery_representation
            return output
        if soh_trajectory is None or trajectory_mask is None:
            raise ValueError("HDHFormer training requires trajectory targets and masks")
        target_residual = soh_trajectory.float() - prior.detach()
        target_anchors = F.interpolate(
            target_residual.unsqueeze(1),
            size=correction_anchors.shape[1],
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        mask_anchors = F.adaptive_max_pool1d(
            trajectory_mask.float().unsqueeze(1),
            correction_anchors.shape[1],
        ).squeeze(1)
        correction_loss = (
            F.smooth_l1_loss(
                correction_anchors,
                target_anchors,
                beta=0.05,
                reduction="none",
            )
            * mask_anchors
        ).sum() / mask_anchors.sum().clamp_min(1.0)
        event_target = self._event_descriptors(target_anchors.detach())
        event_loss = F.smooth_l1_loss(descriptors, event_target, beta=0.02)
        velocity = correction_anchors[:, 1:] - correction_anchors[:, :-1]
        smoothness_loss = (
            (velocity[:, 1:] - velocity[:, :-1]).square().mean()
        )
        magnitude_loss = correction_anchors.square().mean()
        return (
            output,
            correction_loss,
            event_loss,
            smoothness_loss,
            magnitude_loss,
        )

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

