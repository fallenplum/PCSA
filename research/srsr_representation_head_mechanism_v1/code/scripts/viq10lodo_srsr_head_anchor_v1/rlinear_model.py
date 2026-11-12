"""Original RLinear temporal operator with an encoded-SOH task readout.

The original inverse RevIN restores VIQ feature space. A shared final linear
readout then maps those features to encoded SOH. All loss and checkpoint
selection stay in the source-only PCSA training driver.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import torch
from torch import nn

from .rlinear_official import OFFICIAL_COMMIT, official_classes


INITIALIZATION_KEY = "pcsa_viq10lodo_srsr_head_anchor_v1_rlinear_v1"
PARAMETER_COUNT = 16630
CONFIG = {
    "seq_len": 100, "pred_len": 129, "channel": 1200,
    "individual": False, "rev": True, "drop": 0.1,
    "readout": "shared_Linear_1200_to_1_after_original_inverse_RevIN",
    "output_space": "encoded_soh", "official_commit": OFFICIAL_COMMIT,
    "auxiliary_prefixes": [40, 60, 80],
    "RevIN_statistics": "ordinary_across_100_slots_including_cleaned_padding",
}


def initialization_seed(seed):
    payload = (INITIALIZATION_KEY + "/" + str(int(seed))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**31)


def prefix_features(raw, point_mask, cutoff):
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError("RLINEAR_RAW_B_100_2_150_3_REQUIRED")
    if point_mask.dtype != torch.bool or point_mask.shape != raw.shape[:-1]:
        raise ValueError("RLINEAR_BOOLEAN_POINT_MASK_REQUIRED")
    if point_mask.device != raw.device:
        raise ValueError("RLINEAR_INPUT_MASK_DEVICE_MISMATCH")
    if not raw.is_floating_point():
        raise ValueError("RLINEAR_FLOATING_POINT_VIQ_REQUIRED")
    if int(cutoff) not in (40, 60, 80, 100):
        raise ValueError("RLINEAR_REGISTERED_CUTOFF_REQUIRED")
    allowed = torch.arange(100, device=raw.device) < int(cutoff)
    mask = point_mask & allowed[None, :, None, None]
    clean = torch.where(mask[..., None], raw, torch.zeros((), device=raw.device, dtype=raw.dtype))
    if not bool(torch.isfinite(clean).all()):
        raise ValueError("RLINEAR_FINITE_SUPPORTED_PREFIX_VIQ_REQUIRED")
    batch = len(raw)
    return torch.cat((clean.reshape(batch, 100, 900),
                      mask.reshape(batch, 100, 300).to(raw.dtype)), dim=-1)


class RLinearVIQ(nn.Module):
    def __init__(self, source_root=None):
        super().__init__()
        original_model, _ = official_classes(source_root)
        self.core = original_model(SimpleNamespace(**CONFIG))
        self.soh_readout = nn.Linear(1200, 1)
        self.register_buffer("query_records", torch.linspace(
            101, 5000, 128, dtype=torch.float64).round().long())
        self.config = dict(CONFIG)
        self.arm = "RLinear-VIQ"
        self.output_space = "encoded_soh"
        self.native_output = False
        count = sum(parameter.numel() for parameter in self.parameters())
        if count != PARAMETER_COUNT:
            raise ValueError("RLINEAR_PARAMETER_COUNT_MISMATCH_" + str(count))

    def feature_prediction(self, features):
        # The author forward also computes a same-variable MSE against y. The
        # same prediction operators are invoked here without accepting labels.
        normalized = self.core.rev(features, "norm")
        normalized = self.core.dropout(normalized)
        predicted = self.core.Linear(normalized.transpose(1, 2)).transpose(1, 2)
        return self.core.rev(predicted, "denorm")

    def forward(self, raw, point_mask, reference=None, query_records=None,
                cutoff=100, return_context=False):
        features = prefix_features(raw, point_mask, cutoff)
        predicted_features = self.feature_prediction(features)
        encoded = self.soh_readout(predicted_features).squeeze(-1)
        anchor = encoded[:, 0]
        queries = encoded[:, 1:]
        if query_records is not None:
            coordinates = torch.as_tensor(query_records, device=self.query_records.device)
            if coordinates.ndim != 1:
                raise ValueError("RLINEAR_ONE_DIMENSIONAL_QUERY_COORDINATES_REQUIRED")
            index = torch.searchsorted(self.query_records, coordinates).clamp(max=127)
            is_anchor = coordinates == int(cutoff)
            if not bool((is_anchor | (self.query_records[index] == coordinates)).all()):
                raise ValueError("RLINEAR_ONLY_REGISTERED_QUERIES_OR_CURRENT_ANCHOR_SUPPORTED")
            queries = torch.where(is_anchor[None], anchor[:, None], queries[:, index])
        result = {"queries": queries, "anchor": anchor}
        if return_context:
            result["context"] = {"record_features": features,
                                 "predicted_features": predicted_features}
        return result


def build(seed, source_root=None):
    # Set the CPU generator alone and restore its state on exit. This avoids
    # changing batch-order RNG or touching an already-active CUDA generator.
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(initialization_seed(seed))
        torch.random.set_rng_state(generator.get_state())
        with torch.device("cpu"):
            model = RLinearVIQ(source_root=source_root)
    model.initialization_key = INITIALIZATION_KEY
    model.initialization_seed = initialization_seed(seed)
    return model
