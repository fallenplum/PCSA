from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, sha256, write_json

VENDOR = ROOT / "baselines/BatteryMFormer"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))


def load_checkpoint(model: torch.nn.Module, root: Path) -> Path:
    safe = root / "model.safetensors"
    binary = root / "pytorch_model.bin"
    if safe.is_file():
        state = load_safetensors(str(safe), device="cpu")
        checkpoint = safe
    elif binary.is_file():
        state = torch.load(binary, map_location="cpu", weights_only=True)
        checkpoint = binary
    else:
        raise FileNotFoundError(f"No model checkpoint in {root}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint/model mismatch missing={missing} unexpected={unexpected}"
        )
    return checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract leakage-safe per-cycle CPTransformer-FM tokens."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    corpus_path = args.corpus.resolve()
    checkpoint_root = args.checkpoint_root.resolve()
    output = args.output.resolve()
    saved_args = json.loads(
        (checkpoint_root / "args.json").read_text(encoding="utf-8")
    )
    if saved_args.get("model") != "CPTransformer-FM":
        raise RuntimeError("Checkpoint is not CPTransformer-FM")

    # Import only after _bootstrap has exposed the vendored baseline package.
    from models.CPTransformerFM import Model

    model = Model(SimpleNamespace(**saved_args))
    checkpoint = load_checkpoint(model, checkpoint_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    with np.load(corpus_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    curves = data["cycle_curve_data"].astype(np.float32, copy=False)
    if curves.shape[2] < 3:
        raise ValueError(f"Expected at least three curve channels, got {curves.shape}")
    curves = curves[:, :, :3]
    masks = data["cycle_attn_mask"].astype(bool, copy=False)
    features: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(curves), args.batch_size):
            stop = min(start + args.batch_size, len(curves))
            curve_batch = torch.from_numpy(curves[start:stop]).to(device)
            mask_batch = torch.from_numpy(masks[start:stop]).to(device)
            tokens = model.curve_backbone_features(curve_batch, mask_batch)
            features.append(tokens.cpu().to(torch.float16).numpy())
    feature_tensor = np.concatenate(features, axis=0)
    feature_tensor[~masks] = 0.0

    retained = {}
    for key in (
        "split", "file_name", "cycle_attn_mask", "soh_input",
        "cycle_features", "soh_trajectory", "trajectory_mask", "eol_index",
        "nominal_capacity", "canonical_dataset_id", "chemistry",
        "source_prefix", "target_domain",
    ):
        if key in data:
            retained[key] = data[key]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **retained,
        backbone_cycle_features=feature_tensor,
        backbone_name=np.asarray("cptransformer-fm-curve-encoder"),
        backbone_parameters=np.asarray(
            sum(parameter.numel() for parameter in model.parameters()),
            dtype=np.int64,
        ),
    )
    write_json(
        output.with_suffix(".manifest.json"),
        {
            "status": "complete",
            "corpus": str(corpus_path),
            "corpus_sha256": sha256(corpus_path),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "output": str(output),
            "output_sha256": sha256(output),
            "backbone_name": "cptransformer-fm-curve-encoder",
            "feature_dim": int(feature_tensor.shape[-1]),
            "feature_shape": list(feature_tensor.shape),
            "prefix_causal": True,
            "token_definition": (
                "per-cycle curve encoder before temporal mixing; each token "
                "depends only on its own observed cycle curve"
            ),
            "training_provenance": (
                "encoder weights come from the paired CPTransformer-FM model "
                "selected on the inner validation split"
            ),
            "test_labels_used_for_training_or_selection": False,
            "device": str(device),
        },
    )
    try:
        display_output = str(output.relative_to(ROOT))
    except ValueError:
        display_output = str(output)
    print(
        json.dumps(
            {
                "status": "complete",
                "output": display_output,
                "shape": list(feature_tensor.shape),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
