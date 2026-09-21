from __future__ import annotations

import sys
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "baselines/BatteryMFormer"
sys.path.insert(0, str(VENDOR))

from models.CPTransformerFM import Model  # noqa: E402


def config() -> SimpleNamespace:
    return SimpleNamespace(
        task_name="soh_forecast",
        seq_len=1,
        pred_len=12,
        d_model=8,
        d_ff=16,
        n_heads=2,
        e_layers=2,
        d_layers=1,
        dropout=0.0,
        activation="gelu",
        factor=1,
        charge_discharge_length=5,
        early_cycle_threshold=4,
        input_mode="current_voltage",
    )


def inputs():
    torch.manual_seed(7)
    curves = torch.randn(2, 4, 3, 5)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.float32)
    physical = torch.randn(2, 4, 3)
    return curves, mask, physical[..., :1], physical[..., 1:]


def test_feature_matched_cptransformer_uses_soh_ce_ee():
    model = Model(config()).eval()
    curves, mask, soh, ce_ee = inputs()
    with torch.inference_mode():
        first = model(curves, mask, soh_input=soh, cycle_level_features=ce_ee)
        changed = model(
            curves,
            mask,
            soh_input=soh + mask.unsqueeze(-1) * 0.5,
            cycle_level_features=ce_ee,
        )
    assert first.shape == (2, 12)
    assert not torch.allclose(first, changed)


def test_masked_future_descriptors_do_not_change_prediction():
    model = Model(config()).eval()
    curves, mask, soh, ce_ee = inputs()
    changed_soh = soh.clone()
    changed_features = ce_ee.clone()
    changed_soh[1, 2:] = 1000
    changed_features[1, 2:] = -1000
    with torch.inference_mode():
        first = model(curves, mask, soh_input=soh, cycle_level_features=ce_ee)
        changed = model(
            curves,
            mask,
            soh_input=changed_soh,
            cycle_level_features=changed_features,
        )
    assert torch.allclose(first[1], changed[1], atol=1e-6, rtol=1e-6)


def test_extracted_curve_tokens_are_per_cycle_prefix_causal():
    model = Model(config()).eval()
    curves, mask, _, _ = inputs()
    changed = curves.clone()
    changed[:, 2] += 100
    with torch.inference_mode():
        first = model.curve_backbone_features(curves, mask)
        second = model.curve_backbone_features(changed, mask)
    assert torch.allclose(first[:, :2], second[:, :2], atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(first[1, 2:]) == 0


def test_cptransformer_feature_archive_extractor(tmp_path: Path):
    cfg = config()
    saved = {**vars(cfg), "model": "CPTransformer-FM"}
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "args.json").write_text(json.dumps(saved), encoding="utf-8")
    save_file(Model(cfg).state_dict(), str(checkpoint / "model.safetensors"))

    rng = np.random.default_rng(4)
    mask = np.asarray([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=bool)
    corpus = tmp_path / "corpus.npz"
    np.savez_compressed(
        corpus,
        split=np.asarray(["train", "test"]),
        file_name=np.asarray(["train_cell", "test_cell"]),
        cycle_attn_mask=mask,
        cycle_curve_data=rng.normal(size=(2, 4, 4, 5)).astype(np.float32),
        soh_input=rng.normal(size=(2, 4)).astype(np.float32),
        cycle_features=rng.normal(size=(2, 4, 2)).astype(np.float32),
        soh_trajectory=rng.normal(size=(2, 12)).astype(np.float32),
        trajectory_mask=np.ones((2, 12), dtype=bool),
        eol_index=np.asarray([12, 12], dtype=np.float32),
        nominal_capacity=np.asarray([1.0, 1.0], dtype=np.float32),
        canonical_dataset_id=np.asarray(["A", "B"]),
        chemistry=np.asarray(["Li-ion", "Li-ion"]),
    )
    output = tmp_path / "features.npz"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/extract_cptransformer_cycle_features.py"),
            "--corpus", str(corpus),
            "--checkpoint-root", str(checkpoint),
            "--output", str(output),
            "--batch-size", "2",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    with np.load(output, allow_pickle=False) as archive:
        features = archive["backbone_cycle_features"]
        assert features.shape == (2, 4, 8)
        assert str(archive["backbone_name"].item()) == (
            "cptransformer-fm-curve-encoder"
        )
        assert np.count_nonzero(features[1, 2:]) == 0
