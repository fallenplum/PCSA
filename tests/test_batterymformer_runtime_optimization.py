from __future__ import annotations

import sys
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
BMF_ROOT = ROOT / "baselines" / "BatteryMFormer"
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(BMF_ROOT))
sys.path.insert(0, str(SCRIPTS))

from data_provider.data_factory import (  # noqa: E402
    dataloader_runtime_kwargs,
    preserve_legacy_dataloader_rng,
)
from data_provider.corpus_dataset import CorpusDatasetSOH  # noqa: E402
from run_paper_cell import baseline_command  # noqa: E402
from utils.streaming_metrics import (  # noqa: E402
    add_masked_metric_statistics_,
    masked_metric_batch_statistics,
    metrics_from_statistics,
    new_metric_totals,
)


def _numpy_metrics(pred, target, mask, threshold):
    pred_real = pred * (1.0 - threshold) + threshold
    target_real = target * (1.0 - threshold) + threshold
    valid = mask > 0
    if not valid.any():
        return 0.0, 0.0, 0.0
    errors = pred_real[valid] - target_real[valid]
    mape_valid = target_real[valid] > 0.01
    mape = (
        np.abs(errors[mape_valid] / target_real[valid][mape_valid]).mean() * 100
        if mape_valid.any()
        else 0.0
    )
    return float(mape), float(np.sqrt(np.square(errors).mean())), float(np.abs(errors).mean())


def test_streaming_metrics_match_legacy_numpy_path():
    generator = np.random.default_rng(2024)
    pred = generator.normal(0.5, 0.2, size=(11, 137)).astype(np.float32)
    target = generator.uniform(0.05, 1.0, size=(11, 137)).astype(np.float32)
    mask = (generator.random(size=(11, 137)) > 0.2).astype(np.float32)
    expected = _numpy_metrics(pred, target, mask, 0.8)

    totals = new_metric_totals("cpu")
    for start, stop in ((0, 3), (3, 8), (8, 11)):
        stats = masked_metric_batch_statistics(
            torch.from_numpy(pred[start:stop]),
            torch.from_numpy(target[start:stop]),
            torch.from_numpy(mask[start:stop]),
            0.8,
        )
        add_masked_metric_statistics_(totals, stats)
    actual = metrics_from_statistics(totals)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_streaming_metrics_empty_mask_matches_legacy_zero_contract():
    values = torch.ones((2, 5), dtype=torch.float32)
    totals = new_metric_totals("cpu")
    add_masked_metric_statistics_(
        totals,
        masked_metric_batch_statistics(values, values, torch.zeros_like(values), 0.8),
    )
    assert metrics_from_statistics(totals) == (0.0, 0.0, 0.0)


def test_streaming_metrics_exclude_invalid_nan_and_zero_mape_targets():
    pred = torch.tensor([[float("nan"), -4.0, 0.5]], dtype=torch.float32)
    target = torch.tensor([[0.5, -4.0, 0.4]], dtype=torch.float32)
    mask = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float32)
    totals = new_metric_totals("cpu")
    add_masked_metric_statistics_(
        totals, masked_metric_batch_statistics(pred, target, mask, 0.8)
    )
    actual = metrics_from_statistics(totals)
    expected = _numpy_metrics(pred.numpy(), target.numpy(), mask.numpy(), 0.8)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_dataloader_worker_options_remain_valid_at_zero_workers():
    zero = dataloader_runtime_kwargs(
        SimpleNamespace(
            num_workers=0,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        )
    )
    assert zero == {"num_workers": 0, "pin_memory": True}

    parallel = dataloader_runtime_kwargs(
        SimpleNamespace(
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=3,
        )
    )
    assert parallel == {
        "num_workers": 4,
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 3,
    }

    validation = dataloader_runtime_kwargs(
        SimpleNamespace(
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=1,
        ),
        flag="val",
    )
    assert validation["num_workers"] == 4
    assert validation["persistent_workers"] is False
    assert validation["prefetch_factor"] == 1


def test_persistent_workers_preserve_legacy_shuffle_and_cpu_rng():
    dataset = torch.utils.data.TensorDataset(torch.arange(100))

    def run(num_workers, persistent_workers, compensate):
        torch.manual_seed(42)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=16,
            shuffle=True,
            num_workers=num_workers,
            persistent_workers=persistent_workers,
        )
        orders = []
        rng_values = []
        for _ in range(3):
            if compensate:
                preserve_legacy_dataloader_rng(loader)
            orders.append(torch.cat([batch[0] for batch in loader]).tolist())
            rng_values.append(float(torch.rand(())))
        return orders, rng_values

    legacy = run(0, False, False)
    optimized = run(2, True, True)
    assert optimized == legacy


def test_paper_cell_uses_one_configurable_num_workers_option():
    command = baseline_command(
        "CPTransformer-FM",
        42,
        Path("corpus.npz"),
        Path("outputs/li_lodo/CALCE/CPTransformer-FM/seed42"),
        {"lradj": "constant", "num_workers": 0, "batch_size": 512},
        Path("split.json"),
    )
    assert command.count("--num_workers") == 1
    assert command[command.index("--num_workers") + 1] == "4"
    assert "--pin_memory" in command
    assert "--persistent_workers" in command
    assert command[command.index("--batch_size") + 1] == "512"


def test_corpus_dataset_worker_pickle_is_small_and_reopens_lazily(tmp_path):
    corpus_path = tmp_path / "corpus.npz"
    np.savez_compressed(
        corpus_path,
        split=np.asarray(["train"]),
        file_name=np.asarray(["battery_0"]),
        soh_input=np.ones((1, 100), dtype=np.float32),
        cycle_features=np.ones((1, 100, 2), dtype=np.float32),
        cycle_attn_mask=np.ones((1, 100), dtype=np.float32),
        cycle_curve_data=np.ones((1, 100, 3, 4), dtype=np.float32),
        trajectory_mask=np.ones((1, 5000), dtype=np.float32),
        soh_trajectory=np.ones((1, 5000), dtype=np.float32),
    )
    args = SimpleNamespace(
        corpus_path=str(corpus_path),
        physical_feature_mode="train_fold_zscore",
        d_llm=8,
        prefixes=[1],
        num_workers=4,
    )
    dataset = CorpusDatasetSOH(args, flag="train")
    payload = pickle.dumps(dataset)
    restored = pickle.loads(payload)

    assert len(payload) < 10_000
    assert Path(dataset.worker_cache_path, "complete.json").exists()
    assert isinstance(dataset._data["cycle_curve_data"], np.memmap)
    assert restored._data is None
    sample = restored[0]
    assert restored._data is not None
    assert sample["soh_trajectory"].shape == (5000,)
    assert sample["aging_condition_embedding"].shape == (1, 8)


def test_corpus_dataset_zero_workers_keeps_legacy_in_memory_path(tmp_path):
    corpus_path = tmp_path / "corpus.npz"
    np.savez_compressed(
        corpus_path,
        split=np.asarray(["train"]),
        file_name=np.asarray(["battery_0"]),
        soh_input=np.ones((1, 100), dtype=np.float32),
        cycle_features=np.ones((1, 100, 2), dtype=np.float32),
        cycle_attn_mask=np.ones((1, 100), dtype=np.float32),
        cycle_curve_data=np.ones((1, 100, 3, 4), dtype=np.float32),
        trajectory_mask=np.ones((1, 5000), dtype=np.float32),
        soh_trajectory=np.ones((1, 5000), dtype=np.float32),
    )
    dataset = CorpusDatasetSOH(
        SimpleNamespace(
            corpus_path=str(corpus_path),
            physical_feature_mode="none",
            d_llm=8,
            prefixes=[1],
            num_workers=0,
        ),
        flag="train",
    )
    assert dataset.worker_cache_path == ""
    assert not isinstance(dataset._data["cycle_curve_data"], np.memmap)
