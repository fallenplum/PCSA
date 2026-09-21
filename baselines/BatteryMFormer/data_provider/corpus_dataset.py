"""Dataset adapter for the locked cross-chemistry corpus format."""

from __future__ import annotations

import json
import os
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset


class CorpusDatasetSOH(Dataset):
    """Expand one prebuilt battery corpus into official prefix samples.

    The corpus stores the longest (100-cycle) view for each battery.  Prefix
    samples are reconstructed here so training/validation use exactly the same
    future-trajectory task as the official loader without rereading raw files.
    """

    def __init__(self, args, flag="train", max_trajectory_len=5000, **_kwargs):
        self.flag = flag
        self.max_trajectory_len = max_trajectory_len
        self.corpus_path = str(Path(args.corpus_path).resolve())
        self.use_worker_cache = int(getattr(args, "num_workers", 0)) > 0
        self.worker_cache_path = (
            str(self._prepare_worker_cache()) if self.use_worker_cache else ""
        )
        self._data = self._load_corpus()
        split = self._data["split"].astype(str)
        self.physical_feature_mode = getattr(
            args, "physical_feature_mode", "none"
        )
        self.physical_mean = np.zeros(3, dtype=np.float32)
        self.physical_std = np.ones(3, dtype=np.float32)
        if self.physical_feature_mode == "train_fold_zscore":
            raw_physical = np.concatenate(
                [
                    self._data["soh_input"][..., None],
                    self._data["cycle_features"],
                ],
                axis=-1,
            ).astype(np.float32)
            train_mask = (
                (split == "train")[:, None]
                & self._data["cycle_attn_mask"].astype(bool)
            )
            train_values = raw_physical[train_mask]
            if not len(train_values):
                raise ValueError("No train-fold physical features for z-score")
            self.physical_mean = train_values.mean(axis=0).astype(np.float32)
            self.physical_std = train_values.std(axis=0).astype(np.float32)
            self.physical_std[self.physical_std < 1e-6] = 1.0
        elif self.physical_feature_mode != "none":
            raise ValueError(
                f"Unsupported physical_feature_mode={self.physical_feature_mode}"
            )
        indices = np.flatnonzero(split == flag)
        if not len(indices) and flag != "test":
            raise ValueError(f"Corpus has no '{flag}' batteries: {args.corpus_path}")
        self._battery_indices = indices.astype(np.int64)
        self.files = [str(x) for x in self._data["file_name"][indices]]
        self.label_scaler = None
        self.samples = []
        # A fixed zero condition vector avoids target-domain metadata exposure.
        condition_dim = int(getattr(args, "d_llm", 1024))
        self.condition_dim = condition_dim
        for battery in indices:
            # Some source feature corpora store a standardized eol_index.  The
            # trajectory mask retains the authoritative original cycle index.
            trajectory_positions = np.flatnonzero(self._data["trajectory_mask"][battery])
            eol = int(trajectory_positions[-1] + 1) if len(trajectory_positions) else 0
            if eol <= 1:
                continue
            max_prefix = min(100, int(self._data["cycle_attn_mask"][battery].sum()))
            prefixes = getattr(args, "prefixes", None)
            context_values = prefixes if prefixes is not None else range(1, max_prefix + 1)
            for context in context_values:
                if int(context) < 1 or int(context) > max_prefix:
                    continue
                # Store only references and the prefix length.  Materializing
                # full curves/5000-step targets for every prefix would multiply
                # the corpus memory footprint by 100x.
                self.samples.append((int(battery), int(context), int(eol)))
        if not self.samples and flag != "test":
            raise ValueError(f"No usable samples in {args.corpus_path} ({flag})")

    def __len__(self):
        return len(self.samples)

    def _prepare_worker_cache(self):
        """Materialize an immutable, memory-mappable view of the NPZ once.

        Compressed NPZ members cannot be memory mapped.  Letting every worker
        decompress the full archive avoids pipe serialization but multiplies
        host memory by the number of persistent train/validation workers.  An
        identity-keyed sidecar preserves every dtype/value while allowing all
        processes to share the operating-system page cache.
        """
        source = Path(self.corpus_path)
        source_stat = source.stat()
        cache_dir = source.parent / (
            f".{source.stem}.worker_cache_v1_"
            f"{source_stat.st_size}_{source_stat.st_mtime_ns}"
        )
        manifest_path = cache_dir / "complete.json"
        if manifest_path.exists():
            return cache_dir

        cache_dir.mkdir(parents=True, exist_ok=True)
        archive = np.load(source, allow_pickle=False)
        try:
            keys = list(archive.files)
            for key in keys:
                target = cache_dir / f"{key}.npy"
                if target.exists():
                    continue
                temporary = cache_dir / f"{key}.{os.getpid()}.tmp"
                with temporary.open("wb") as handle:
                    np.save(handle, archive[key], allow_pickle=False)
                os.replace(temporary, target)
        finally:
            archive.close()

        manifest = {
            "source": str(source),
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "keys": keys,
        }
        temporary_manifest = cache_dir / f"complete.{os.getpid()}.tmp"
        temporary_manifest.write_text(json.dumps(manifest), encoding="utf-8")
        os.replace(temporary_manifest, manifest_path)
        return cache_dir

    def _load_corpus(self):
        """Map corpus arrays in the process that will consume them.

        Windows DataLoader workers use ``spawn``.  Serializing the complete
        corpus through each worker pipe can truncate the pickle for the formal
        Na/Zn archives.  Workers therefore receive only dataset metadata and
        reopen the immutable sidecar locally on first access.
        """
        if not self.use_worker_cache:
            archive = np.load(self.corpus_path, allow_pickle=False)
            try:
                return {key: archive[key] for key in archive.files}
            finally:
                archive.close()

        cache_dir = Path(self.worker_cache_path)
        manifest = json.loads(
            (cache_dir / "complete.json").read_text(encoding="utf-8")
        )
        return {
            # Copy-on-write mappings are writable from PyTorch's perspective
            # without mutating the shared cache or eagerly duplicating arrays.
            key: np.load(cache_dir / f"{key}.npy", mmap_mode="c", allow_pickle=False)
            for key in manifest["keys"]
        }

    def _ensure_data(self):
        if self._data is None:
            self._data = self._load_corpus()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_data"] = None
        return state

    def __getitem__(self, index):
        self._ensure_data()
        battery, context, eol = self.samples[index]
        curve = np.asarray(self._data["cycle_curve_data"][battery], dtype=np.float32)
        curve_mask = np.zeros(100, dtype=np.float32)
        curve_mask[:context] = 1.0
        soh_input = np.asarray(self._data["soh_input"][battery], dtype=np.float32).copy()
        features = np.asarray(self._data["cycle_features"][battery], dtype=np.float32)
        physical = np.concatenate([soh_input[:, None], features], axis=-1)
        if self.physical_feature_mode == "train_fold_zscore":
            physical = (physical - self.physical_mean) / self.physical_std
        soh_input = physical[:, 0].copy()
        ce = physical[:, 1:2].copy()
        ee = physical[:, 2:3].copy()
        soh_input[context:] = 0.0
        ce[context:] = 0.0
        ee[context:] = 0.0
        target = np.asarray(self._data["soh_trajectory"][battery], dtype=np.float32)
        mask = np.zeros(self.max_trajectory_len, dtype=np.float32)
        mask[context:min(eol, self.max_trajectory_len)] = 1.0
        file_name = str(self._data["file_name"][battery])
        return {
            "soh_trajectory": torch.from_numpy(target).float(),
            "trajectory_mask": torch.from_numpy(mask).float(),
            "cycle_curve_data": torch.from_numpy(curve).float(),
            "curve_attn_mask": torch.from_numpy(curve_mask).float(),
            "soh_input": torch.from_numpy(soh_input.reshape(-1, 1)).float(),
            "eol_index": torch.tensor([eol], dtype=torch.float32),
            "aging_condition_embedding": torch.zeros((1, self.condition_dim), dtype=torch.float32),
            "CEs": torch.from_numpy(ce).float(),
            "EEs": torch.from_numpy(ee).float(),
            "file_name": file_name,
        }
