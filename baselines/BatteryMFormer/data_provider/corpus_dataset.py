"""Dataset adapter for the locked cross-chemistry corpus format."""

from __future__ import annotations

import numpy as np
import torch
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
        archive = np.load(args.corpus_path, allow_pickle=False)
        self._data = {key: archive[key] for key in archive.files}
        archive.close()
        split = self._data["split"].astype(str)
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

    def __getitem__(self, index):
        battery, context, eol = self.samples[index]
        curve = np.asarray(self._data["cycle_curve_data"][battery], dtype=np.float32)
        curve_mask = np.zeros(100, dtype=np.float32)
        curve_mask[:context] = 1.0
        soh_input = np.asarray(self._data["soh_input"][battery], dtype=np.float32).copy()
        soh_input[context:] = 0.0
        features = np.asarray(self._data["cycle_features"][battery], dtype=np.float32)
        ce = features[:, 0:1].copy()
        ee = features[:, 1:2].copy()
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
