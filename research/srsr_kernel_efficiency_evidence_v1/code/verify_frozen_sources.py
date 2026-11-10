"""Independent FP32, correct-unit source replay for kernel-risk pairings."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from runtime import FOLDS, SEEDS, arguments, flow_checkpoint, flow_model, sha, source_pack, write

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
opts = parser.parse_args()
sys.path.insert(0, str(opts.root))
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
rows = []
for fold in FOLDS:
    pack = source_pack(opts.root, fold)
    for seed in SEEDS:
        for arm in ('Vanilla-Mamba2-Flow', 'SR-111'):
            try:
                checkpoint, receipt, digest = flow_checkpoint(opts.root, arm, fold, seed)
            except FileNotFoundError:
                continue
            source = checkpoint.parent/'source_validation.npz'
            if not source.exists():
                source = checkpoint.parent/'source.npz'
            with np.load(source, allow_pickle=False) as archive:
                expected = archive['queries'].copy()
                np.testing.assert_array_equal(archive['ids'], pack['ids'])
                np.testing.assert_array_equal(archive['target_encoded'], pack['target_encoded'])
                np.testing.assert_array_equal(archive['score_mask'], pack['score_mask'])
            network, identity = flow_model(opts.root, arm, fold, seed)
            network.cuda().eval()
            predictions = []
            with torch.inference_mode():
                for start in range(0, len(pack['raw']), 8):
                    index = slice(start, start+8)
                    result = network(**arguments(pack['raw'][index], pack['point_mask'][index],
                        pack['reference'][index], network, 'cuda'))
                    predictions.append(result['queries'].cpu().numpy())
            actual = np.concatenate(predictions)
            maximum = float(np.abs(actual - expected).max())
            row = dict(fold=fold, seed=seed, arm=arm, checkpoint_sha256=digest,
                source_archive_sha256=sha(source), maximum_query_difference_encoded=maximum,
                absolute_tolerance_encoded=5e-5, input_target_support_identity='EXACT',
                status='PASS' if maximum <= 5e-5 else 'FAIL')
            rows.append(row)
            write(opts.output, dict(rows=rows, status='RUNNING', optimizer_updates=0))
            print('REPLAY', fold, seed, arm, row['status'], maximum, flush=True)
            del network
            torch.cuda.empty_cache()
write(opts.output, dict(status='PASS' if all(r['status']=='PASS' for r in rows) else 'FAILED',
    units=len(rows), rows=rows, optimizer_updates=0, precision='FP32', role='source_validation'))
