"""One architecture per process, measured with common inputs and output grids."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from efficiency_protocol.benchmark_core import benchmark_network
from runtime import arguments, benchmark_model, physical_cells, scalers, source_pack, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--gpu-uuid')
    args = parser.parse_args()
    sys.path.insert(0, str(args.root))
    from scripts.self_reference_selection.views import construct_views
    from scripts.signal_only_4lodo_epo.data import standardize
    from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    fold = 'HUST'
    pack = source_pack(args.root, fold)
    order = sorted(range(len(pack['ids'])), key=lambda i:
        hashlib.sha256(('srsr_efficiency/' + str(pack['ids'][i])).encode()).hexdigest())[:32]
    physical, mask = physical_cells(args.root, pack['ids'][order])
    raw, reference = pack['raw'][order], pack['reference'][order]
    old_scaler, ref_scaler = scalers(args.root, fold)
    model, identity = benchmark_model(args.root, args.model)
    model.eval()

    def args_factory(batch_size, device):
        return arguments(raw[:batch_size], mask[:batch_size], reference[:batch_size], model, device)

    @torch.inference_mode()
    def end_to_end(batch_size, device):
        x, support = physical[:batch_size], mask[:batch_size]
        if getattr(model, 'sr_arm', None) in ('SR-111', 'NORM', 'FUSE'):
            r, n, _ = construct_views(x, support, old_scaler, ref_scaler)
        else:
            r = standardize(x, support, old_scaler)
            n = r
        output = model(**arguments(r, support, n, model, device))
        query = output['queries'].float()
        if getattr(model, 'native_output', False):
            query = (query - .8) / .2
        encoded = query.cpu().numpy().astype(np.float64)
        dense = .8 + .2 * dense_from_queries(encoded)
        assert dense.shape == (batch_size, 5000) and np.isfinite(dense).all()
        return dense

    output_path = args.output / (args.model + '.json')
    try:
        report = benchmark_network(model, args_factory, end_to_end,
            batch_sizes=(1, 8, 32), device=args.device, gpu_uuid=args.gpu_uuid,
            warmup=10, repeats=3, iterations=30, cpu_threads=2,
            metadata=dict(identity=identity, fold=fold, input_shape=[100, 2, 150, 3],
                query_count=128, dense_output_points=5000,
                source_input_hash=hashlib.sha256(raw.tobytes()+mask.tobytes()+reference.tobytes()).hexdigest(),
                view_preprocessing='original_frozen_numpy_FP64_reference_quantiles_and_source_scalers',
                target_labels_read=False, optimizer_updates=0,
                internal_precision='official_BF16_mixer_FP32_state' if args.model=='Mamba3-Flow' else 'FP32',
                implementation='reference_selective_scan' if args.model=='MambaSL-VIQ' else 'frozen_eager_PyTorch'))
        write(output_path, report)
    except Exception as error:
        write(output_path, dict(status='FAILED_RETAINED', model=args.model,
            error_type=type(error).__name__, error=str(error), identity=identity))
        raise
    print('BENCHMARK_COMPLETE', args.model, flush=True)


if __name__ == '__main__':
    main()
