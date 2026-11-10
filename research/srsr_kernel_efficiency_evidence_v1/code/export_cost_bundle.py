"""Private, input-only portability bundle for the local deployment benchmark."""
import hashlib
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

from runtime import benchmark_model, physical_cells, scalers, source_pack, write

root = Path(sys.argv[1])
folder = Path(sys.argv[2])
folder.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
pack = source_pack(root, 'HUST')
order = sorted(range(len(pack['ids'])), key=lambda i:
    hashlib.sha256(('srsr_efficiency/' + str(pack['ids'][i])).encode()).hexdigest())[:32]
physical, mask = physical_cells(root, pack['ids'][order])
np.savez_compressed(folder/'inputs.npz', physical=physical, mask=mask,
                    raw=pack['raw'][order], reference=pack['reference'][order])
old, ref = scalers(root, 'HUST')
write(folder/'scalers.json', dict(original=old, reference=ref))
labels = ['SR-111', 'Vanilla-Mamba2-Flow', 'NORM', 'FUSE', 'BatteryMFormer-VIQ',
          'IC2ML-VIQ', 'CPTransformer-VIQ', 'PatchTST-VIQ', 'iTransformer-VIQ',
          'CPMLP-VIQ', 'TimeMixerPP-VIQ']
identities = {}
for label in labels:
    try:
        network, identity = benchmark_model(root, label)
        torch.save(network.state_dict(), folder/(label+'.pt'))
        identity['parameter_count'] = sum(p.numel() for p in network.parameters())
        identities[label] = identity
        del network
        print('EXPORTED', label, flush=True)
    except Exception as error:
        identities[label] = dict(status='FAILED', error_type=type(error).__name__, error=str(error))
        print('EXPORT_FAILED', label, error, flush=True)
write(folder/'identities.json', identities)
with tarfile.open(folder/'portable_private.tar.gz', 'w:gz') as tar:
    for file in folder.glob('*'):
        if file.suffix in ('.pt', '.json', '.npz'):
            tar.add(file, arcname='bundle/'+file.name)
    for top in ('scripts', 'src'):
        for file in (root/top).rglob('*.py'):
            tar.add(file, arcname=str(file.relative_to(root)))
    for relative in ('.cache/viq10lodo/source_authentication/bmf_ic2ml',
                     '.cache/viq10lodo_extension/source_authentication/patch_itransformer'):
        for file in (root/relative).rglob('*'):
            if file.is_file() and '__pycache__' not in file.parts:
                tar.add(file, arcname=str(file.relative_to(root)))
print('PORTABLE_BUNDLE_BYTES', (folder/'portable_private.tar.gz').stat().st_size, flush=True)
