"""Bounded serial measurement matrix over the authorized local GPU."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys

folder = Path(__file__).resolve().parent
labels = ['SR-111', 'Vanilla-Mamba2-Flow', 'NORM', 'FUSE', 'BatteryMFormer-VIQ',
          'IC2ML-VIQ', 'CPTransformer-VIQ', 'PatchTST-VIQ', 'iTransformer-VIQ',
          'CPMLP-VIQ', 'TimeMixerPP-VIQ']
random.Random(20261110).shuffle(labels)
output = folder/'private/benchmark_4060'
output.mkdir(parents=True, exist_ok=True)
events = []
for label in labels:
    receipt = output/(label+'.json')
    if receipt.exists() and json.loads(receipt.read_text()).get('status') == 'COMPLETE':
        events.append(dict(model=label, action='REUSE_CURRENT_MEASUREMENT'))
        continue
    command = [sys.executable, '-u', str(folder/'run_local_efficiency.py'),
               '--root', str(folder/'private/portable'), '--output', str(output),
               '--model', label, '--device', 'cuda']
    environment = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    with (output/(label+'.log')).open('a', encoding='utf-8') as log:
        result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    events.append(dict(model=label, action='MEASURE', exit_code=result.returncode))
    (output/'MATRIX_STATUS.json').write_text(json.dumps(dict(events=events, order=labels), indent=2))
    print('MATRIX_UNIT', label, result.returncode, flush=True)
print('MATRIX_FINISHED', len(events), flush=True)
