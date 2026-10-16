"""Optional local smoke test using the user's actual PCSA core.

NOT executed against the private core by the author of this package. All input
is synthetic; even a pass is an integration test, never a battery result.

Usage:
  python -m reference.private_core_smoke --repo-root D:/path/to/PCSA --device cpu
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch
from .n46_model import N46Adapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    source = args.repo_root / 'src/models/n1_history_query/model.py'
    if not source.is_file():
        raise FileNotFoundError(source)
    module_name = '_pcsa_n46_private_n1_core'
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import {source}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    torch.manual_seed(2024)
    base = module.N1HistoryQueryModel('N1-C0_DIRECT')
    net = N46Adapter(base).to(args.device).eval()
    curves = torch.randn(2,100,4,300,device=args.device)
    physical = torch.zeros(2,100,3,device=args.device)
    physical[:,:,0] = torch.linspace(1,.5,100,device=args.device)
    mask = torch.ones(2,100,device=args.device,dtype=torch.bool)
    z = torch.linspace(1,.5,100,device=args.device)[None].repeat(2,1)
    with torch.no_grad():
        raw = base(curves,physical,mask).trajectory_queries.float() + z[:,99,None]
        output = net(curves,physical,mask,z)
    err = float((raw-output.adapted_queries).abs().max())
    torch.testing.assert_close(raw,output.adapted_queries,rtol=1e-5,atol=1e-6)
    print(json.dumps({'scope':'synthetic_input_private_core_integration_only',
                      'status':'PASS','device':args.device,
                      'max_absolute_encoded_error':err,
                      'base_total_parameters':sum(p.numel() for p in base.parameters()),
                      'head_parameters':sum(p.numel() for p in net.head.parameters()),
                      'real_battery_data_accessed':False},indent=2))


if __name__=='__main__':
    main()
