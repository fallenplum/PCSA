"""One source or gated-target evaluation under the frozen uniform FP64 rule."""
import argparse
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--name", required=True)
    parser.add_argument("--phase", choices=("source", "target"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    import runtime
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    unit = next(unit for unit in runtime.units() if unit["name"] == args.name)
    receipt = runtime.run_unit(unit, args.phase, args.device)
    print("SAMBA_FP64_UNIT", unit["name"], args.phase, receipt["status"], flush=True)


if __name__ == "__main__":
    main()
