"""Metadata preparation, all-source sealing and complete-matrix inventory."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--seal-source", action="store_true")
    group.add_argument("--metadata", action="store_true")
    parser.add_argument("--rule-sha256")
    parser.add_argument("--gpu-acceptance", type=Path)
    parser.add_argument("--source-seal", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    import runtime
    if args.prepare:
        runtime.require(args.rule_sha256 and args.gpu_acceptance and args.source_seal,
                        "EXPLICIT_RULE_GPU_ACCEPTANCE_AND_ORIGINAL_SOURCE_SEAL_REQUIRED")
        result = runtime.prepare(args.rule_sha256, args.gpu_acceptance, args.source_seal)
    elif args.seal_source:
        result = runtime.seal_all_source()
    else:
        result = runtime.matrix_metadata()
    print("SAMBA_FP64_METADATA", result["status"], flush=True)


if __name__ == "__main__":
    main()
