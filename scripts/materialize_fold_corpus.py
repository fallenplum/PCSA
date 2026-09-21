from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, materialize_fold_corpus


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "cache/fold_corpora")
    args = parser.parse_args()
    print(materialize_fold_corpus(args.dataset, args.cache_root.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

