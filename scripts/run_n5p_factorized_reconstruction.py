"""N5P entry point: run factorized D0-D3 reconstruction."""
import sys

from n5p_pipeline import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--stage", "factorized"]
    raise SystemExit(main())
