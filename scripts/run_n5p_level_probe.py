"""N5P entry point: run first-future-target level probes."""
import sys

from n5p_pipeline import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--stage", "probes"]
    raise SystemExit(main())
