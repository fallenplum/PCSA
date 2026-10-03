"""N5P entry point: extract the frozen H0 history representation."""
import sys

from n5p_pipeline import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--stage", "extract"]
    raise SystemExit(main())
