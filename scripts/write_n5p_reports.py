"""N5P entry point: rerun the complete pipeline and write final reports."""
import sys

from n5p_pipeline import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--stage", "all"]
    raise SystemExit(main())
