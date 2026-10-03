"""N5P entry point: regenerate the 17 diagnostic figures."""
import sys

from n5p_pipeline import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--stage", "plots"]
    raise SystemExit(main())
