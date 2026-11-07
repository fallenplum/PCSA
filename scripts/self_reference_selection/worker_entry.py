"""Import-safe remote launcher for the isolated frozen-controller worker."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.self_reference_selection.worker import main


if __name__ == '__main__':
    main()
