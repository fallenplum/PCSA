"""Run the finite source-selected QSR study from its frozen contract."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.mamba_query_observability.driver import run_all


if __name__ == "__main__":
    run_all()
