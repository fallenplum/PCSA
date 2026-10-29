"""Run the finite source-only-selected Mamba state-continuation study."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.mamba_flow_v2.driver import run_all

if __name__ == '__main__':
    run_all()
