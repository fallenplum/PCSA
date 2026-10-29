"""Execute the frozen prefix-only Mamba research matrix through final delivery."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.battery_mamba_prefix_future.driver import run_all
if __name__=='__main__':run_all()
