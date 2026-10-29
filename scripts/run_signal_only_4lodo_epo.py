"""Execute the finite strict-signal experiment continuously through its report."""
import os
from pathlib import Path
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.signal_only_4lodo_epo.driver import run_all
if __name__ == '__main__':
    run_all()
