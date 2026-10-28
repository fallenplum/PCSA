"""Run the preregistered kernel comparison and independent MATR protocol repeat."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.regularized_nonlinear_matr.driver import run_all
if __name__=='__main__':run_all()
