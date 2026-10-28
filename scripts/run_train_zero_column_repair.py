"""Execute the bounded train-zero-column repair task through its final report."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_zero_column_repair.driver import run_all
if __name__=='__main__':run_all()
