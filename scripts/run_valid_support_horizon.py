from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.valid_support_horizon.execution import main
if __name__=='__main__':main()
