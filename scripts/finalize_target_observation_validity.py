"""Close the authorized zero-fit audit; never starts the future refit list."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.target_observation_validity.finalize import finalize_audit

if __name__ == "__main__":
    print(finalize_audit())
