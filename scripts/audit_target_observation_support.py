"""Build the one-time private capacity support census, after rule freezing."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.target_observation_validity.common import verify_rule_lock
from scripts.target_observation_validity.preflight import verify_ancestry

if __name__ == "__main__":
    verify_ancestry()
    verify_rule_lock()
    from scripts.target_observation_validity.scanner import run_census
    run_census()
