"""Recompute saved selected predictions without any model construction."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.target_observation_validity.common import PRIVATE, verify_rule_lock
from scripts.target_observation_validity.preflight import verify_ancestry

if __name__ == "__main__":
    verify_ancestry()
    verify_rule_lock()
    from scripts.target_observation_validity.impact import run_impact
    from scripts.target_observation_validity.scoring import run_scoring
    from scripts.target_observation_validity.correction import active_census_path
    index = active_census_path()
    run_impact(index)
    run_scoring(index)
