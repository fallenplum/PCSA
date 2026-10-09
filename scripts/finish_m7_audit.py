"""Run the frozen M7 audit with the missing helper injected externally."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import audit_m7_local_mixing_oof as audit_module
from m0_common import ids_hash
audit_module.ids_hash=ids_hash
audit_module.audit()
