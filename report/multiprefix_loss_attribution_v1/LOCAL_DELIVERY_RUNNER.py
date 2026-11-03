"""Retry bounded Windows sharing conflicts when writing audit outputs only."""
import importlib.util
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.multiprefix_loss_attribution import common as c


def main():
    c.verify_lock()
    allowed={c.PUBLIC/'LOCAL_SOURCE_DELIVERY_PROGRESS.json',
             c.PUBLIC/'LOCAL_DELIVERY_VERIFICATION.json',c.PRIVATE/'LOCAL_CORE_FILE_INDEX.json'}
    allowed={p.resolve() for p in allowed};original=c.write
    def retry_output(path,value):
        for attempt in range(40):
            try:return original(path,value)
            except PermissionError as error:
                if (os.name!='nt' or getattr(error,'winerror',None) not in (5,32,33)
                        or Path(path).resolve() not in allowed or attempt==39):raise
                time.sleep(.25)
    c.write=retry_output
    original(c.PUBLIC/'LOCAL_DELIVERY_IO_COMPATIBILITY.json',dict(
        status='BOUNDED_WINDOWS_OUTPUT_RETRY_ACTIVE',
        original_failure='WinError5_during_atomic_source_progress_replace',
        maximum_attempts_per_output=40,retry_interval_seconds=.25,
        output_file_classes=['source_progress','core_index','final_delivery_summary'],
        adapter_sha256=c.sha(Path(__file__)),
        verifier_sha256=c.sha(c.REPORT/'LOCAL_DELIVERY_CHECK.py'),
        scientific_execution_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        scientific_code_changed=False,existing_PASS_entries_preserved=True,
        new_model_forwards=0,new_optimizer_updates=0))
    spec=importlib.util.spec_from_file_location('local_delivery_check_bounded_io',c.REPORT/'LOCAL_DELIVERY_CHECK.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.main()


if __name__=='__main__':main()
