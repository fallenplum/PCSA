"""Serialization-only compatibility wrapper; frozen N35 code stays unchanged.

The P1 gate uses Python sum on NumPy booleans, producing np.int32. The
stdlib JSON encoder cannot serialize this scalar. Converting the scalar
to its identical Python value changes neither gate thresholds nor scores.
"""
import json,sys
import numpy as np

original_default=json.JSONEncoder.default
def scalar_default(self,value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    return original_default(self,value)
json.JSONEncoder.default=scalar_default

import run_n35_batch
from n35_common import ROOT,OUT,sha,jwrite

if __name__=='__main__':
    jwrite(OUT/'SERIALIZATION_REPAIR.json',{'scope':'JSON_NUMPY_SCALAR_ONLY','reason':'np.int32 positive_tasks count raised after all128 P1 fits completed','wrapper_sha256':sha(__file__),'frozen_core_code_modified':False,'model_loss_threshold_or_initialization_changed':False,'training_results_reused':True,'command':'D:/Anaconda/envs/tslib/python.exe scripts/continue_n35_reporting.py --stage all --resume --max-gpu-hours 48'})
    run_n35_batch.main()
