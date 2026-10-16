"""Additional label-coordinate summaries, dependency and help-only CLI probes."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from audit import HERE,dump,sha

def main():
    details=json.loads((HERE/'local_private/label_provenance_details.json').read_text())
    out={}
    for source in ['HUST','MATR','ISU_ILCC','CALB']:
        rr=[d for d in details if d['path'].startswith(source+'/') and d['label_candidates']]
        difference=[float(d['label_candidates'][0][1])-d['cycles'] for d in rr]
        out[source]={'label_minus_recorded_count_quantiles':np.quantile(difference,[0,.25,.5,.75,1]).tolist(),
            'last_raw_cycle_number_matches_count':sum(d['cycle_last']==d['cycles'] for d in rr),
            'last_soh_quantiles':np.quantile([d['final_soh'] for d in rr if d['final_soh'] is not None],[0,.5,1]).tolist()}
    dump(HERE/'artifacts/label_coordinate_diagnostics.json',out)
    dep=HERE/'local_private/isolated_deps';code=HERE/'local_private/code_snapshot'
    base='import sys;sys.dont_write_bytecode=True;sys.path[:0]='+repr([str(dep),str(code)])+';'
    scripts={
        'batteryml_denseweight_import':base+'from batteryml.data.battery_data import BatteryData;from denseweight import DenseWeight;print("DEPENDENCIES_IMPORT_OK")',
        'official_loader_import':base+'import data_provider.data_loader;print("OFFICIAL_LOADER_IMPORT_OK")',
        'official_cli_help':base+'import runpy;sys.argv=["run_main.py","--help"];runpy.run_path('+repr(str(code/'run_main.py'))+',run_name="__main__")'}
    result={}
    for name,script in scripts.items():
        p=subprocess.run([sys.executable,'-c',script],cwd=code,capture_output=True,text=True,encoding='utf-8',errors='replace')
        result[name]={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
    dump(HERE/'artifacts/official_cli_checks.json',result)
    print(json.dumps({'label_coordinates':out,'imports':result},indent=2),flush=True)

if __name__=='__main__':main()
