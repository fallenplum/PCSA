"""Shared frozen-input checks and output helpers; no fitting at import."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(name,value):
    path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))


def save_csv(name,rows):
    path=ROOT/name
    with path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def load_frozen():
    lock=read_json(ROOT/'EXECUTION_LOCK.json')
    for name in ['round_config','cohort_manifest','reuse_audit']:
        assert sha(ROOT/(name+'.json'))==lock[name+'_sha256'],name
    assert read_json(ROOT/'PREFLIGHT.json')['status']=='PASS'
    config=read_json(ROOT/'round_config.json');cohort=read_json(ROOT/'cohort_manifest.json')
    stage=Path(config['stage1_root'])
    assert sha(stage/'local_private/development_features.json')==cohort['feature_cache_sha256']
    for name,value in config['code_hashes'].items():assert sha(stage/name)==value
    return config,cohort,stage


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def metrics(y,p):
    import numpy as np
    y=np.asarray(y);p=np.asarray(p);relative=np.abs(p-y)/y
    return dict(mape_percent=float(100*relative.mean()),mae_cycles=float(np.abs(p-y).mean()),
                rmse_cycles=float(np.sqrt(((p-y)**2).mean())),risk20=float((relative>.2).mean()))
