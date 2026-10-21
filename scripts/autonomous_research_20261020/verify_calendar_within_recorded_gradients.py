"""Inspect preregistered saved training gradient metadata; no new experiment."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.autonomous_research_20261020 import calendar_within_information_models as models


def main():
    private=ROOT/'.cache/autonomous_research_20261020/calendar_within_diagnostic_information_oof_v1'
    public=ROOT/'results/autonomous_research_20261020/calendar_within_diagnostic_information_oof_v1'
    destination=public/'RECORDED_GRADIENT_VERIFICATION.json'
    if destination.exists(): raise RuntimeError('ONE_RECORDED_METADATA_INSPECTION_ONLY')
    output={}
    for fold in range(5):
        for arm in ('H','HR'):
            unit=f'fold{fold}__MLP_{arm}__seed42'; directory=private/unit
            receipt=json.loads((public/unit/'receipt.json').read_text(encoding='utf-8'))
            manifest=json.loads((directory/'ARTIFACTS.json').read_text(encoding='utf-8'))
            if hashlib.sha256((directory/'ARTIFACTS.json').read_bytes()).hexdigest()!=receipt['private_manifest_sha256']:
                raise RuntimeError('FROZEN_UNIT_MANIFEST_CHANGED')
            for name in ('model/MODEL.pt','model/MODEL_MANIFEST.json'):
                if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=manifest[name]:
                    raise RuntimeError('FROZEN_MODEL_BYTES_CHANGED')
            model=models.load_model(directory/'model')
            saved=model.state['early_gradient_observations']
            if [v['optimizer_update_before'] for v in saved]!=[0,1,2]: raise RuntimeError('EXACT_ORIGINAL_FIRST_THREE_UPDATES_REQUIRED')
            norms=[v['response_value_weight_gradient_l2'] for v in saved]
            if norms[0]!=0 or any(v is None or v<0 for v in norms): raise RuntimeError('INVALID_RECORDED_RESPONSE_GRADIENT')
            if arm=='H' and any(v!=0 for v in norms): raise RuntimeError('ZERO_RESPONSE_INPUT_HAS_NONZERO_VALUE_WEIGHT_GRADIENT')
            if arm=='HR' and not any(v>0 for v in norms[1:]): raise RuntimeError('RESPONSE_PATH_DID_NOT_START_LEARNING_IN_RECORDED_UPDATES')
            output[unit]=dict(passed=True,recorded_updates=[0,1,2],initial_response_gradient_l2=norms[0],
                maximum_recorded_postinitial_response_gradient_l2=max(norms[1:]),
                original_model_sha256=manifest['model/MODEL.pt'])
    result=dict(status='PASS_SAVED_TRAINING_GRADIENT_METADATA_ONLY',models_inspected=10,checks=output,
        scope='preregistered_original_training_gradient_path_engineering_check_not_new_sensitivity_diagnostic',
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        trusted_own_model_deserializations=10,weights_loaded_with_saved_class_but_not_modified=True,
        new_gradient_computations=0,backward_calls=0,model_forwards=0,fit_calls=0,optimizer_updates=0,
        target_response_or_grid_numeric_decodes=0,feature_information_or_causality_claim=False)
    destination.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}),flush=True)


if __name__=='__main__': main()
