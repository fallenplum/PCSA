"""Selected source-validation routing inference only; no fits or reselection."""
from n40_common import *
from n40_corrected_diagnostics import corrected_diagnostics
from summarize_n40 import collect
from run_n40_revision import build as revision_build
import time


def main():
    torch.set_num_threads(4)
    items=[]
    for row in collect():
        if row['cell'] not in ('E3','E4','E3R','E4R'):continue
        run=(ROOT/row['manifest_path']).parent
        manifest=json.loads((run/'manifest.json').read_text())
        cp=ROOT/manifest['checkpoint_path']
        assert sha(cp)==manifest['checkpoint_sha256']
        task=manifest['task'];sets,audit,corpus,stats=get_data(task)
        assert audit==manifest['split_audit'] and corpus==manifest['corpus_sha256']
        device=torch.device('cuda')
        factory=revision_build if row['stage']=='revision' else build
        model,_,_=factory(row['cell'],row['seed'],device)
        state=torch.load(cp,map_location='cpu',weights_only=False)
        assert thash(state['state_dict'])==manifest['selected_state_hash']
        model.load_state_dict(state['state_dict'])
        loader=DataLoader(sets['val'],batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
        path=run/'selected_decoder_diagnostics_corrected.json'
        diagnostic=corrected_diagnostics(model,loader,device)
        assert thash(model.state_dict())==manifest['selected_state_hash']
        # Standard JSON, with no NaNs or NumPy scalar serialization.
        path.write_text(json.dumps(diagnostic,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        items.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path),
            'original_diagnostic_sha256':sha(run/'selected_decoder_diagnostics.json'),
            'selected_state_hash':manifest['selected_state_hash']})
        del model;gc.collect();torch.cuda.empty_cache()
    jwrite(OUT/'ROUTING_PRECISION_RECEIPT.json',{'status':'COMPLETE','time':time.time(),
        'diagnostic_inferences':len(items),'new_training_fits':0,'inner_reassessments':0,
        'original_artifacts_changed':False,'reason':'float64 aggregation; null correlation for an exactly constant static gate',
        'source_code_sha256':{p:sha(ROOT/p) for p in ['scripts/refresh_n40_routing.py','scripts/n40_corrected_diagnostics.py']},
        'items':items})
    print(json.dumps({'selected_source_validation_diagnostics':len(items),'new_fits':0}))


if __name__=='__main__':main()
