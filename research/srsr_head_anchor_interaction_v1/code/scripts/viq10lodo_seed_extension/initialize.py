import json,platform,hashlib,torch
from scripts.signal_only_4lodo_epo.train import atomic_torch_save
from . import common as c
from scripts.common_flow_state_encoder_factorial import model as original
from scripts.signal_only_4lodo_epo.model import parameter_hash
SEEDS=c.SEEDS
def sha(p): return c.sha(p)
def main():
    c.CONFIG.mkdir(parents=True,exist_ok=True); c.PRIVATE.joinpath('initializations').mkdir(parents=True,exist_ok=True)
    entries={}
    for seed in SEEDS:
        path=c.PRIVATE/'initializations'/f'PM16_seed{seed}.pt'
        with c.process_lock(path.with_suffix('.lock')):
            net,meta=original.build('PM16',seed,require_canonical=False)
            saved={'format':'pcsa_viq_only_10lodo_flow_seed_extension_untrained_v1','model':{k:v.detach().cpu() for k,v in net.state_dict().items()},
                   'untrained':True,'arm':'PM16','seed':seed,'initial_state_sha256':parameter_hash(net)}
            if path.exists():
                existing=torch.load(path,map_location='cpu',weights_only=True)
                if existing != saved: raise RuntimeError('INITIALIZER_IDENTITY_CHANGED')
            else:
                atomic_torch_save(path,saved)
        entries[str(seed)]=dict(filename=path.name,sha256=sha(path),initial_state_sha256=saved['initial_state_sha256'],
                                  seed=seed,parameters=sum(p.numel() for p in net.parameters()),
                                  initialization_key='pcsa_viq_only_10lodo_flow_seed_extension/PM16',
                                  environment=dict(platform=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),device='cpu'),
                                  source_constructor='scripts.common_flow_state_encoder_factorial.model.build(PM16,seed,require_canonical=False)')
    c.write(c.PUBLIC/'FLOW_INITIALIZER_AUTHENTICATION.json',dict(status='AUTHENTICATED_NEW_UNTRAINED_PM16_INITIALIZERS',
        new_archives=entries,source_old_initializer_sha256=c.sha(c.ROOT/'results/viq_only_10lodo_v1/FLOW_INITIALIZER_AUTHENTICATION.json')))
    print('INITIALIZERS_COMPLETE',len(entries))
if __name__=='__main__': main()



