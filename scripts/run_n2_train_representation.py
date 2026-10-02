"""Materialize source-train latents from completed N2 checkpoints."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
import _bootstrap
import run_n1a_input_attribution as n1a
from paper_bdtf.core import read_json
from src.models.n2_morphology import build_model
from run_n2_architecture_screen import FOLDS,SEED,TRAIN_VARIANTS,N2Dataset,evaluate,save_representation

def flatten(batches):
    if not batches: return {}
    def cat(key): return np.concatenate([item[key] for item in batches],axis=0)
    result={key:cat(key) for key in ('history','cycle_mask','soh_prefix','eol_index','target','target_mask','prediction')}
    result['battery_id']=np.asarray(sum((item['battery_id'] for item in batches),[])); result['dataset']=np.asarray(sum((item['dataset'] for item in batches),[]))
    keys=sorted(set().union(*(item['diagnostic'].keys() for item in batches)))
    for key in keys: result['diagnostic_'+key]=np.concatenate([item['diagnostic'][key] for item in batches],axis=0)
    return result

def main():
    config=read_json(ROOT/'configs/N1_CANDIDATE_CONFIG.json'); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for variant in TRAIN_VARIANTS:
        for fold in FOLDS:
            corpus,data,_=n1a.n1.fold_data(fold); split=data['split'].astype(str); train=np.flatnonzero(split=='train'); val=np.flatnonzero(split=='val'); stats=n1a.n1.fit_stats(data,train)
            model=build_model(variant,config).to(device); path=ROOT/'results/n2_dev'/variant/fold/f'seed{SEED}'; model.load_state_dict(torch.load(path/'best_model.pt',map_location=device,weights_only=True))
            train_loader=DataLoader(N2Dataset(data,train,stats),batch_size=32,shuffle=False,num_workers=0); _,_,train_batches=evaluate(model,train_loader,device,True); train_rep=flatten(train_batches)
            with np.load(path/'validation_representation.npz',allow_pickle=False) as val_npz: val_rep={key:val_npz[key] for key in val_npz.files}
            payload={f'train_{key}':value for key,value in train_rep.items()}; payload.update({f'val_{key}':value for key,value in val_rep.items()})
            np.savez_compressed(path/'latent_representation.npz',**payload)
    print('N2 train representations complete')

if __name__=='__main__': main()
