import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'compat'), str(ROOT), str(ROOT/'scripts'), str(ROOT/'baselines/BatteryMFormer')]
import torch
from torch.utils.data import DataLoader
from m6_common import cv_splits
from m0_common import SourceDataset
from src.models.m0_anchored_mamba2 import M0Model
from src.models.m1_state_audit import M1Model
from models.BatteryMFormer import Model as BatteryMFormerModel
from types import SimpleNamespace

def bm_cfg():
    return SimpleNamespace(seq_len=100, pred_len=5000, early_cycle_threshold=100,
        charge_discharge_length=300, d_model=128, d_ff=128, d_ffs=128, d_llm=1024,
        n_heads=8, e_layers=2, e_layers2=3, d_layers=4, dropout=.1,
        kernel_size=10, activation='gelu', factor=1, k_dim=512, enc_in=3,
        num_query=8, cnn_channels=16, stride=8, num_slots=64, top_k=2,
        temperature=1.0, num_segments=50, phase4_trajectory_only=True)

def main():
    split=cv_splits()[0]; ds=SourceDataset(split['data'], split['train'][:2], split['stats'])
    raw=next(iter(DataLoader(ds,batch_size=2)))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    curves=raw['curves'].to(device); physical=raw['physical'].to(device); mask=raw['cycle_mask'].to(device); prefix=raw['soh_prefix'].to(device)
    cap={'TOKEN_MLP':456,'LOCAL_CONV':456}
    for name, m in [('R0',M0Model('R0')),('R2_SPLIT',M1Model('R2_SPLIT',cap)),('R2_NO_SSM',M1Model('R2_NO_SSM',cap)),('LOCAL_CONV',M1Model('LOCAL_CONV',cap))]:
        m.to(device); m.eval(); out=m(curves,physical,mask,prefix); full=m.full_trajectory(out)
        print(name, tuple(full.shape), sum(p.numel() for p in m.parameters() if p.requires_grad), float(full.mean()))
    cfg=bm_cfg(); bm=BatteryMFormerModel(cfg).to(device); bm.eval()
    with torch.no_grad():
        out=bm(curves[:,:,:3,:], mask, aging_condition_embedding=torch.zeros(2,1,1024,device=device), soc_input=curves[:,:,3,:], soh_input=prefix.unsqueeze(-1), cycle_level_features=torch.zeros(2,100,2,device=device))
    print('BATTERY',tuple(out.shape),sum(p.numel() for p in bm.parameters() if p.requires_grad),float(out.mean()),float(out.std()))
    bm.train(); out2=bm(curves[:,:,:3,:], mask, aging_condition_embedding=torch.zeros(2,1,1024,device=device), soc_input=curves[:,:,3,:], soh_input=prefix.unsqueeze(-1), cycle_level_features=torch.zeros(2,100,2,device=device))
    print('BATTERY_TRAIN',type(out2),tuple(out2.shape))

if __name__=='__main__': main()
