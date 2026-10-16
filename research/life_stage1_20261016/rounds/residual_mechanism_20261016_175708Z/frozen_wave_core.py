"""Physical-prefix views and small models. No labels enter input construction."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
K=100
ARMS=('stats_mlp','wave_cnn','stats_wave','et_wave_residual')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(name,value):
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))


def resample_physical(raw,budget=K):
    """V [V], I [A], charge/discharge Q [Ah]; phase-relative record coordinate."""
    cycles=raw['cycle_data'][:budget]
    if len(cycles)!=budget:raise ValueError('Unavailable retained-prefix budget')
    nominal=float(raw['nominal_capacity_in_Ah'])
    if not np.isfinite(nominal) or nominal<=0:raise ValueError('Bad nominal capacity')
    output=[];removed=0
    for cycle in cycles:
        arrays=[np.asarray(cycle[key],dtype=float) for key in
                ('voltage_in_V','current_in_A','charge_capacity_in_Ah','discharge_capacity_in_Ah')]
        if len({len(a) for a in arrays})!=1:raise ValueError('Unequal point counts')
        v,current,qc,qd=arrays
        phases=[]
        for direction,q in ((1,qc),(-1,qd)):
            finite=np.isfinite(v)&np.isfinite(current)&np.isfinite(q)
            select=finite & (direction*current>=.01*nominal)
            removed+=int((~finite).sum())
            if select.sum()<2:raise ValueError('Insufficient finite charge/discharge points')
            values=np.stack([v[select],current[select],q[select]])
            old=np.linspace(0,1,values.shape[1]);new=np.linspace(0,1,150)
            phases.append(np.stack([np.interp(new,old,a) for a in values]))
        output.append(np.concatenate(phases,axis=1))
    w=np.asarray(output,dtype=np.float32)
    if not np.isfinite(w).all():raise ValueError('Nonfinite visible waveform')
    return w,{'nonfinite_phase_points_removed':removed}


def wave_statistics(w,mask=None):
    w=np.asarray(w,dtype=np.float64)
    if mask is not None:
        mask=np.asarray(mask,dtype=bool)
        if not mask.any() or not np.array_equal(mask,np.arange(len(mask))<mask.sum()):
            raise ValueError('Statistics require a nonempty right-padded prefix')
        w=w[mask]
    if w.shape[1:]!=(3,300) or not np.isfinite(w).all():raise ValueError('Bad physical view')
    point=np.linspace(-.5,.5,150);denom=float(point@point)
    per_cycle=[]
    for phase in (w[:,:,:150],w[:,:,150:]):
        slope=(phase*point).sum(-1)/denom
        per_cycle.append(np.concatenate([phase.mean(-1),phase.std(-1),phase.min(-1),phase.max(-1),slope],axis=1))
    a=np.concatenate(per_cycle,axis=1)
    cycle=np.arange(len(a),dtype=float);cycle-=cycle.mean()
    slope=(cycle[:,None]*(a-a.mean(0))).sum(0)/max(float(cycle@cycle),1.)
    return np.concatenate([a[0],a[-1],a.mean(0),a.std(0),a[-1]-a[0],slope]).astype(np.float32)


def fit_wave_scaler(w):
    """Caller must pass FIT cells only; global channel scaling is invertible."""
    w=np.asarray(w,dtype=np.float64)
    return w.mean(axis=(0,1,3)),np.maximum(w.std(axis=(0,1,3)),1e-6)


def normalize_wave(w,mean,std,mask=None):
    z=(np.asarray(w)-np.asarray(mean)[None,None,:,None])/np.asarray(std)[None,None,:,None]
    if mask is not None:z=np.where(np.asarray(mask)[:,:,None,None],z,0.)
    return z.astype(np.float32)


def folds(cells):
    order=sorted(range(len(cells)),key=lambda i:hashlib.sha256(('wave_oof|'+cells[i]).encode()).hexdigest())
    return [np.array(order[j::3],dtype=int) for j in range(3)]


def oof_log_predictions(x,y,cells,seed,fit_predict):
    prediction=np.empty(len(y));trace=[];all_ids=np.arange(len(y))
    for j,held in enumerate(folds(cells)):
        train=np.setdiff1d(all_ids,held)
        assert not set(train)&set(held)
        prediction[held]=fit_predict(x[train],y[train],x[held],seed)
        trace.append({'fold':j,'train_cells':[cells[i] for i in train],
                      'held_cells':[cells[i] for i in held],'seed':seed})
    return prediction,trace


class WaveEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.point=nn.Sequential(nn.Conv1d(3,8,5,stride=3,padding=2),nn.GELU(),
                                 nn.Conv1d(8,16,5,stride=3,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(1))
        self.temporal1=nn.Conv1d(16,16,3,padding=1)
        self.temporal2=nn.Conv1d(16,16,3,padding=1)
    def forward(self,w,mask):
        b,length,channels,points=w.shape
        if channels!=3 or points!=300:raise ValueError('Canonical 3x300 points required; point padding is rejected')
        lengths=mask.long().sum(1)
        expected=torch.arange(length,device=w.device)[None,:]<lengths[:,None]
        if torch.any(lengths<=0) or not torch.equal(mask,expected):raise ValueError('Right-padded prefix mask required')
        w=torch.where(mask[:,:,None,None],w,0.)
        h=self.point(w.reshape(b*length,3,300)).reshape(b,length,16)
        h=torch.where(mask[:,:,None],h,0.).transpose(1,2)
        h=torch.nn.functional.gelu(self.temporal1(h));h=torch.where(mask[:,None,:],h,0.)
        h=torch.nn.functional.gelu(self.temporal2(h));h=torch.where(mask[:,None,:],h,0.)
        h=h.transpose(1,2)
        last=h[torch.arange(b,device=w.device),lengths-1]
        mean=h.sum(1)/lengths[:,None]
        return torch.cat([h[:,0],last,mean],dim=1)


class SmallModel(nn.Module):
    def __init__(self,arm,stats_dim=242):
        super().__init__();self.arm=arm
        if arm=='stats_mlp':
            self.head=nn.Sequential(nn.Linear(stats_dim,32),nn.GELU(),nn.Linear(32,32),nn.GELU(),nn.Linear(32,1))
        else:
            self.wave=WaveEncoder()
            if arm=='stats_wave':
                self.stats=nn.Sequential(nn.Linear(stats_dim,8),nn.GELU())
                self.head=nn.Sequential(nn.Linear(56,72),nn.GELU(),nn.Linear(72,1))
            elif arm in ('wave_cnn','et_wave_residual'):
                self.head=nn.Sequential(nn.Linear(48,128),nn.GELU(),nn.Linear(128,1))
            else:raise ValueError(arm)
    def forward(self,w,stats,mask):
        if self.arm=='stats_mlp':return self.head(stats).squeeze(-1)
        z=self.wave(w,mask)
        if self.arm=='stats_wave':z=torch.cat([z,self.stats(stats)],dim=1)
        return self.head(z).squeeze(-1)
