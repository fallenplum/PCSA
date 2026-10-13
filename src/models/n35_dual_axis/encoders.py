"""Observable canonical-coordinate encoders; no SOC or future inputs."""
import torch
from torch import nn
from torch.nn import functional as F


class TemporalMixer(nn.Module):
    def __init__(self, width=64, kind='tcn'):
        super().__init__()
        self.kind = kind
        if kind == 'mlp':
            self.temporal = nn.Sequential(nn.Linear(100,64),nn.GELU(),nn.Linear(64,1))
        elif kind == 'attn':
            self.position = nn.Parameter(torch.zeros(1,100,width))
            self.temporal = nn.TransformerEncoderLayer(width,4,2*width,0.,batch_first=True,norm_first=True)
        else:
            self.depth = nn.ModuleList([nn.Conv1d(width,width,5,padding=2*d,dilation=d,groups=width) for d in (1,2,4)])
            self.point = nn.ModuleList([nn.Conv1d(width,width,1) for _ in range(3)])
            self.norm = nn.ModuleList([nn.LayerNorm(width) for _ in range(3)])

    def forward(self, x, mask):
        # x [B,K,M,W], with each patch independently tracking K cycles.
        b,k,m,w=x.shape
        x=x*mask[:, :, None, None].to(x.dtype)
        seq=x.permute(0,2,3,1).reshape(b*m,w,k)
        if self.kind == 'mlp':
            seq=self.temporal(seq).expand(-1,-1,k)
        elif self.kind == 'attn':
            padding=(~mask.bool())[:,None].expand(b,m,k).reshape(b*m,k)
            seq=self.temporal(seq.transpose(1,2)+self.position,src_key_padding_mask=padding).transpose(1,2)
        else:
            for i,(depth,point,norm) in enumerate(zip(self.depth,self.point,self.norm)):
                if self.kind in {'static','k1'} or (self.kind=='conv5' and i>0):
                    # Summing the same five coefficients is a true kernel-1
                    # map. All coefficient banks participate, none mixes K.
                    v=F.conv1d(seq,depth.weight.sum(-1,keepdim=True),depth.bias,groups=w)
                else:
                    v=depth(seq)
                v=point(F.gelu(v))
                seq=norm((v if self.kind=='static' else seq+v).transpose(1,2)).transpose(1,2)
        return seq.reshape(b,m,w,k).permute(0,3,1,2)*mask[:,:,None,None].to(seq.dtype)


class LocalEncoder(nn.Module):
    def __init__(self, kind='tcn', patch_size=20, width=64, channels=3, hidden=320):
        super().__init__()
        self.patch_size=patch_size; self.patch_count=300//patch_size; self.width=width
        self.projection=nn.Linear(channels*patch_size,width)
        self.norm=nn.LayerNorm(width)
        self.position=nn.Parameter(torch.empty(1,1,self.patch_count,width))
        nn.init.normal_(self.position,std=.02)
        self.mixer=TemporalMixer(width,kind)
        # Nonlinearity before permutation-invariant patch pooling is crucial.
        # No flatten/readout weights can secretly retain patch slot identity.
        self.readout=nn.Sequential(nn.Linear(width,hidden),nn.GELU(),nn.Linear(hidden,128))

    def patch_features(self, x):
        b,k,c,n=x.shape
        p=x.reshape(b,k,c,self.patch_count,self.patch_size).permute(0,1,3,2,4).reshape(b,k,self.patch_count,-1)
        return F.gelu(self.norm(self.projection(p)))

    def forward(self,x,mask,no_id=False,early_mean=False,permutation=None):
        z=self.patch_features(x)
        if early_mean: z=z.mean(2,keepdim=True).expand_as(z)
        if permutation is not None: z=z.gather(2,permutation[:,:,:,None].expand_as(z))
        z=z+(self.position.mean(2,keepdim=True) if no_id else self.position).to(z.dtype)
        z=self.mixer(z,mask)
        z=self.readout(z)
        tokens=z.mean(2)
        weights=mask[:,:,None,None].to(z.dtype)
        patch=(z*weights).sum(1)/weights.sum(1).clamp_min(1)
        return tokens,patch


class CyclePatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Linear(4*20,64)
        self.position=nn.Parameter(torch.empty(1,15,64)); nn.init.normal_(self.position,std=.02)
        self.intra=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,64))
        self.projection=nn.Sequential(nn.Linear(15*64+3,72),nn.GELU(),nn.Linear(72,128),nn.LayerNorm(128),nn.GELU())

    def forward(self,curves,physical):
        b,k,c,n=curves.shape
        x=curves.reshape(b,k,c,15,20).permute(0,1,3,2,4).reshape(b*k,15,80)
        x=self.patch(x)+self.position
        x=x+self.intra(x)
        return self.projection(torch.cat([x.reshape(b,k,-1),physical],-1))
