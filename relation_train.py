"""No hand-written pairing, sign decoder or search inside the learner."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from relation_data import X,bank,draw
from meta_train import Meta,DEVICE

ROOT = Path('relation_runs')
SEEDS = (2501,2502,2503)
ARMS = ('transformer','relative','raw')


class Relate(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind=='raw':
            self.proj = nn.Sequential(nn.Linear(12,48),nn.SiLU(),nn.Linear(48,24))
        else:
            self.proj = nn.Linear(6,24,bias=False)
        self.value = nn.Sequential(nn.Linear(2,32),nn.SiLU(),nn.Linear(32,12))
        self.mix = nn.Sequential(nn.Linear(13,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
        self.bias = nn.Parameter(torch.tensor(-3.))
        self.register_buffer('pairs',torch.triu_indices(32,32,1))

    def embed(self,a,b):
        if self.kind=='relative':
            return self.proj(a*b)
        return self.proj(torch.cat([a,b],-1))+self.proj(torch.cat([b,a],-1))

    def forward(self,x,y,q):
        i,j = self.pairs.unbind()
        keys = self.embed(x[:,i],x[:,j])
        candidates = self.embed(x,q[:,None].expand_as(x))
        values = self.value(torch.stack([y[:,i],y[:,j]],-1))
        attn = (candidates@keys.transpose(1,2)/4+self.bias).sigmoid()
        summary = attn@values
        gate,logit = self.mix(torch.cat([summary,y[:,:,None]],-1)).unbind(-1)
        return (gate.softmax(1)*logit).sum(1)


def build(k):
    return Meta(k) if k=='transformer' else Relate(k)


def train(k,s,tables,steps=2400,builder=build,sampler=draw):
    folder = ROOT/f'{k}-{s}'
    if (folder/'model.pt').exists():
        return
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(s)
    m = builder(k).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(),lr=.003)
    w,ids = sampler(s,64,steps)
    x = torch.tensor(X*2-1,dtype=torch.float32,device=DEVICE)
    y = torch.tensor(tables[w[:,:,None],ids]*2-1,dtype=torch.float32,device=DEVICE)
    ids = torch.tensor(ids,dtype=torch.int32,device=DEVICE)
    curve = []
    start = time.perf_counter()
    for t in range(steps):
        if t==2000:
            opt.param_groups[0]['lr'] = .0006
        z = m(x[ids[t,:,:32]],y[t,:,:32],x[ids[t,:,32]])
        margin = z*y[t,:,32]
        loss = F.softplus(-margin).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        curve.append(torch.stack([loss.detach(),(margin.detach()>0).float().mean()]))
    curve = torch.stack(curve).cpu().numpy()
    assert np.isfinite(curve).all()
    cfg = dict(seed=s,kind=k,params=sum(p.numel() for p in m.parameters()),
               seconds=time.perf_counter()-start,worlds=len(np.unique(w)),steps=steps,
               last=curve[-200:].mean(0).tolist())
    np.savetxt(folder/'curve.csv',curve,delimiter=',')
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    torch.save(m.state_dict(),folder/'model.pt')
    print(cfg,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    y = bank()
    for s in SEEDS:
        for k in ARMS:
            train(k,s,y)


