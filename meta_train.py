"""One query per world, no family information or per-world optimizer."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from meta_data import X,banks

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
ROOT = Path('meta_runs')
KINDS = ('expert','pooled','transformer','relative','gru')
SEEDS = (2301,2302,2303)
SHOTS = (8,16,32,48)


class Meta(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind in ('transformer','relative'):
            self.proj = nn.Linear(8,24)
            self.net = nn.Sequential(*[nn.TransformerEncoderLayer(
                24,3,48,dropout=0.,activation='gelu',batch_first=True) for _ in range(2)])
            self.head = nn.Linear(24,1)
        elif kind=='gru':
            self.net = nn.GRU(8,56,batch_first=True)
            self.head = nn.Linear(56,1)
        elif kind in ('pooled','expert'):
            self.net = nn.Sequential(nn.Linear(7,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
            if kind=='expert':
                self.router = nn.Linear(64,4)
                self.head = nn.Sequential(nn.Linear(64,80),nn.SiLU())
                self.out = nn.Parameter(torch.randn(4,20)/20**.5)
            else:
                self.head = nn.Sequential(nn.Linear(64,84),nn.SiLU(),nn.Linear(84,1))
        else:
            raise ValueError(kind)

    def forward(self,x,y,q):
        # x and q are signed raw bits. Products are signed equality.
        if self.kind in ('relative','expert','pooled'):
            x = x*q[:,None]
            q = torch.ones_like(q)
        obs = torch.cat([x,y[:,:,None]],-1)
        if self.kind in ('expert','pooled'):
            h = self.net(obs).mean(1)*6
            if self.kind=='pooled':
                return self.head(h).flatten()
            scores = (self.head(h).view(-1,4,20)*self.out).sum(-1)
            return (self.router(h).softmax(-1)*scores).sum(-1)
        query = torch.cat([q,torch.zeros_like(q[:,:1]),torch.ones_like(q[:,:1])],1)
        tokens = torch.cat([F.pad(obs,(0,1)),query[:,None]],1)
        if self.kind=='gru':
            h = self.net(tokens)[0]
        else:
            h = self.net(self.proj(tokens))
        return self.head(h[:,-1]).flatten()


def draws(seed,steps=2000,size=64):
    rng = np.random.default_rng(seed)
    worlds = rng.integers(32768,size=(steps,128))
    ids = rng.permuted(np.broadcast_to(np.arange(size,dtype=np.int16),(steps,128,size)),axis=2)
    return worlds,ids


def train(kind,seed,bank,root=ROOT,builder=Meta,inputs=X):
    folder = root/f'{kind}-{seed}'
    if (folder/'model.pt').exists():
        return
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    model = builder(kind).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    w,ids = draws(seed,size=len(inputs))
    answers = torch.tensor(bank[w[:,:,None],ids],device=DEVICE,dtype=torch.float32)*2-1
    ids = torch.tensor(ids,device=DEVICE,dtype=torch.int32)
    bits = torch.tensor(inputs,device=DEVICE,dtype=torch.float32)*2-1
    curve = []
    if DEVICE=='cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(len(w)):
        if i==1700:
            opt.param_groups[0]['lr'] = .0006
        k = SHOTS[i%4]
        p = model(bits[ids[i,:,:k]],answers[i,:,:k],bits[ids[i,:,-1]])
        y = answers[i,:,-1]
        loss = F.softplus(-p*y).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        curve.append(torch.stack([loss.detach(),(p.detach()*y>0).float().mean()]))
    curve = torch.stack(curve).cpu().numpy()
    assert np.isfinite(curve).all()
    cfg = dict(seed=seed,kind=kind,seconds=time.perf_counter()-start,
               unique=int(np.unique(w).size),steps=len(w),batch=128,device=DEVICE,
               params=sum(p.numel() for p in model.parameters()),torch=str(torch.__version__),
               last100=curve[-100:].mean(0).tolist())
    np.savetxt(folder/'curve.csv',curve,delimiter=',')
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    torch.save(model.state_dict(),folder/'model.pt')
    print(kind,seed,round(cfg['seconds'],2),cfg['last100'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    bank = banks()[0]
    for s in SEEDS:
        for kind in KINDS:
            train(kind,s,bank)


