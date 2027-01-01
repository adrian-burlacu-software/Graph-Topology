"""Shared two-slot update trained from a single final answer."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from linked import training_batch

ROOT = Path('slot_runs')
SEEDS = range(801,806)
KINDS = ('expert','gru','shared')


class Slots(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        self.scale = 6.0
        if kind=='expert':
            self.net = nn.Sequential(nn.Linear(8,18),nn.Tanh())
            self.w = nn.Parameter(torch.randn(3,6,8)/6**.5)
            self.b = nn.Parameter(torch.zeros(3,8))
        elif kind=='gru':
            self.net = nn.GRUCell(3,8)
        elif kind=='shared':
            self.net = nn.Sequential(nn.Linear(11,15),nn.Tanh(),nn.Linear(15,8))
        else:
            raise ValueError(kind)

    def update(self,pair,k):
        h = pair.flatten(1)
        if self.kind=='expert':
            hidden = self.net(h).view(-1,3,6)[torch.arange(len(k)),k]
            z = torch.bmm(hidden[:,None],self.w[k]).squeeze(1)+self.b[k]
        else:
            op = F.one_hot(k,3).to(h)
            if self.kind=='gru':
                z = self.net(op,h)
            else:
                z = self.net(torch.cat([h,op],1))
        return (self.scale*z.view(-1,2,4)).softmax(-1)

    def forward(self,x):
        init = torch.zeros_like(x[:,:3,2]).scatter(1,x[:,:3,1],x[:,:3,2])
        state = F.one_hot(init,4).float()
        rows = torch.arange(len(x))
        for event in x[:,3:-1].unbind(1):
            slots = event[:,:2]
            out = self.update(state[rows[:,None],slots],event[:,2]-4)
            state = state.scatter(1,slots[:,:,None].expand_as(out),out)
        return state[rows,x[:,-1,1]]


def train(kind,seed):
    folder = ROOT/f'{kind}-{seed}'
    if (folder/'model.pt').exists():
        return
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Slots(kind)
    opt = torch.optim.AdamW(model.parameters(),lr=.006)
    started = time.perf_counter()
    curve = []
    for i in range(2500):
        x,y = training_batch(rng,256,i)
        if x.size(1)==4:
            continue
        p = model(x)
        loss = F.nll_loss(p.clamp_min(1e-12).log(),y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        curve.append([i,loss.item(),(p.argmax(1)==y).float().mean().item()])
    assert np.isfinite(curve).all()
    meta = dict(kind=kind,seed=seed,params=sum(p.numel() for p in model.parameters()),
                batches=len(curve),seconds=time.perf_counter()-started,
                last100=float(np.mean(curve[-100:],0)[2]))
    np.savetxt(folder/'curve.csv',curve,delimiter=',')
    (folder/'config.json').write_text(json.dumps(meta,indent=2))
    torch.save(model.state_dict(),folder/'model.pt')
    print(meta,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for seed in SEEDS:
        for kind in KINDS:
            train(kind,seed)



