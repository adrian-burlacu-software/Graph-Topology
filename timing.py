"""Train an offline refresh benefit estimator. Deployment sees only hidden state."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from models import build
from reuse_stress import streams

SEEDS = (601,602,603,604,605,701,702,703)
ROOT = Path('timing')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class Engine:
    def __init__(self,seed,device=DEVICE,mode="learn3"):
        m = build('two')
        m.load_state_dict(torch.load(f'futures/{mode}/two-{seed}/model.pt',
                                     map_location='cpu',weights_only=True))
        self.model = m.to(device).eval().requires_grad_(False)
        tokens = torch.cartesian_prod(torch.arange(3),torch.arange(3),torch.arange(8)).to(device)
        self.rules = m.rules(m.features(tokens)).reshape(3,3,8,-1)
        self.q = self.rules[0,:,7]

    def step(self,h,z):
        u = (h[:,None] @ z[:,:288].reshape(-1,12,24)).squeeze(1)
        return (h+self.model.mix((u+z[:,288:]).tanh())).tanh()

    def update(self,h,event):
        return self.step(h,self.rules[tuple(event.T)])

    def init(self,x):
        h = self.model.start.expand(len(x),-1)
        for event in x[:,:3].unbind(1):
            h = self.update(h,event)
        return h

    def logits(self,h):
        z = self.q
        u = (h @ z[:,:288].reshape(3,12,24))+z[:,None,288:]
        return self.model.out((h+self.model.mix(u.tanh())).tanh()).transpose(0,1)

    def fresh(self,h):
        ids = self.logits(h).argmax(-1)
        state = self.model.start.expand(len(h),-1)
        for j in range(3):
            state = self.step(state,self.rules[0,j,ids[:,j]])
        return state


def head():
    return nn.Sequential(nn.Linear(12,24),nn.SiLU(),nn.Linear(24,1))


def sync():
    if DEVICE=='cuda':
        torch.cuda.synchronize()


@torch.no_grad()
def training_data(engine):
    features,targets = [],[]
    for i in range(64):
        prefix = 1+i%16
        future = (1,2,4,8)[i//16]
        x,y = streams(2048,prefix+future,475100+i)
        x,y = x.to(DEVICE),y.to(DEVICE)
        h = engine.init(x)
        for event in x[:,3:3+prefix].unbind(1):
            h = engine.update(h,event)
        features.append(h)
        both = torch.cat([h,engine.fresh(h)])
        for event in x[:,3+prefix:-1].unbind(1):
            both = engine.update(both,event.repeat(2,1))
        logits = engine.logits(both)
        nll = nn.functional.cross_entropy(logits.reshape(-1,4),y.repeat(2,1).flatten(),
                                          reduction='none').reshape(-1,3).mean(1)
        old,new = nll.chunk(2)
        targets.append((old-new).clamp(-1,1))
    return torch.cat(features),torch.cat(targets)


def fit(seed):
    folder = ROOT/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'controller.pt').exists():
        return
    torch.manual_seed(8811)
    engine = Engine(seed)
    sync()
    start = time.perf_counter()
    x,y = training_data(engine)
    predictor = head().to(DEVICE)
    opt = torch.optim.AdamW(predictor.parameters(),lr=.004)
    for i in range(1500):
        ids = torch.randint(len(x),(1024,),device=DEVICE)
        loss = (predictor(x[ids]).flatten()-y[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sync()
    meta = dict(seed=seed,n=len(x),steps=1500,seconds=time.perf_counter()-start,
                target_mean=y.mean().item(),target_sd=y.std().item(),last_loss=loss.item(),
                device=DEVICE,torch=str(torch.__version__))
    (folder/'fit.json').write_text(json.dumps(meta,indent=2))
    torch.save(predictor.state_dict(),folder/'controller.pt')
    print(seed,meta,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for seed in SEEDS:
        fit(seed)
