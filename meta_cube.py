"""Neural message passing over bit strings, with no supplied response rule."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from meta_data import X,unique
from meta_shift import augmented,fingerprints,ROOT as SHIFT,ARMS,tests
from meta_train import SEEDS,train
from meta_eval import episodes,evaluate,report

ROOT = Path('meta_cube')
KINDS = ('cube','scrambled')
NEW = ('weighted','differences','irregular')


class Cube(nn.Module):
    def __init__(self,kind):
        super().__init__()
        adj = (X[:,None,:]!=X[None,:,:]).sum(-1)==1
        if kind=='scrambled':
            p = np.random.default_rng(81499).permutation(64)
            adj = adj[p][:,p]
        self.register_buffer('adj',torch.tensor(adj,dtype=torch.float32)/6**.5)
        self.register_buffer('powers',torch.tensor(1<<np.arange(6),dtype=torch.float32))
        self.embed = nn.Linear(2,34)
        self.layers = nn.ModuleList([nn.Linear(68,34) for _ in range(4)])
        self.out = nn.Linear(34,1)

    def index(self,x):
        return (((x+1)*self.powers).sum(-1)/2).long()

    def all_inputs(self,x,y):
        obs = y.new_zeros(len(x),64).scatter(1,self.index(x),y)
        h = self.embed(torch.stack([obs,obs.abs()],-1))
        for layer in self.layers:
            h = h+torch.nn.functional.silu(layer(torch.cat([h,self.adj@h],-1)))
        return self.out(h).squeeze(-1)

    def forward(self,x,y,q):
        return self.all_inputs(x,y).gather(1,self.index(q)[:,None]).flatten()


def extra(bank):
    z = X[:,None,:]^X[None,:,:]
    weighted = z@np.array([1,1,1,2,2,2])>=5
    differences = (z[:,:,::2]^z[:,:,1::2]).sum(-1)>=2
    irregular = np.isin(z.sum(-1),[1,4,6])
    reserved = fingerprints(bank)
    out = {}
    for key,v in zip(NEW,(weighted,differences,irregular)):
        rows = unique(np.vstack([v,~v]).astype(np.int8))
        out[key] = rows[[not fingerprints(t[None,:])&reserved for t in rows]]
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv or '--score' in sys.argv:
        bank = augmented()
    if '--train' in sys.argv:
        for s in SEEDS:
            for k in KINDS:
                train(k,s,bank,ROOT,Cube)
    if '--score' in sys.argv:
        e = tests()
        for i,(name,y) in enumerate(extra(bank).items()):
            print(name,len(y),flush=True)
            e[name] = episodes(y,32001+i)
        for s in SEEDS:
            for k in KINDS:
                evaluate(k,s,e,ROOT,Cube)
            for k in ARMS:
                evaluate(k,s,e,SHIFT,filename='extra.json')
    report(ROOT,KINDS,SEEDS,NEW)
    report(SHIFT,ARMS,SEEDS,NEW,filename='extra.json')

