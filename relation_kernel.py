"""Learned continuous attention over pair representations with controlled initial bandwidth."""
import json
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from relation_train import Relate,ROOT,SEEDS,train,DEVICE,bank
from relation_eval import measure,data,summarize

ARMS = ('narrow','wide','channel')


class Kernel(Relate):
    def __init__(self,kind):
        super().__init__('relative')
        self.kind = kind
        self.bias = nn.Parameter(torch.tensor(np.log(1. if kind=='wide' else 24.),dtype=torch.float32))
        if kind=='channel':
            # Shared scalar pair MLP. Pre-evaluate the four possible input pairs
            # once per call; gradients still reach the MLP through indexing.
            self.proj = nn.Sequential(nn.Linear(2,12),nn.SiLU(),nn.Linear(12,4))
            self.register_buffer('scalars',torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]]))

    def embed(self,a,b):
        if self.kind=='channel':
            z = self.proj(self.scalars)
            z = z+z[[0,2,1,3]]
            z = z-z.mean(0)
            ids = ((a+1)+(b+1)/2).long()
            return z[ids].flatten(-2)
        return self.proj(a*b)

    def attention(self,x,q):
        i,j = self.pairs.unbind()
        keys = F.normalize(self.embed(x[:,i],x[:,j]),dim=-1)
        queries = F.normalize(self.embed(x,q[:,None].expand_as(x)),dim=-1)
        sim = queries@keys.transpose(1,2)
        return ((sim-1)*self.bias.clamp(-2,5).exp()).exp()

    def forward(self,x,y,q):
        i,j = self.pairs.unbind()
        values = self.value(torch.stack([y[:,i],y[:,j]],-1))
        summary = self.attention(x,q)@values
        gate,logit = self.mix(torch.cat([summary,y[:,:,None]],-1)).unbind(-1)
        return (gate.softmax(1)*logit).sum(1)


def load_kernel(k,s):
    m = Kernel(k)
    m.load_state_dict(torch.load(ROOT/f'{k}-{s}'/'model.pt',map_location='cpu',weights_only=True))
    return m.to(DEVICE).eval().requires_grad_(False)


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv:
        y = bank()
        for s in SEEDS:
            for k in ARMS:
                train(k,s,y,builder=Kernel)
    if '--score' in sys.argv:
        tests = {d:data(63000+d,d) for d in range(1,7)}
        for s in SEEDS:
            for k in ARMS:
                file = ROOT/f'{k}-{s}'/'eval.json'
                if file.exists():
                    continue
                m = load_kernel(k,s)
                before = [v.clone() for v in m.state_dict().values()]
                row = {d:measure(m,b) for d,b in tests.items()}
                assert all(torch.equal(a,b) for a,b in zip(before,m.state_dict().values()))
                file.write_text(json.dumps(row,indent=2))
                print(s,k,flush=True)
    for k in ARMS:
        rows = [json.loads((ROOT/f'{k}-{s}'/'eval.json').read_text()) for s in SEEDS]
        print(k,[float(summarize(rows,[d])[0]) for d in range(1,7)])
        for field in ('present','absent','same','opposite'):
            print(field,summarize(rows,[4,5,6],field))

