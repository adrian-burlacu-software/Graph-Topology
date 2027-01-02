"""Paired exposure to variable support size with identical dense training cost."""
import json
import numpy as np
import torch
from context_train import ROOT,DEVICE,Learned,mixed,frozen,train
from context_selector import quartet,score
from context_eval import evaluate,suite

SEEDS = (3001,3002,3003)
ARMS = ('vary','constant')
COUNTS = (16,32,48,60)


def sample(seed,n,steps):
    rng = np.random.default_rng(seed+300)
    roles = rng.integers(32768,size=(steps,n))
    idx = rng.permuted(np.broadcast_to(np.arange(64,dtype=np.int16),(steps,n,64)),axis=2)
    return roles,idx[:,:,:49]


class Masked(Learned):
    def __init__(self,k):
        super().__init__()
        self.pairs = torch.triu_indices(48,48,1)
        self.register_buffer('counts',torch.tensor([16,24,40,48] if k=='vary' else [32]*4),
                             persistent=False)

    def forward(self,x,y,q):
        if not self.training:
            return super().forward(x,y,q)
        i,j = self.pairs.unbind()
        valid = torch.arange(48,device=x.device)[None,:]<self.counts.repeat(len(x)//4)[:,None]
        values = self.value(torch.stack([y[:,i],y[:,j]],-1))
        summary = self.attention(x,q)@(values*(valid[:,i]&valid[:,j]).unsqueeze(2))
        gate,logit = self.mix(torch.cat([summary,y[:,:,None]],-1)).unbind(-1)
        return (gate.masked_fill(~valid,-torch.inf).softmax(1)*logit).sum(1)


def load(k,s):
    m = frozen(k,s,Masked)
    m.pairs = torch.triu_indices(32,32,1,device=DEVICE)
    return m


def sweep():
    for k in ARMS:
        models = [load(k,s) for s in SEEDS]
        rows = [{} for _ in models]
        for wide in (False,True):
            for n in COUNTS:
                b = quartet(102000+int(wide),2048,wide,count=n)
                for m,row in zip(models,rows):
                    m.pairs = torch.triu_indices(n,n,1,device=DEVICE)
                    row[(wide,n)] = score(m,b)
                a = np.array([[r[wide,n][f]/2048/d for f,d in
                               zip(('correct','exact','selector','dummy'),(4,1,2,2))] for r in rows])
                print(k,wide,n,np.round(100*np.r_[a.mean(0),a[:,1].min()],2),flush=True)
        for s,row in zip(SEEDS,rows):
            (ROOT/f'{k}-{s}'/'count.json').write_text(json.dumps({str(key):v for key,v in row.items()},indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    tables = mixed()
    for s in SEEDS:
        for k in ARMS:
            train(k,s,tables,builder=Masked,sampler=sample)
    sweep()
    evaluate(ARMS,SEEDS,load,suite(103000))

