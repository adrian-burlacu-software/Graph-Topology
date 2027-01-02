"""Matched queries. Same support and competing candidate answers in every context."""
import json
import numpy as np
import torch
from context_heads import load,SEEDS,ARMS
from context_train import ROOT,DEVICE,frozen
from relation_data import X


def quartet(seed,n,wide=False,count=32):
    rng = np.random.default_rng(seed)
    ids = np.arange(64)
    a,b,c,d,e,f = (1<<rng.random((n,6)).argsort(1)).T[:,:,None]
    if wide:
        b,c = b|e,c|f
    start = rng.integers(64,size=(n,1))
    qs = start^np.concatenate([a*0,a,d,a^d],1)
    left,right = qs^b,qs^c
    p = ids^np.where(((ids^start)&a)==0,b,c)
    sign = rng.integers(2,size=(n,1),dtype=np.int8)
    base = rng.integers(2,size=(n,1),dtype=np.int8)
    raw = rng.integers(2,size=p.shape,dtype=np.int8)
    # Force opposite candidate labels. All eight belong to distinct pairs.
    rows = np.arange(n)[:,None]
    for col,val in ((left,base),(right,1-base)):
        partner = p[rows,col]
        raw[rows,np.minimum(col,partner)] = val^((col>partner)*sign)
    y = np.take_along_axis(raw,np.minimum(ids,p),1)^((ids>p)*sign)
    rank = rng.random(y.shape)
    rank[rows,qs] = 2
    rank[rows,left] -= 1
    rank[rows,right] -= 1
    assert 8<=count<=60
    idx = rng.permuted(rank.argsort(1)[:,:count],axis=1)
    assert np.all(y[rows,left]==base) and np.all(y[rows,right]!=base)
    assert np.all(y[rows,qs]==(base^sign^np.array([0,1,0,1])))
    assert not (idx[:,:,None]==qs[:,None,:]).any()
    return tuple(torch.tensor(2*v-1,device=DEVICE,dtype=torch.float32)
                 for v in (X[idx],y[rows,idx],X[qs],y[rows,qs]))


@torch.inference_mode()
def score(m,b):
    x,y,q,t = b
    z = torch.stack([torch.cat([m(*chunk) for chunk in zip(x.split(256),y.split(256),v.split(256))])
                     for v in q.unbind(1)],1)
    p = z>=0
    right = p==(t>0)
    return dict(n=len(x),correct=int(right.sum()),exact=int(right.all(1).sum()),
                selector=int((p[:,[0,2]]!=p[:,[1,3]]).sum()),
                dummy=int((p[:,:2]!=p[:,2:]).sum()))


def run(arms,seeds,loader,seed):
    tests = [quartet(seed+i,4096,bool(i)) for i in range(2)]
    for k in arms:
        results = []
        for s in seeds:
            m = loader(k,s)
            row = [score(m,b) for b in tests]
            (ROOT/f'{k}-{s}'/'selector.json').write_text(json.dumps(row,indent=2))
            results.append([[r[f]/(r['n']*d) for f,d in
                             zip(('correct','exact','selector','dummy'),(4,1,2,2))] for r in row])
        print(k,np.round(np.mean(results,0)*100,2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(ARMS,SEEDS,load,91000)
    run(('ctxlearn','ctxfixed','ctxtransformer'),(2601,2602,2603),frozen,91000)

