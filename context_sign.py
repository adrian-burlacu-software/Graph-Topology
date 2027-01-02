"""Novel rule families. Vary the answer convention while keeping the partner fixed."""
import json
import numpy as np
import torch
from context_counts import load,SEEDS,ARMS
from context_train import ROOT,DEVICE,frozen,mixed
from relation_data import X,unique

KINDS = ('global','single','parity','majority','random')


def worlds(seed,n):
    rng = np.random.default_rng(seed)
    ids = np.arange(64)
    a,b,c,d,e,_ = (1<<rng.random((n,6)).argsort(1)).T[:,:,None]
    p = ids^(a|b)
    low = np.minimum(ids,p)
    anchors = (ids>p)^np.take_along_axis(rng.integers(2,size=p.shape),low,1).astype(bool)
    base = np.take_along_axis(rng.integers(2,size=p.shape,dtype=np.int8),low,1)
    convention = rng.integers(2,size=(n,1),dtype=np.int8)
    u,v,w = [(ids&t)>0 for t in (c,d,e)]
    changes = [np.zeros_like(u),u,u^v,(u&v)|(v&w)|(w&u),
               np.take_along_axis(rng.integers(2,size=p.shape,dtype=np.int8),low,1)]
    rows = np.arange(n)
    q = (rng.random(p.shape)-anchors.astype(float)).argmax(1)
    rank = rng.random(p.shape)
    rank[rows,q] = 2
    rank[rows,p[rows,q]] = -1
    idx = rank.argsort(1)
    ys = {}
    for k,t in zip(KINDS,changes):
        y = base^((~anchors)&(convention^t))
        ys[k] = (y,y^(~anchors))
    return p,q,idx,ys


def batch(info,n):
    p,q,order,ys = info
    idx = order[:,:n]
    rows = np.arange(len(q))
    assert np.all(idx[:,0]==p[rows,q]) and not (idx==q[:,None]).any()
    # Deterministic support position randomization shared between conditions.
    idx = np.random.default_rng(108001).permuted(idx,axis=1)
    def sign(a):
        return torch.tensor(2*a-1,device=DEVICE,dtype=torch.float32)
    return sign(X[idx]),sign(X[q]),{k:[(sign(np.take_along_axis(y,idx,1)),sign(y[rows,q]))
                                  for y in pair] for k,pair in ys.items()}


@torch.inference_mode()
def measure(m,b):
    x,q,ys = b
    m.pairs = torch.triu_indices(x.shape[1],x.shape[1],1,device=DEVICE)
    out = {}
    for k,pair in ys.items():
        right = []
        for y,t in pair:
            z = torch.cat([m(*chunk) for chunk in zip(x.split(128),y.split(128),q.split(128))])
            right.append((z>=0)==(t>0))
        out[k] = dict(n=len(x),correct=int(sum(r.sum() for r in right)),
                      both=int((right[0]&right[1]).sum()),flip=int((right[0]==right[1]).sum()))
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    info = worlds(108000,2048)
    all_y = np.vstack([mixed()]+[y for pair in info[-1].values() for y in pair])
    assert len(unique(all_y,True))==len(all_y)
    tests = {n:batch(info,n) for n in (32,60)}
    for k in (*ARMS,'ctxfixed','ctxlearn'):
        rows = []
        for s in (SEEDS if k in ARMS else (2601,2602,2603)):
            m = (load if k in ARMS else frozen)(k,s)
            row = {n:measure(m,b) for n,b in tests.items()}
            rows.append(row)
            (ROOT/f'{k}-{s}'/'sign.json').write_text(json.dumps(row,indent=2))
        for n in tests:
            print(k,n,np.round([[100*np.mean([r[n][kind][f]/2048/d for r in rows])
                                  for f,d in zip(('correct','both','flip'),(2,1,1))]
                                  for kind in KINDS],2),flush=True)

