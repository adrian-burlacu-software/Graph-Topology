"""Generalization by number of changed coordinates, on independent signs."""
import json
import numpy as np
import torch
from context_order import ARMS,SEEDS,load,banks,tables,unique
from context_train import ROOT,DEVICE
from relation_data import X


def tests(seed=116000,n=2048):
    out = {}
    seen = tables()
    for width in (2,3,4,5):
        y = banks(seed+width,n,width)['independent']
        seen = np.vstack([seen,y])
        order = np.random.default_rng(seed+width+500).random(y.shape).argsort(1)
        def signed(a):
            return torch.tensor(2*a-1,device=DEVICE,dtype=torch.float32)
        out[width] = (signed(X[order]),signed(np.take_along_axis(y,order,1)))
    assert len(unique(seen,True))==len(seen)
    return out


@torch.inference_mode()
def measure(m,b):
    row = {}
    for count in (32,48,60,63):
        m.pairs = torch.triu_indices(count,count,1,device=DEVICE)
        row[count] = {}
        for width,(x,y) in b.items():
            z = torch.cat([m(a[:,:count],v[:,:count],a[:,63]) for a,v in zip(x.split(128),y.split(128))])
            row[count][width] = int(((z>=0)==(y[:,63]>0)).sum())
    return row


def run_width(arms,seeds,loader,b):
    for k in arms:
        rows = []
        for s in seeds:
            m = loader(k,s)
            row = measure(m,b)
            row['n'] = len(b[2][0])
            row['distance'] = m.distance.exp().tolist()
            (ROOT/f'{k}-{s}'/'width.json').write_text(json.dumps(row,indent=2))
            rows.append(row)
        print(k,np.round([r['distance'] for r in rows],2))
        for count in (32,48,60,63):
            print(count,np.round([[100*r[count][w]/r['n'] for w in b] for r in rows],2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run_width(ARMS,SEEDS,load,tests())

