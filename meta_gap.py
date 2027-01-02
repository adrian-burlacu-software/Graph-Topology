"""Paired test queries with support kept outside successive distance bands."""
import json
import sys
import torch
import numpy as np
from meta_cube import ROOT, Cube, KINDS, SHIFT, ARMS
from meta_train import Meta, SEEDS, DEVICE
from meta_data import X,families
from meta_shift import confirm


def gap_cases(y,seed,n=2048):
    rng = np.random.default_rng(seed)
    tables = y[np.arange(n)%len(y)]
    q = rng.integers(64,size=n)
    d = (X[q,None,:]!=X[None,:,:]).sum(-1)
    rank = rng.random(d.shape)
    rows = np.arange(n)[:,None]
    for minimum in range(1,4):
        ids = np.argsort(rank+2*(d<minimum),axis=1)[:,:32]
        assert (d[rows,ids]>=minimum).all()
        def signed(z):
            return torch.tensor(2*z-1,dtype=torch.float32,device=DEVICE)
        yield signed(X[ids]),signed(tables[rows,ids]),signed(X[q]),signed(tables[rows[:,0],q])


def load(kind,seed):
    root,cls = (ROOT,Cube) if kind in KINDS else (SHIFT,Meta)
    net = cls(kind)
    net.load_state_dict(torch.load(root/f'{kind}-{seed}'/'model.pt',map_location='cpu',weights_only=True))
    return net.to(DEVICE).eval().requires_grad_(False)


@torch.inference_mode()
def score():
    names = ('parity5','parity4','mux','majority','middle','noise')
    bank = {**families(),**confirm()}
    tests = {k:list(gap_cases(bank[k],33000+i)) for i,k in enumerate(names)}
    for seed in SEEDS:
        for kind in KINDS+ARMS:
            file = (ROOT if kind in KINDS else SHIFT)/f'{kind}-{seed}'/'gap.json'
            if file.exists():
                continue
            model = load(kind,seed)
            result = {}
            for name in names:
                result[name] = [int(((model(x,y,q)>=0)==(t>0)).sum()) for x,y,q,t in tests[name]]
            file.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        score()
    for kind in KINDS+ARMS:
        root = ROOT if kind in KINDS else SHIFT
        rows = [json.loads((root/f'{kind}-{s}'/'gap.json').read_text()) for s in SEEDS]
        print(kind, {k:np.round(np.mean([r[k] for r in rows],0)/20.48,2).tolist() for k in rows[0]})

