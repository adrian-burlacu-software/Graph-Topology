"""Evaluation-only worlds and audits. No hidden command metadata enters fit."""
from pathlib import Path
from itertools import permutations,product
import json
import time
import numpy as np
from discover import BITS,CODE,identify,majority,dependencies

ROOT = Path('discovery_runs')


def world(seed,perm,kind='original'):
    rng = np.random.default_rng(seed)
    vocab = rng.permutation(9).reshape(3,3)
    ops = np.array([(a,b,k) for a,b,k in product(range(3),repeat=3) if a!=b])
    held = np.array([k==perm[(a+b)%3] for a,b,k in ops])
    cues = np.eye(9,dtype=int)[vocab[np.arange(3),ops]].sum(1)
    maps = []
    for a,b,k in ops:
        s = BITS.copy()
        u,v,w = BITS[:,a],BITS[:,b],BITS[:,3-a-b]
        if kind=='original':
            s[:,b] = [u,u^v,1^u^v][k]
        elif kind=='mixed':
            # Different read and write counts. Coordinate roles vary with operation.
            if k==0:
                s[:,a],s[:,b] = v,1-u
            elif k==1:
                s[:,b] = v^(u & (1-w))
            else:
                s[:,a],s[:,b],s[:,3-a-b] = u^w,u^v,1-w
        elif kind=='random':
            s = BITS[rng.permutation(8)]
        else:
            raise ValueError(kind)
        maps.append(s@CODE)
    maps = np.array(maps)
    def split(mask):
        c,m = cues[mask],maps[mask]
        i,j,h = np.indices((len(c),len(c),8)).reshape(3,-1)
        x = np.zeros((len(i),3,12),dtype=int)
        x[:,0,:3] = BITS[h]
        x[:,1,3:],x[:,2,3:] = c[i],c[j]
        y = BITS[m[j,m[i,h]]]
        order = rng.permutation(len(i))
        return x[order],y[order],{tuple(key):v for key,v in zip(c,m)}
    return split(~held),split(held)


def evaluate(seed,perm,kind):
    (x,y,seen),_ = world(seed,perm,kind)
    start = time.perf_counter()
    cues,fits,sig,groups = identify(x,y)
    ms = 1000*(time.perf_counter()-start)
    ref = np.stack([seen[tuple(c)] for c in cues])
    return dict(seed=seed,perm=perm,ms=ms,count=len(fits),
                true_present=bool((fits==ref).all((1,2)).any()),
                unanimous=int((fits==fits[0]).all(0).sum()),
                majority=int((majority(sig,groups)==ref).sum()))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for kind in ('original','mixed','random'):
        file = ROOT/f'{kind}_fit.json'
        if not file.exists():
            rows = [evaluate(14001+i,p,kind) for i,p in enumerate(permutations(range(3)))]
            file.write_text(json.dumps(rows,indent=2))
        rows = json.loads(file.read_text())
        print(kind,[(r['count'],r['true_present'],r['unanimous'],r['majority']) for r in rows])

