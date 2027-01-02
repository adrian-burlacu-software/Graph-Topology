"""Adversarial transfer. Nearest contexts disagree under four-bit parity."""
import json
import numpy as np
import torch
from relation_data import X,unique
from context_sign import worlds,batch,measure,SEEDS,ARMS,load,frozen,ROOT,mixed


def stress(seed,n):
    p,q,order,ys = worlds(seed,n)
    ids = np.arange(64)
    left,right = ys['global']
    delta = p[:,0]
    keep = X[delta]==0
    axes = np.random.default_rng(seed+99).random(keep.shape)
    idx = np.where(keep,axes,2).argsort(1)[:,:4]
    toggles = (((ids[None,:,None]^q[:,None,None])>>idx[:,None,:])&1)
    assert np.all(toggles[0].sum(0)==32)
    conditions = {'global':np.zeros_like(left)}
    for j in range(1,5):
        conditions[f'parity{j}'] = toggles[:,:,:j].sum(2)%2
    # In each world precisely one context is exceptional. Query it or a typical
    # context. These are subgroup probes with different sampling probabilities.
    radius = toggles.sum(2)
    conditions['exception'] = (radius>0)
    conditions['distant'] = (radius==4)
    out = {}
    for k,change in conditions.items():
        assert np.all(change==np.take_along_axis(change,p,1))
        out[k] = tuple(np.where(change,y2,y1).astype(np.int8)
                       for y1,y2 in ((left,right),(right,left)))
    return p,q,order,out


def run_tests(info,arms,seeds,loader):
    tests = {n:batch(info,n) for n in (32,60,63)}
    for k in arms:
        rows = []
        for s in seeds:
            m = loader(k,s)
            row = {n:measure(m,b) for n,b in tests.items()}
            rows.append(row)
            (ROOT/f'{k}-{s}'/'stress.json').write_text(json.dumps(row,indent=2))
        for n in tests:
            print(k,n,np.round([100*np.mean([r[n][kind]['correct']/(2*r[n][kind]['n']) for r in rows])
                                  for kind in info[-1]],2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    info = stress(109000,2048)
    all_y = np.vstack([mixed()]+[y for pair in info[-1].values() for y in pair])
    assert len(unique(all_y,True))==len(all_y)
    run_tests(info,ARMS,SEEDS,load)
    run_tests(info,('ctxfixed',),(2601,2602,2603),frozen)

