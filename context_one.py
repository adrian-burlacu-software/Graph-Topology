"""One observed answer distinguishes a global world from an exceptional one."""
import json
import numpy as np
import torch
from context_exception import ARMS,SEEDS,load
from context_counts import load as prior,SEEDS as OLD
from context_sign import worlds
from context_train import ROOT,DEVICE
from relation_data import X


def make(seed=112000,n=4096,count=63):
    p,q,order,ys = worlds(seed,n)
    rows = np.arange(n)
    idx = np.random.default_rng(seed+1).permuted(order[:,:63],axis=1)
    left,right = ys['global']
    mask = p[:,0]
    group = ((np.arange(64)^q[:,None])&~mask[:,None])==0
    twin = np.where(group,right,left)
    assert np.all(twin[rows,q]!=left[rows,q])
    support = np.take_along_axis(left,idx,1)
    change = np.take_along_axis(twin,idx,1)!=support
    assert np.all(change.sum(1)==1)
    distance = X[idx^q[:,None]].sum(2)
    assert np.all(distance[change]==1)
    # Flip a different single neighbor, outside the query context.
    dummy = (distance==1)&~np.take_along_axis(group,idx,1)
    placebo = np.arange(63)==dummy.argmax(1)[:,None]
    if count!=63:
        retain = np.take_along_axis(group,idx,1)|placebo
        priority = np.random.default_rng(seed+2).random(idx.shape)-retain
        chosen = np.sort(priority.argsort(1)[:,:count],1)
        idx,support,change,placebo = [np.take_along_axis(a,chosen,1)
                                     for a in (idx,support,change,placebo)]
        assert change.any(1).all() and placebo.any(1).all()
    def signed(a):
        return torch.tensor(2*a-1,device=DEVICE,dtype=torch.float32)
    return signed(X[idx]),signed(X[q]),signed(left[rows,q]),[signed(support^v) for v in (0,change,placebo)]


@torch.inference_mode()
def measure(m,b):
    x,q,t,ys = b
    m.pairs = torch.triu_indices(63,63,1,device=DEVICE)
    def predict(y):
        return torch.cat([m(*chunk) for chunk in zip(x.split(128),y.split(128),q.split(128))])>=0
    base,twin,other = map(predict,ys)
    good = base==(t>0)
    return dict(n=len(t),base=int(good.sum()),exception=int((twin!=(t>0)).sum()),
                both=int((good&(base!=twin)).sum()),flips=int((base!=twin).sum()),
                placebo=int((base!=other).sum()))


def run(b,arms,seeds,loader):
    for k in arms:
        rows = []
        for s in seeds:
            row = measure(loader(k,s),b)
            (ROOT/f'{k}-{s}'/'one.json').write_text(json.dumps(row,indent=2))
            rows.append(row)
        print(k,np.round([100*np.mean([r[f]/r['n'] for r in rows]) for f in row if f!='n'],2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    b = make()
    run(b,ARMS,SEEDS,load)
    run(b,('vary','constant'),OLD,prior)

