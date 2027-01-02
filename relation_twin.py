"""Change the convention but keep query, demonstration inputs and partner label fixed."""
import json
import numpy as np
import torch
from relation_train import ROOT,DEVICE,SEEDS,ARMS
from relation_kernel import ARMS as EXTRA,load_kernel
from relation_eval import load
from relation_confirm import generate
from relation_data import X,MASKS,SIZES

KINDS = ('far','split','swap','unstructured')


def twins(kind,seed,n=2048):
    rng = np.random.default_rng(seed)
    ids = np.arange(64)
    size = 2*n
    if kind=='far':
        p = ids^rng.choice(MASKS[SIZES>=4],size=(size,1))
    else:
        _,p,_ = generate(kind,size,seed+100)
    rows = np.arange(size)[:,None]
    low = np.where(p>ids)[1].reshape(size,32)
    a = rng.permuted(low,axis=1)
    b = p[rows,a]
    side = rng.integers(2,size=a.shape).astype(bool)
    a,b = np.where(side,a,b),np.where(side,b,a)
    # Pair 0 has a demonstrated member a and the withheld query b.
    # Eight complete pairs and 15 other singletons give 32 demonstrations.
    demo = rng.permuted(np.hstack([a[:,:24],b[:,1:9]]),axis=1)
    query = b[:,0]
    value = rng.integers(2,size=a.shape,dtype=np.int8)
    value[:,1:9] = rng.permuted(np.broadcast_to(np.arange(8)%2,(size,8)),axis=1)
    y = np.empty((size,64),dtype=np.int8)
    y[rows,a] = y[rows,b] = value
    other = y.copy()
    other[rows,b] = 1-value
    # Neither member may have a spurious fixed change pattern.
    keep = np.ones(size,dtype=bool)
    for table in (y,other):
        count = np.zeros(size,dtype=int)
        for t in MASKS:
            count += ((table[:,ids^t]^table)==(table[:,t]^table[:,0])[:,None]).all(1)
        keep &= count==int(kind=='far')
    assert keep.sum()>=n
    support = y[rows,demo]
    alternate = other[rows,demo]
    assert np.all(support.sum(1)==alternate.sum(1))
    assert np.all((support!=alternate).sum(1)==8)
    assert np.all(demo!=query[:,None])
    assert np.all(y[rows[:,0],query]!=other[rows[:,0],query])
    assert np.all(y[rows[:,0],a[:,0]]==other[rows[:,0],a[:,0]])
    def signed(z):
        return torch.tensor(z[keep][:n]*2-1,device=DEVICE,dtype=torch.float32)
    return signed(X[demo]),signed(support),signed(alternate),signed(X[query]),signed(value[:,0])


@torch.inference_mode()
def score(m,b):
    x,y,z,q,t = b
    def run(v):
        return torch.cat([m(i,j,k) for i,j,k in zip(x.split(128),v.split(128),q.split(128))])>=0
    a = run(y)==(t>0)
    b = run(z)==(t<0)
    return dict(n=len(t),same=int(a.sum()),opposite=int(b.sum()),both=int((a&b).sum()),
                neither=int((~a&~b).sum()),switched=int((a==b).sum()))


if __name__=='__main__':
    torch.set_num_threads(2)
    trials = {name:twins(name,67001+i) for i,name in enumerate(KINDS)}
    for k in (*ARMS,*EXTRA):
        rows = []
        for s in SEEDS:
            f = ROOT/f'{k}-{s}'/'twins.json'
            if not f.exists():
                m = (load if k in ARMS else load_kernel)(k,s)
                before = [v.clone() for v in m.state_dict().values()]
                row = {name:score(m,batch) for name,batch in trials.items()}
                assert all(torch.equal(a,b) for a,b in zip(before,m.state_dict().values()))
                f.write_text(json.dumps(row,indent=2))
            rows.append(json.loads(f.read_text()))
        print(k,flush=True)
        for name in KINDS:
            print(name,np.round([100*np.mean([r[name][key]/r[name]['n'] for r in rows])
                                  for key in ('same','opposite','both','neither','switched')],2),flush=True)

