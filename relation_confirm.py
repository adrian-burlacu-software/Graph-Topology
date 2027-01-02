"""Fresh transformations and a random-matching control. No retraining."""
import json
import numpy as np
import torch
from relation_train import DEVICE,ROOT,SEEDS,ARMS
from relation_data import X,MASKS
from relation_eval import load,measure,summarize
from relation_kernel import ARMS as EXTRA,load_kernel

FAMILIES = ('split','swap','unstructured')


def generate(kind,n,seed):
    rng = np.random.default_rng(seed)
    ids = np.arange(64)
    size = 2*n
    order = rng.random((size,6)).argsort(1)
    a,b,c,d,e,_ = (1<<order).T[:,:,None]
    if kind=='split':
        partners = ids^np.where((ids&a)==0,b|c,d|e)
    elif kind=='swap':
        partners = ids^c^np.where(((ids&a)>0)!=((ids&b)>0),a|b,0)
    elif kind=='unstructured':
        idx = rng.random((size,64)).argsort(1)
        partners = np.take_along_axis(idx,idx.argsort(1)^1,1)
    else:
        raise ValueError(kind)
    assert np.all(partners!=ids) and np.all(np.take_along_axis(partners,partners,1)==ids)
    sign = rng.integers(2,size=size,dtype=np.int8)
    raw = rng.integers(2,size=partners.shape,dtype=np.int8)
    y = np.take_along_axis(raw,np.minimum(ids,partners),1)^((ids>partners)*sign[:,None])
    # Exclude every table admitting a constant change subset, including all
    # training and earlier test worlds. This check is outside neural inference.
    keep = np.ones(size,dtype=bool)
    for t in MASKS:
        keep &= ~((y[:,ids^t]^y)==(y[:,t]^y[:,0])[:,None]).all(1)
    assert keep.sum()>=n
    return y[keep][:n],partners[keep][:n],sign[keep][:n]


def batch(kind,seed,n=2048):
    y,p,sign = generate(kind,n,seed)
    rng = np.random.default_rng(seed+713)
    order = rng.permuted(np.broadcast_to(np.arange(64),y.shape),axis=1)
    idx,q = order[:,:32],order[:,32]
    loc = idx==p[np.arange(n),q,None]
    noise = rng.integers(2,size=y.shape,dtype=np.int8)
    def signed(a):
        return torch.tensor(2*a-1,device=DEVICE,dtype=torch.float32)
    return (signed(X[idx]),signed(np.take_along_axis(y,idx,1)),signed(X[q]),
            signed(y[np.arange(n),q]),torch.tensor(loc,device=DEVICE),
            signed(noise[:,:32]),signed(noise[:,32]),torch.tensor(sign,device=DEVICE))


if __name__=='__main__':
    torch.set_num_threads(2)
    tests = {k:batch(k,66291+i) for i,k in enumerate(FAMILIES)}
    for k in (*ARMS,*EXTRA):
        rows = []
        for s in SEEDS:
            folder = ROOT/f'{k}-{s}'
            file = folder/'confirm.json'
            if not file.exists():
                m = (load if k in ARMS else load_kernel)(k,s)
                before = [v.clone() for v in m.state_dict().values()]
                row = {d:measure(m,b) for d,b in tests.items()}
                assert all(torch.equal(a,b) for a,b in zip(before,m.state_dict().values()))
                file.write_text(json.dumps(row,indent=2))
            rows.append(json.loads(file.read_text()))
        print(k,flush=True)
        for family in FAMILIES:
            print(family,summarize(rows,[family]),summarize(rows,[family],'absent')[0],flush=True)

