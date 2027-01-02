"""Paired frozen tests. Never feed matching metadata to a learner."""
import json
import numpy as np
import torch
from context_train import ARMS,SEEDS,ROOT,DEVICE,conditional,mixed,frozen
from relation_confirm import generate
from relation_data import X,worlds,unique
from relation_eval import measure

KINDS = ('local','large','split','swap','parity','four','unstructured')


def episode(k,seed,n):
    if k=='large':
        y,m,s = worlds(seed,n,[4,5,6])
        return y,m[:,None]^np.arange(64),s
    if k in ('local','parity','four'):
        return conditional(seed,n,k)
    return generate(k,n,seed)


def suite(seed=89000,n=4096):
    seen = mixed()
    tests = {}
    for j,k in enumerate(KINDS):
        y,p,s = episode(k,seed+j,n)
        seen = np.vstack([seen,y])
        rng = np.random.default_rng(seed+j+500)
        order = rng.random(y.shape).argsort(1)
        idx,q = order[:,:32],order[:,32]
        loc = idx==p[np.arange(n),q,None]
        noise = rng.integers(2,size=y.shape,dtype=np.int8)
        def signed(a):
            return torch.tensor(2*a-1,device=DEVICE,dtype=torch.float32)
        tests[k] = (signed(X[idx]),signed(np.take_along_axis(y,idx,1)),signed(X[q]),
                    signed(y[np.arange(n),q]),torch.tensor(loc,device=DEVICE),
                    signed(noise[:,:32]),signed(noise[:,32]),torch.tensor(s,device=DEVICE))
    assert len(unique(seen,True))==len(seen)
    return tests


def evaluate(arms,seeds,loader,tests):
    for k in arms:
        rows = []
        for s in seeds:
            file = ROOT/f'{k}-{s}'/'context.json'
            if not file.exists():
                m = loader(k,s)
                before = [v.clone() for v in m.state_dict().values()]
                row = {d:measure(m,b) for d,b in tests.items()}
                if hasattr(m,'distance'):
                    row['distances'] = m.distance.exp().tolist()
                assert all(torch.equal(a,b) for a,b in zip(before,m.state_dict().values()))
                file.write_text(json.dumps(row,indent=2))
            rows.append(json.loads(file.read_text()))
        print(k,[r.get('distances') for r in rows])
        for d in tests:
            a = np.array([[r[d]['present'][f]/r[d]['present']['n'] for f in
                          ('correct','flips','placebo','shuffled')]+
                          [r[d]['absent']['correct']/r[d]['absent']['n'],
                           sum(r[d][t]['correct'] for t in ('present','absent'))/len(tests[d][0])]
                          for r in rows])
            print(d,np.round(100*np.r_[a.mean(0),a[:,0].min()],2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    evaluate(ARMS,SEEDS,frozen,suite())

