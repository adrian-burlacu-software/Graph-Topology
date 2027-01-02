"""Evaluate without fitting. Intervention labels and partner IDs are scoring-only."""
import json
import sys
import time
import numpy as np
import torch
from relation_train import build,DEVICE,ROOT,ARMS,SEEDS
from relation_data import worlds,X,bank


def data(seed,size,n=4096):
    y,m,sign = worlds(seed,n,[size])
    rng = np.random.default_rng(seed+713)
    order = rng.permuted(np.broadcast_to(np.arange(64),y.shape),axis=1)
    ids = order[:,:32]
    query = order[:,32]
    mask = (ids==(query^m)[:,None])
    noise = rng.integers(2,size=y.shape,dtype=np.int8)
    def signed(a):
        return torch.tensor(2*a-1,device=DEVICE,dtype=torch.float32)
    return (signed(X[ids]),signed(np.take_along_axis(y,ids,1)),signed(X[query]),
            signed(y[np.arange(n),query]),torch.tensor(mask,device=DEVICE),
            signed(noise[:,:32]),signed(noise[:,32]),torch.tensor(sign,device=DEVICE))


def load(k,s):
    m = build(k)
    m.load_state_dict(torch.load(ROOT/f'{k}-{s}'/'model.pt',map_location='cpu',weights_only=True))
    return m.to(DEVICE).eval().requires_grad_(False)


@torch.inference_mode()
def measure(m,batch):
    x,y,q,t,loc,noise,random_target,sign = batch
    present = loc.any(1)
    def run(labels):
        return torch.cat([m(a,b,c) for a,b,c in zip(x.split(256),labels.split(256),q.split(256))])
    logits = run(y)
    p = logits>=0
    right = p==(t>0)
    changed = run(torch.where(loc,-y,y))>=0
    shuffled = run(y.roll(16,1))>=0
    idx = (~loc).long().argmax(1)
    other = y.clone()
    other[torch.arange(len(x),device=x.device),idx] *= -1
    placebo = run(other)>=0
    invert = run(-y)>=0
    null = run(noise)>=0
    row = {}
    for key,mask in [('present',present),('absent',~present),('same',present&(sign==0)),
                     ('opposite',present&(sign==1))]:
        row[key] = dict(n=int(mask.sum()),correct=int(right[mask].sum()),
                        shuffled=int((shuffled[mask]==(t[mask]>0)).sum()),
                        inverted=int((invert[mask]==(t[mask]<0)).sum()),
                        flips=int((p[mask]!=changed[mask]).sum()),
                        both=int((right[mask]&(p[mask]!=changed[mask])).sum()),
                        placebo=int((p[mask]!=placebo[mask]).sum()),
                        noise=int((null[mask]==(random_target[mask]>0)).sum()),
                        confidence=float(logits[mask].abs().sigmoid().mean()))
    return row


def summarize(rows,depths,field='present'):
    a = [r[str(d)][field] for d in depths for r in rows]
    return np.round([100*sum(r[k] for r in a)/sum(r['n'] for r in a)
                     for k in ('correct','both','flips','placebo','shuffled','inverted','noise')],2)


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        tests = {d:data(63000+d,d) for d in range(1,7)}
        for s in SEEDS:
            for k in ARMS:
                file = ROOT/f'{k}-{s}'/'eval.json'
                if file.exists():
                    continue
                m = load(k,s)
                before = [v.clone() for v in m.state_dict().values()]
                row = {d:measure(m,b) for d,b in tests.items()}
                assert all(torch.equal(a,b) for a,b in zip(before,m.state_dict().values()))
                file.write_text(json.dumps(row,indent=2))
                print(s,k,flush=True)
    for k in ARMS:
        rows = [json.loads((ROOT/f'{k}-{s}'/'eval.json').read_text()) for s in SEEDS]
        print(k,[float(summarize(rows,[d])[0]) for d in range(1,7)])
        for field in ('present','absent','same','opposite'):
            print(field,summarize(rows,[4,5,6],field))

