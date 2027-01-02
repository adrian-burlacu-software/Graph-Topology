"""One label differs between paired demonstration sets. All weights stay frozen."""
import json
import sys
import numpy as np
import torch
from meta_replicate import designs,SEEDS,KINDS,AXIS,DEVICE,model_for


def pairs():
    bits,y,_,order,valid,twin = designs()
    rng = np.random.default_rng(95113)
    order = order[valid]
    order[:,56:] = rng.permuted(order[:,56:],axis=1)
    x = torch.tensor(bits[order],device=DEVICE,dtype=torch.float32)*2-1
    t = [torch.tensor(np.take_along_axis(v[valid],order,1),device=DEVICE,dtype=torch.float32)*2-1
         for v in (y,twin)]
    assert torch.equal(t[0][:,:56],t[1][:,:56])
    assert torch.equal(t[0][:,56:],-t[1][:,56:])
    return x,t


@torch.inference_mode()
def trial(model,x,t,mode):
    before = [v.clone() for v in model.state_dict().values()]
    ids = list(range(32))+[56 if mode=='reveal' else 32]
    query = x[:,33:56]
    tests = torch.cat([query,x[:,57:]],1)
    outcomes = []
    for labels in t:
        pred = []
        for a,b,q in zip(x[:,ids].split(256),labels[:,ids].split(256),tests.split(256)):
            p = model.all_inputs(a,b)
            pred.append(p.gather(1,model.index(q))>=0)
        outcomes.append(torch.cat(pred))
    assert all(torch.equal(v,w) for v,w in zip(before,model.state_dict().values()))
    first,second = outcomes
    known = torch.stack([p[:,:23]==(t[0][:,33:56]>0) for p in outcomes])
    right = torch.stack([p[:,23:]==(labels[:,57:]>0) for p,labels in zip(outcomes,t)])
    changes = (first[:,23:]!=second[:,23:])
    d = (x[:,56:57]!=x[:,57:]).sum(-1)
    return dict(pairs=len(x),accuracy=float(right.float().mean()),retained=float(known.float().mean()),
                collateral=float((first[:,:23]!=second[:,:23]).float().mean()),
                flips=float(changes.float().mean()),both=float(right.all(0).all(1).float().mean()),
                strict=float((right.all(0).all(1)&known.all(0).all(1)).float().mean()),
                distance=[float(right[:,d==k].float().mean()) for k in (1,2,3)],
                correct=right.sum(2).cpu().tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        x,t = pairs()
    for kind in KINDS:
        rows = []
        for s in SEEDS:
            file = AXIS/f'{kind}-{s}'/'reveal.json'
            if '--score' in sys.argv and not file.exists():
                model = model_for(kind,s)
                result = {k:trial(model,x,t,k) for k in ('control','reveal')}
                file.write_text(json.dumps(result,separators=(',',':')))
            rows.append(json.loads(file.read_text()))
        for mode in ('control','reveal'):
            print(kind,mode)
            for k in ('accuracy','retained','collateral','flips','both','strict','distance'):
                print(k,np.round(np.mean([r[mode][k] for r in rows],0)*100,3))

