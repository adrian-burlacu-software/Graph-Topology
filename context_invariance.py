"""Prediction consistency under changes preserving the inference problem."""
import json
import numpy as np
import torch
from context_axis import ARMS,SEEDS,load
from context_train import ROOT,frozen
from context_selector import quartet


@torch.inference_mode()
def measure(m,b):
    x,y,q,t = b
    def predict(x,y,q):
        return torch.stack([torch.cat([m(*chunk) for chunk in
                            zip(x.split(256),y.split(256),v.split(256))])
                            for v in q.unbind(1)],1)
    z = predict(x,y,q)
    transforms = dict(reverse=predict(x.flip(1),y.flip(1),q),
                      labels=-predict(x,-y,q),bits=predict(-x,y,-q),
                      axes=predict(x.flip(2),y,q.flip(2)))
    out = {'n':t.numel()}
    for key,v in transforms.items():
        out[key] = int(((z>=0)!=(v>=0)).sum())
    avg = z+sum(transforms.values())
    for name,value in [('base',z),('avg',avg)]:
        right = (value>=0)==(t>0)
        out[name] = int(right.sum())
        out[name+'_exact'] = int(right.all(1).sum())
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    b = quartet(96001,4096,True)
    for k in (*ARMS,'ctxlearn','ctxfixed'):
        rows = []
        for s in (SEEDS if k in ARMS else (2601,2602,2603)):
            m = (load if k in ARMS else frozen)(k,s)
            row = measure(m,b)
            (ROOT/f'{k}-{s}'/'invariance.json').write_text(json.dumps(row,indent=2))
            rows.append(row)
        print(k,{f:round(100*np.mean([r[f] for r in rows])/(4096 if 'exact' in f else 16384),2)
                 for f in row if f!='n'},flush=True)

