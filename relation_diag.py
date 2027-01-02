"""Audit hidden transformations only after scoring the neural attention."""
import json
import numpy as np
import torch
from relation_train import SEEDS,ROOT,DEVICE
from relation_eval import load,data
from relation_kernel import ARMS,load_kernel


@torch.inference_mode()
def inspect(m,k,b):
    x,y,q,_,loc,*_ = b
    i,j = m.pairs.unbind()
    if k in ARMS:
        a = m.attention(x,q)
    else:
        keys = m.embed(x[:,i],x[:,j])
        candidates = m.embed(x,q[:,None].expand_as(x))
        a = (candidates@keys.transpose(1,2)/4+m.bias).sigmoid()
    summary = a@m.value(torch.stack([y[:,i],y[:,j]],-1))
    gates = m.mix(torch.cat([summary,y[:,:,None]],-1))[:,:,0]
    top = gates.argmax(1)
    which = loc.any(1)
    chosen = loc.gather(1,top[:,None]).flatten()
    match = ((x[:,i]*x[:,j])==(x*q[:,None])[:,0:1]).all(-1)
    return dict(mass=float((a[:,0]*match).sum()/a[:,0].sum()),base=float(match.float().mean()),
                recovered=int((which&chosen).sum()),available=int(which.sum()))


if __name__=='__main__':
    torch.set_num_threads(2)
    for k in ('relative','raw',*ARMS):
        rows = []
        for s in SEEDS:
            folder = ROOT/f'{k}-{s}'
            file = folder/'attention.json'
            if not (folder/'model.pt').exists():
                continue
            if not file.exists():
                m = (load_kernel if k in ARMS else load)(k,s)
                result = [inspect(m,k,data(66100+d,d,512)) for d in range(1,7)]
                file.write_text(json.dumps(result,indent=2))
            rows += json.loads(file.read_text())[3:]
        if rows:
            print(k,np.mean([r['mass'] for r in rows]),np.mean([r['base'] for r in rows]),
                  sum(r['recovered'] for r in rows)/sum(r['available'] for r in rows))

