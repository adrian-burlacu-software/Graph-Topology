"""Frozen neural ablations: vary available evidence or reset the comparison layers."""
import json
import numpy as np
import torch
from relation_train import ROOT,SEEDS,DEVICE
from relation_kernel import Kernel,load_kernel
from relation_data import X,worlds


def cases(seed,n=512):
    tables,masks,sign = worlds(seed,n,[4,5,6])
    rng = np.random.default_rng(seed+300)
    # Force one informative partner for each query, independently of support size.
    query = rng.integers(64,size=n)
    partner = query^masks
    order = rng.random((n,64))
    rows = np.arange(n)
    order[rows,query] = 2.
    order[rows,partner] = -1.
    support = order.argsort(1)[:,:48]
    out = {}
    for size in (16,32,48):
        ids = rng.permuted(support[:,:size],axis=1)
        def signed(a):
            return torch.tensor(2*a-1,device=DEVICE,dtype=torch.float32)
        out[size] = (signed(X[ids]),signed(np.take_along_axis(tables,ids,1)),
                     signed(X[query]),signed(tables[rows,query]))
    return out


@torch.inference_mode()
def accuracy(net,batch):
    x,y,q,t = batch
    # This buffer contains only positional pairs. No parameter changes.
    net.pairs = torch.triu_indices(y.shape[1],y.shape[1],1,device=DEVICE)
    p = torch.cat([net(a,b,c) for a,b,c in zip(x.split(128),y.split(128),q.split(128))])
    return int(((p>=0)==(t>0)).sum())


def evaluate(k,s,batches):
    torch.manual_seed(s)
    init = Kernel(k).eval().to(DEVICE).requires_grad_(False)
    trained = load_kernel(k,s)
    r = {str(size):accuracy(trained,batch) for size,batch in batches.items()}
    r['init'] = accuracy(init,batches[32])
    r['bandwidth'] = float(trained.bias.clamp(-2,5).exp())
    trained.proj.load_state_dict(init.proj.state_dict())
    r['reset_projection'] = accuracy(trained,batches[32])
    trained.bias.copy_(init.bias)
    r['reset_both'] = accuracy(trained,batches[32])
    r['n'] = len(batches[32][0])
    return r


if __name__=='__main__':
    torch.set_num_threads(2)
    batches = cases(66788,1536)
    for k in ('narrow','channel','wide'):
        rows = []
        for s in SEEDS:
            folder = ROOT/f'{k}-{s}'
            file = folder/'probe.json'
            if not file.exists():
                file.write_text(json.dumps(evaluate(k,s,batches),indent=2))
            rows.append(json.loads(file.read_text()))
        print(k,{name:round(float(np.mean([r[name]/r['n'] for r in rows]))*100,2)
                 for name in ('init','16','32','48','reset_projection','reset_both')},
              [round(r['bandwidth'],2) for r in rows],flush=True)

