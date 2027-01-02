"""Complete test bank for lower arities. No optimizer, symbolic predictor or adaptation."""
import sys
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from meta_train import Meta,SEEDS,ROOT as BASE,DEVICE
from meta_axis import Axis,KINDS,ROOT as AXIS
from meta_gap import load
from meta_eval import measure

ROOT = Path('meta_arity')
ARMS = KINDS+('cube','pooled','expert','transformer','gru')


def all_functions(width,k):
    bits = ((np.arange(2**width)[:,None]>>np.arange(width))&1).astype(np.int8)
    indices = np.arange(2**k)
    tables = ((np.arange(2**(2**k))[:,None]>>indices)&1).astype(np.int8)
    keep = np.stack([(tables!=tables[:,indices^(1<<j)]).any(1) for j in range(k)]).all(0)
    tables = tables[keep]
    worlds = np.vstack([tables[:,bits[:,coords]@(1<<np.arange(k))]
                        for coords in combinations(range(width),k)])
    return bits,worlds


def data(width,k):
    bits,y = all_functions(width,k)
    rng = np.random.default_rng(41100+10*width+k)
    ids = rng.permuted(np.broadcast_to(np.arange(2**width),y.shape),axis=1)
    x = torch.tensor(bits[ids],device=DEVICE,dtype=torch.float32)*2-1
    target = torch.tensor(np.take_along_axis(y,ids,axis=1),device=DEVICE,dtype=torch.float32)*2-1
    return x,target,None


class Wider(Axis):
    def predict_all(self,x,y):
        width = x.size(-1)
        n = 1<<width
        ids = torch.arange(n,device=x.device)
        self.other = ids[:,None]^(1<<ids[:width])
        self.powers = (1<<ids[:width]).float()
        obs = y.new_zeros(len(x),n).scatter(1,self.index(x),y)
        w = self.weights(obs)
        h = self.embed(torch.stack([obs,obs.abs()],-1))
        for layer,weight in zip(self.layers,w.unbind(-1)):
            msg = (h[:,self.other]*weight[:,None,:,None]).sum(2)/width**.5
            h = h+torch.nn.functional.silu(layer(torch.cat([h,msg],-1)))
        return self.out(h).squeeze(-1)


def model_for(kind,s):
    if kind in KINDS:
        model = Wider(kind)
        folder = AXIS/f'{kind}-{s}'
    elif kind=='gru':
        model = Meta(kind)
        folder = BASE/f'{kind}-{s}'
    else:
        return load(kind,s)
    model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
    return model.eval().to(DEVICE).requires_grad_(False)


@torch.inference_mode()
def score(kind,s,width,tests):
    model = model_for(kind,s)
    before = [p.clone() for p in model.parameters()]
    rows = {}
    for k,e in tests.items():
        x,y,_ = e
        counts = {}
        shots = (32,64,128,192) if width==8 else (16,32,48) if kind in KINDS else (32,)
        for t in shots:
            if width==6:
                counts[t] = measure(model,e,t,'normal')['correct']
            else:
                parts = []
                for a,b in zip(x.split(128),y.split(128)):
                    out = model.predict_all(a[:,:t],b[:,:t]).gather(1,model.index(a[:,t:]))
                    parts.append(((out>=0)==(b[:,t:]>0)).sum(1))
                counts[t] = torch.cat(parts).tolist()
        rows[k] = counts
    assert all(torch.equal(a,b) for a,b in zip(before,model.parameters()))
    return rows


if __name__=='__main__':
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True)
    for width in (6,8):
        if '--score' in sys.argv:
            tests = {k:data(width,k) for k in ((1,2,3) if width==6 else (3,))}
        for kind in (ARMS if width==6 else KINDS):
            rows = []
            for s in SEEDS:
                file = ROOT/f'{kind}-{s}-{width}.json'
                if '--score' in sys.argv and not file.exists():
                    file.write_text(json.dumps(score(kind,s,width,tests),separators=(',',':')))
                rows.append(json.loads(file.read_text()))
            for k,sub in rows[0].items():
                for t in sub:
                    a = np.array([r[k][t] for r in rows])
                    n = 2**width-int(t)
                    print(kind,width,k,t,len(a[0]),np.round([a.mean()*100/n,100*(a==n).mean(),
                          100*(a==n).mean(1).min()],3),flush=True)

