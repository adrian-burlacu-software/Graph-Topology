"""Learn how to aggregate probe agreements. Cache only in GPU memory."""
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from context_cross import features,SEEDS,load,ROOT,make
from context_exception import banks
from context_train import DEVICE,unique
from relation_data import X

ARMS = ('fuse','rolled')


class Fusion(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.roll = k=='rolled'
        self.net = nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,a):
        g,v = a[:,:,:2].unbind(2)
        r = a[:,:,2:]
        if self.roll:
            r = r.roll(1,1)
        z = torch.stack([g,g.softmax(1),v.abs(),r.mean(2),r.square().mean(2),
                         r.pow(3).mean(2)],2)
        gate,weight = self.net(z).unbind(2)
        return ((gate+g).softmax(1)*(1+weight)*v.tanh()).sum(1)


@torch.no_grad()
def extract(m,x,y,q):
    chunks = []
    for chunk in zip(x.split(16),y.split(16),q.split(16)):
        g,v,r = features(m,*chunk)
        chunks.append(torch.cat([g[:,:,None],v[:,:,None],r],2))
    return torch.cat(chunks)


def data():
    y = np.vstack([banks(118000+i,8192,w)['independent'] for i,w in enumerate((3,4,5))])
    assert len(unique(y,True))==len(y)
    order = np.random.default_rng(118500).random(y.shape).argsort(1)
    def signed(a):
        return torch.tensor(2*a-1,device=DEVICE,dtype=torch.float32)
    return (signed(X[order[:,:63]]),signed(np.take_along_axis(y,order[:,:63],1)),
            signed(X[order[:,63]]),signed(y[np.arange(len(y)),order[:,63]]))


def fit(k,s,a,t):
    folder = ROOT/f'{k}-{s}'
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/'model.pt'
    torch.manual_seed(s+100)
    m = Fusion(k).to(DEVICE)
    if file.exists():
        m.load_state_dict(torch.load(file,weights_only=True,map_location=DEVICE))
    else:
        opt = torch.optim.AdamW(m.parameters(),lr=.003)
        for _ in range(4):
            for ids in torch.randperm(len(a),device=DEVICE).split(128):
                loss = F.softplus(-m(a[ids])*t[ids]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
        assert torch.isfinite(loss)
        torch.save(m.state_dict(),file)
    return m.requires_grad_(False).eval()


def evaluate(m,models,b):
    x,q,t,ys = b
    scores = {k:[] for k in (*models,'base')}
    for y in ys:
        a = extract(m,x,y,q)
        for k,model in models.items():
            scores[k].append(model(a)>=0)
        scores['base'].append((a[:,:,0].softmax(1)*a[:,:,1]).sum(1)>=0)
    out = {}
    for k,(z,u,v) in scores.items():
        right = z==(t>0)
        out[k] = dict(n=len(t),global_correct=int(right.sum()),exception=int((u!=(t>0)).sum()),
                      both=int((right&(z!=u)).sum()),flip=int((z!=u).sum()),placebo=int((z!=v).sum()))
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    x,y,q,t = data()
    b = make(119000,4096)
    for s in SEEDS:
        m = load('ordered',s)
        start = time.perf_counter()
        a = extract(m,x,y,q)
        models = {k:fit(k,s,a,t) for k in ARMS}
        out = evaluate(m,models,b)
        out['elapsed'] = time.perf_counter()-start
        (ROOT/f'ordered-{s}'/'fusion.json').write_text(json.dumps(out,indent=2))
        print(s,out,flush=True)

