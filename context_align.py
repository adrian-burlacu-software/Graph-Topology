"""Learn alignment between probe and query candidates from a zero score matrix."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from context_cross import raw
from context_fuse import SEEDS,ROOT,DEVICE,load,make,Fusion,data


class Align(Fusion):
    def __init__(self,k):
        super().__init__('fuse')
        init = torch.tensor([[0.,-8.,0.],[-8.,0.,-8.],[0.,-8.,0.]])
        initial = {'given':init,'identity':torch.eye(3),'static':torch.eye(3)}
        self.matrix = nn.Parameter(initial.get(k,torch.zeros_like(init)),
                                   requires_grad=k in ('discover','identity'))
        self.register_buffer('eye',torch.eye(3))

    def forward(self,x,q,g,v,agree):
        b,n,_ = x.shape
        probes = agree.shape[1]
        qry = ((q[:,None]+x)/2+1).long()
        keys = ((x[:,:probes,None]+x[:,None])/2+1).long()
        sim = self.matrix[qry].flatten(2)@self.eye[keys].flatten(3).flatten(1,2).transpose(1,2)
        valid = torch.arange(probes,device=x.device)[:,None]!=torch.arange(n,device=x.device)
        att = sim.view(b,n,probes,n).masked_fill(~valid,-torch.inf).softmax(-1)
        r = (att*agree[:,None]).sum(-1)
        return super().forward(torch.cat([g[:,:,None],v[:,:,None],r],2))


@torch.no_grad()
def cache(m,x,y,q):
    chunks = [raw(m,*chunk) for chunk in zip(x.split(16),y.split(16),q.split(16))]
    return (x,q,*(torch.cat(a) for a in zip(*chunks)))


def fit(k,s,args,t):
    folder = ROOT/f'{k}-{s}'
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/'model.pt'
    torch.manual_seed(s+100)
    m = Align(k).to(DEVICE)
    if file.exists():
        m.load_state_dict(torch.load(file,weights_only=True,map_location=DEVICE))
    else:
        opt = torch.optim.AdamW([dict(params=m.net.parameters(),lr=.003),
                                 dict(params=[m.matrix],lr=.04,weight_decay=0.)])
        for _ in range(4):
            for idx in torch.randperm(len(t),device=DEVICE).split(128):
                loss = F.softplus(-m(*(a[idx] for a in args))*t[idx]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
        assert torch.isfinite(loss)
        torch.save(m.state_dict(),file)
    return m.requires_grad_(False).eval()


@torch.no_grad()
def evaluate(m,models,b):
    x,q,t,ys = b
    scores = {k:[] for k in models}
    for y in ys:
        args = cache(m,x,y,q)
        for k,model in models.items():
            scores[k].append(torch.cat([model(*chunk) for chunk in
                                        zip(*(a.split(128) for a in args))])>=0)
    out = {}
    for k,(z,u,v) in scores.items():
        right = z==(t>0)
        out[k] = dict(n=len(t),global_correct=int(right.sum()),exception=int((u!=(t>0)).sum()),
                      both=int((right&(z!=u)).sum()),flip=int((z!=u).sum()),placebo=int((z!=v).sum()))
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    x,y,q,t = data()
    tests = {n:make(121000,2048,n) for n in (48,60,63)}
    for s in SEEDS:
        m = load('ordered',s)
        args = cache(m,x,y,q)
        models = {k:fit(k,s,args,t) for k in ('discover','given')}
        zero = Align('zero').to(DEVICE)
        zero.net.load_state_dict(models['discover'].net.state_dict())
        models['reset'] = zero.eval()
        row = {n:evaluate(m,models,b) for n,b in tests.items()}
        row['matrix'] = models['discover'].matrix.tolist()
        (ROOT/f'ordered-{s}'/'align.json').write_text(json.dumps(row,indent=2))
        print(s,row['matrix'],[(n,[r['both'] for r in row[n].values()]) for n in tests],flush=True)

