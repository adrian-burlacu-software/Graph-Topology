"""Bound changes in self-predicted pair outputs under soft inputs."""
import json
import sys
import torch
from torch.nn import functional as F
from slot_train import ROOT, SEEDS, KINDS, Slots


def linear(box,w,b):
    lo,hi = box
    pos,neg = w.clamp_min(0),w.clamp_max(0)
    return F.linear(lo,pos,b)+F.linear(hi,neg),F.linear(hi,pos,b)+F.linear(lo,neg)


def mul(a,b):
    products = torch.stack([x*y for x in a for y in b])
    return products.amin(0),products.amax(0)


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def apply(fn,box):
    return tuple(fn(x) for x in box)


def bounds(model,pair,k,eps):
    h = pair.flatten(1)
    box = ((h-eps).clamp_min(0),(h+eps).clamp_max(1))
    op = F.one_hot(k,3).to(h)
    net = model.net
    if model.kind=='gru':
        inputs = F.linear(op,net.weight_ih,net.bias_ih).chunk(3,1)
        hidden = linear(box,net.weight_hh,net.bias_hh)
        r,z,n = zip(*(v.chunk(3,1) for v in hidden))
        r = apply(torch.sigmoid,add(r,(inputs[0],)*2))
        z = apply(torch.sigmoid,add(z,(inputs[1],)*2))
        n = apply(torch.tanh,add(mul(r,n),(inputs[2],)*2))
        out = add(mul((1-z[1],1-z[0]),n),mul(z,box))
    else:
        if model.kind=='shared':
            box = tuple(torch.cat([x,op],1) for x in box)
        hidden = apply(torch.tanh,linear(box,net[0].weight,net[0].bias))
        if model.kind=='shared':
            out = linear(hidden,net[2].weight,net[2].bias)
        else:
            out = tuple(torch.empty_like(h) for _ in range(2))
            for j in range(3):
                selected = tuple(x[k==j,j*6:j*6+6] for x in hidden)
                interval = linear(selected,model.w[j].T,model.b[j])
                for dst,src in zip(out,interval):
                    dst[k==j] = src
    return tuple(6*x.view(-1,2,4) for x in out)


@torch.no_grad()
def threshold(model):
    a,b,k = torch.cartesian_prod(torch.arange(4),torch.arange(4),torch.arange(3)).T
    pair = F.one_hot(torch.stack([a,b],1),4).double()
    model = model.double()
    reference = model.update(pair,k).argmax(-1,keepdim=True)
    lo,hi = 0.,.49
    for _ in range(24):
        eps = (lo+hi)/2
        lower,upper = bounds(model,pair,k,eps)
        competitor = upper.scatter(-1,reference,-torch.inf).amax(-1,keepdim=True)
        if (lower.gather(-1,reference)-competitor).min()>1e-4:
            lo = eps
        else:
            hi = eps
    return lo


@torch.no_grad()
def trial(model,eps,width=32,n=256,depth=1024):
    rng = torch.Generator().manual_seed(998000+width)
    def draw(maximum,*shape):
        return torch.randint(maximum,shape,generator=rng)
    start = draw(4,n,width)
    a,b,k = draw(width,depth,n),draw(width-1,depth,n),draw(3,depth,n)
    b += b>=a
    slots = torch.stack([a,b],2)
    truth = start.clone()
    rows = torch.arange(n)
    for src,dst,op in zip(a,b,k):
        truth[rows,dst] ^= ((truth[rows,src] >> (op==1).long()) & 1) << (op!=0).long()
    def run(modes,plans=None):
        state = F.one_hot(start,4).float().repeat(len(modes),1,1)
        index = torch.arange(len(state))[:,None]
        trace = []
        for i,event in enumerate(slots):
            edges = event.repeat(len(modes),1)
            p = model.update(state[index,edges],k[i].repeat(len(modes)))
            for name,v in zip(modes,p.chunk(len(modes))):
                if name=='soft':
                    continue
                if name=='sharpen':
                    q = v.pow(4)
                    v.copy_(q/q.sum(-1,keepdim=True))
                    continue
                if name=='gate':
                    mask = (v.amax(-1)<1-eps).any(1)
                    trace.append(mask)
                elif name=='always':
                    mask = torch.ones(n,dtype=torch.bool)
                else:
                    mask = plans[name][i]
                v[mask] = F.one_hot(v[mask].argmax(-1),4).float()
            state[index,edges] = p
        return dict(zip(modes,state.argmax(-1).chunk(len(modes)))),trace
    pred,trace = run(['gate','always','soft','sharpen'])
    mask = torch.stack(trace)
    count = mask.sum(0)
    grid = torch.arange(depth)[:,None]
    period = ((grid+1)*count//depth)!=(grid*count//depth)
    assert torch.equal(period.sum(0),count)
    plans = dict(periodic=period,shuffled=mask.roll(n//2,1))
    pred.update(run(list(plans),plans)[0])
    return dict(eps=eps,rounded=int(mask.sum()),total=n*depth,
                correct={p:int((v==truth).all(1).sum()) for p,v in pred.items()},
                changed={p:int((v!=pred['always']).any(1).sum()) for p,v in pred.items()})


if __name__=='__main__':
    torch.set_num_threads(1)
    for seed in SEEDS:
        for kind in KINDS:
            folder = ROOT/f'{kind}-{seed}'
            file = folder/'bound.json'
            if '--score' in sys.argv and not file.exists():
                model = Slots(kind)
                model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
                eps = threshold(model)
                row = trial(model.float(),eps)
                file.write_text(json.dumps(row,indent=2))
            r = json.loads(file.read_text())
            print(seed,kind,round(r['eps'],5),round(r['rounded']/r['total'],4),r['correct'],flush=True)

