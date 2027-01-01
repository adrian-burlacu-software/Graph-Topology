"""One-time temperature choice from output-margin bounds."""
import json
import math
import sys
import torch
from torch.nn import functional as F
from slot_train import ROOT, KINDS, Slots, train
from slot_bound import bounds
from slot_eval import audit


@torch.no_grad()
def calibrate(model):
    a,b,k = torch.cartesian_prod(torch.arange(4),torch.arange(4),torch.arange(3)).T
    pair = F.one_hot(torch.stack([a,b],1),4).double()
    model.double()
    reference = model.update(pair,k).argmax(-1,keepdim=True)
    candidates = []
    for eps in torch.logspace(-5,-0.4,80).tolist():
        lower,upper = bounds(model,pair,k,eps)
        competitor = upper.scatter(-1,reference,-torch.inf).amax(-1,keepdim=True)
        margin = float((lower.gather(-1,reference)-competitor).min())
        if margin<=1e-4:
            continue
        factor = max(1.,1.01*math.log(3*(1-eps)/eps)/margin)
        candidates.append((factor,eps,margin))
    model.float()
    if not candidates:
        raise ValueError('No positive bound')
    return min(candidates)


@torch.no_grad()
def compare(model,factor,n=128,width=32,depth=1024):
    rng = torch.Generator().manual_seed(999101)
    def draw(maximum,*shape):
        return torch.randint(maximum,shape,generator=rng)
    truth = draw(4,n,width)
    state = F.one_hot(truth,4).float().repeat(5,1,1)
    rows = torch.arange(n)
    both = torch.arange(len(state))[:,None]
    modes = ['soft','four','sixteen','calibrated','rounded']
    scales = torch.tensor([6.,24.,96.,6.*factor,6.]).repeat_interleave(n)
    model.scale = scales[:,None,None]
    results = {}
    max_deviation = 0.
    for step in range(1,depth+1):
        a,b,k = draw(width,n),draw(width-1,n),draw(3,n)
        b += b>=a
        slots = torch.stack([a,b],1).repeat(len(modes),1)
        out = model.update(state[both,slots],k.repeat(len(modes)))
        out[-n:] = F.one_hot(out[-n:].argmax(-1),4).float()
        max_deviation = max(max_deviation,float((out[-2*n:-n]-out[-n:]).abs().max()))
        state[both,slots] = out
        truth[rows,b] ^= ((truth[rows,a] >> (k==1).long()) & 1) << (k!=0).long()
        if step in (64,128,depth):
            exact = (state.argmax(-1)==truth.repeat(len(modes),1)).all(1).view(len(modes),n)
            results[str(step)] = dict(zip(modes,exact.sum(1).tolist()))
    model.scale = 6.
    return results,max_deviation


if __name__=='__main__':
    torch.set_num_threads(1)
    for seed in range(801,811):
        for kind in KINDS:
            folder = ROOT/f'{kind}-{seed}'
            file = folder/'scale.json'
            if '--score' in sys.argv and not file.exists():
                train(kind,seed)
                model = Slots(kind)
                model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
                factor,eps,margin = calibrate(model)
                row = audit(model)
                results,dev = compare(model,factor)
                row.update(factor=factor,eps=eps,margin=margin,counts=results,deviation=dev)
                file.write_text(json.dumps(row,indent=2))
            r = json.loads(file.read_text())
            print(seed,kind,r['errors'],round(r['factor'],3),r['deviation']<=r['eps'],
                  list(r['counts']['1024'].values()),flush=True)

