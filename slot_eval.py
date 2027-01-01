"""Direct neural execution with continuous or discretized pair updates."""
import json
import sys
import torch
from torch.nn import functional as F
from slot_train import ROOT, SEEDS, KINDS, Slots


@torch.no_grad()
def score(model,width,n=512,depth=1024):
    rng = torch.Generator().manual_seed(997000+width)
    def draw(maximum,*shape):
        return torch.randint(maximum,shape,generator=rng)
    truth = draw(4,n,width)
    state = F.one_hot(truth,4).float().repeat(2,1,1)
    rows = torch.arange(n)
    both = torch.arange(2*n)[:,None]
    result = {}
    for step in range(1,depth+1):
        a,b,k = draw(width,n),draw(width-1,n),draw(3,n)
        b += b>=a
        slots = torch.stack([a,b],1).repeat(2,1)
        out = model.update(state[both,slots],k.repeat(2))
        out[n:] = F.one_hot(out[n:].argmax(-1),4).float()
        state[both,slots] = out
        truth[rows,b] ^= ((truth[rows,a] >> (k==1).long()) & 1) << (k!=0).long()
        if step in (64,128,depth):
            exact = (state.argmax(-1)==truth.repeat(2,1)).all(1).view(2,n)
            result[str(step)] = exact.sum(1).tolist()
    return result


@torch.no_grad()
def audit(model):
    a,b,k = torch.cartesian_prod(torch.arange(4),torch.arange(4),torch.arange(3)).T
    pair = torch.stack([a,b],1)
    p = model.update(F.one_hot(pair,4).float(),k)
    pair[:,1] ^= ((a >> (k==1).long()) & 1) << (k!=0).long()
    return dict(errors=int((p.argmax(-1)!=pair).any(1).sum()),
                min_probability=float(p.gather(2,pair[:,:,None]).min()))


def evaluate(folder,kind):
    model = Slots(kind)
    model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
    result = audit(model)
    for width in (3,32):
        result[str(width)] = score(model,width)
    (folder/'eval.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    for seed in SEEDS:
        for kind in KINDS:
            folder = ROOT/f'{kind}-{seed}'
            if '--score' in sys.argv and not (folder/'eval.json').exists():
                evaluate(folder,kind)
            r = json.loads((folder/'eval.json').read_text())
            print(seed,kind,r['errors'],round(r['min_probability'],4),
                  r['3']['1024'],r['32']['1024'],flush=True)

