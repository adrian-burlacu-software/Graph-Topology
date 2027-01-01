"""One CPU thread, one policy at a time, model input and output included."""
import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from slot_train import ROOT, Slots, KINDS
from slot_bound import threshold


def tape():
    rng = torch.Generator().manual_seed(999202)
    def draw(maximum,*shape):
        return torch.randint(maximum,shape,generator=rng)
    start = draw(4,128,32)
    a,b,k = draw(32,128,128),draw(31,128,128),draw(3,128,128)
    b += b>=a
    return start,torch.stack([a,b],2),k


@torch.inference_mode()
def run(model,data,mode,factor,eps):
    start,slots,ops = data
    model.scale = 6*dict(calibrated=factor,fixed=4).get(mode,1)
    h = F.one_hot(start,4).float()
    rows = torch.arange(len(start))[:,None]
    for event,k in zip(slots,ops):
        v = model.update(h[rows,event],k)
        if mode=='rounded':
            v = F.one_hot(v.argmax(-1),4).float()
        elif mode=='gate':
            mask = (v.amax(-1)<1-eps).any(1)
            v[mask] = F.one_hot(v[mask].argmax(-1),4).float()
        h[rows,event] = v
    return h.argmax(-1)


def benchmark(seed,kind,folder):
    model = Slots(kind)
    model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
    eps = threshold(model)
    model.float()
    factor = json.loads((folder/'scale.json').read_text())['factor']
    data = tape()
    modes = ['soft','rounded','gate','calibrated','fixed']
    def predict(p):
        return run(model,data,p,factor,eps)
    ref = predict('rounded')
    result = {p:dict(ms=[],changed=int((predict(p)!=ref).any(1).sum())) for p in modes}
    rng = np.random.default_rng(seed)
    for _ in range(5):
        for p in rng.permutation(modes):
            start = time.perf_counter()
            predict(p)
            result[p]['ms'].append(1000*(time.perf_counter()-start))
    (folder/'time.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    for kind in KINDS:
        rows = []
        for seed in range(801,811):
            folder = ROOT/f'{kind}-{seed}'
            file = folder/'time.json'
            if '--score' in sys.argv and not file.exists():
                benchmark(seed,kind,folder)
            rows.append(json.loads(file.read_text()))
        for p in rows[0]:
            print(kind,p,round(float(np.median([r[p]['ms'] for r in rows])),2),
                  sum(r[p]['changed'] for r in rows),flush=True)

