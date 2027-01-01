import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from models import build
from task import batch, TABLE


def cases(depth, novel, n, offset=0):
    rng = np.random.default_rng(81400 + offset + depth + 100*novel)
    x, y, pos = batch(rng, n, depth, novel=novel)
    rows = torch.arange(n)
    diff = x[rows,pos[:,0],2] ^ x[rows,pos[:,1],2]
    edit = 1 + (diff == 1).long()
    changed = x.clone()
    changed[rows,pos[:,1],2] ^= edit
    target = changed[rows,pos[:,1],2].numpy()-4
    for p in pos[:,2:].T:
        target = TABLE[x[rows,p,2].numpy(),target]
    stale = x.clone()
    stale[rows,pos[:,0],2] ^= edit
    noisy = x.clone()
    mask = x[:,:,0] != x[:,:,1]
    noisy[:,:,2][mask] ^= 1
    long = torch.empty(n,x.size(1)+8,3,dtype=torch.long)
    long[:,:,0] = x[:,:1,0]
    long[:,:,1] = (long[:,:,0]+torch.from_numpy(rng.integers(1,3,long.shape[:2])))%3
    long[:,:,2] = torch.from_numpy(rng.integers(8,size=long.shape[:2]))
    slots = np.sort(rng.random(long.shape[:2]).argsort()[:,:x.size(1)],axis=1)
    long[rows[:,None],slots] = x
    return x, y, changed, torch.from_numpy(target), stale, noisy, long


@torch.no_grad()
def evaluate(path, n, device, offset=0):
    cfg = json.loads((path/'config.json').read_text())
    model = build(cfg['name'])
    model.load_state_dict(torch.load(path/'model.pt', map_location='cpu', weights_only=True))
    model.to(device).eval()

    def predict(x):
        return torch.cat([model(b.to(device)).argmax(1) for b in x.split(256)]).cpu()

    def rate(a):
        return a.float().mean().item()

    results = {}
    for novel in (False,True):
        for d in range(2 if novel else 1, 5):
            x,y,c,t,s,r,l = cases(d,novel,n,offset)
            a,b,u,v = predict(torch.cat([x,c,s,r])).chunk(4)
            assert (t!=y).all()
            key = ('new' if novel else 'seen')+str(d)
            results[key] = dict(acc=rate(a==y), both=rate((a==y)&(b==t)),
                                select=rate((a!=b)&(a==u)&(a==v)), stale_flip=rate(a!=u),
                                noise_flip=rate(a!=v), extra=rate(predict(l)==y))
    sample = x[:256].to(device)
    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()
    for _ in range(10):
        model(sample)
    sync()
    start = time.perf_counter()
    for _ in range(100):
        model(sample)
    sync()
    results['batch_ms'] = (time.perf_counter()-start)*10
    results['n'] = n
    results['offset'] = offset
    results['device'] = device
    (path/'eval.json').write_text(json.dumps(results,indent=2))
    print(path, [round(v['acc'],3) for v in results.values() if isinstance(v,dict)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',default='runs')
    parser.add_argument('--n',type=int,default=4096)
    parser.add_argument('--offset',type=int,default=0)
    args = parser.parse_args()
    for file in sorted(Path(args.root).glob('*/model.pt')):
        evaluate(file.parent,args.n,'cuda' if torch.cuda.is_available() else 'cpu',args.offset)



