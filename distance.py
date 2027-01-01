"""Paired length tests on independent cases. Run with --score to create JSON."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from models import build
from task import batch, TABLE

MODELS = ['signed','norm','gru']
SEEDS = range(101,111)


def streams(depth, unrestricted):
    rng = np.random.default_rng(411700 + depth + 1000*unrestricted)
    n = 4096
    x,y,pos = batch(rng,n,depth,noise=4,novel=True)
    if unrestricted:
        # Draw every opcode independently, allowing multiple withheld pairs.
        rows = np.arange(n)
        ops = rng.integers(4,size=(n,depth))
        x[rows[:,None],pos[:,2:],2] = torch.from_numpy(ops).long()
        value = x[rows,pos[:,1],2].numpy()-4
        for op in ops.T:
            value = TABLE[op,value]
        y = torch.from_numpy(value)
    return x,y


def folder(name,seed):
    return Path('longrun' if name=='signed' else 'confirm') / f'{name}-{seed}'


@torch.no_grad()
def score(name,seed):
    path = folder(name,seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build(name)
    model.load_state_dict(torch.load(path/'model.pt', map_location='cpu',weights_only=True))
    model.to(device).eval()
    result = {}
    for unrestricted in (False,True):
        for d in (4,16,32,64,128):
            x,y = streams(d,unrestricted)
            pred = torch.cat([model(b.to(device)).argmax(1) for b in x.split(256)]).cpu()
            key = ('uniform' if unrestricted else 'one') + str(d)
            result[key] = (pred==y).float().mean().item()
    (path/'length.json').write_text(json.dumps(result,indent=2))


def report():
    by_model = {}
    for name in MODELS:
        rows = [json.loads((folder(name,s)/'length.json').read_text()) for s in SEEDS]
        by_model[name] = {k:100*np.array([r[k] for r in rows]) for k in rows[0]}
    print('metric        signed            norm              gru               signed - gru')
    for key in by_model['signed']:
        values = [by_model[m][key] for m in MODELS]
        values.append(values[0]-values[-1])
        print(f'{key:12}', *[f'{v.mean():6.2f} +/- {v.std(ddof=1):5.2f}  ' for v in values])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--score',action='store_true')
    args = parser.parse_args()
    if args.score:
        for name in MODELS:
            for seed in SEEDS:
                score(name,seed)
    report()

