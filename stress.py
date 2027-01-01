"""Evaluate length extrapolation and exhaustive noiseless four-operation streams."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from models import build
from task import batch, TABLE


def exhaustive():
    items = torch.cartesian_prod(torch.arange(3), *[torch.arange(4)]*6)
    items = items[items[:,1] != items[:,2]]
    keys = items[:,0,None].expand(-1,6)
    codes = items[:,1:].clone()
    codes[:,:2] += 4
    y = items[:,2].numpy()
    for op in items[:,3:].T:
        y = TABLE[op.numpy(),y]
    count = (items[:,3:].diff(dim=1)%4 == 1).sum(dim=1)
    return torch.stack([keys, keys, codes], -1), torch.from_numpy(y), count


@torch.no_grad()
def score(path, device):
    cfg = json.loads((path/'config.json').read_text())
    model = build(cfg['name'])
    model.load_state_dict(torch.load(path/'model.pt', map_location='cpu',weights_only=True))
    model.to(device).eval()

    def correct(x,y):
        predictions = [model(b.to(device)).argmax(1).cpu() for b in x.split(256)]
        return torch.cat(predictions) == y

    x,y,count = exhaustive()
    ok = correct(x,y)
    result = {'all4':ok.float().mean().item()}
    for k in range(4):
        result[f'pairs{k}'] = ok[count==k].float().mean().item()
    for depth in (8,16,32):
        x,y,_ = batch(np.random.default_rng(90500+depth),4096,depth,noise=4,novel=True)
        result[f'depth{depth}'] = correct(x,y).float().mean().item()
    (path/'stress.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',default='confirm')
    args = parser.parse_args()
    for file in sorted(Path(args.root).glob('*/model.pt')):
        score(file.parent,'cuda' if torch.cuda.is_available() else 'cpu')

