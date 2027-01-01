"""Evaluate without the balanced-count and write-placement patterns."""
from pathlib import Path
import json
import numpy as np
import torch
from memory_eval import queries
from memory_run import model_for
from task import TABLE


def irregular(rng,n,events,overwrite):
    rows = np.arange(n)
    x = np.zeros((n,events+4,3),dtype=np.int64)
    values = rng.integers(4,size=(n,3))
    order = rng.random((n,3)).argsort(axis=1)
    x[:,:3,1] = order
    x[:,:3,2] = np.take_along_axis(values,order,axis=1)+4
    for i in range(3,3+events):
        k = rng.integers(3,size=n)
        op = rng.integers(4,size=n)
        write = rng.random(n)<overwrite
        values[rows,k] = np.where(write,op,TABLE[op,values[rows,k]])
        x[:,i,1] = k
        x[:,i,2] = op+4*write
    x[:,-1,0] = 1
    x[:,-1,1] = rng.integers(3,size=n)
    return torch.from_numpy(x),torch.from_numpy(values).long()


@torch.no_grad()
def score(path):
    name = path.name.split('-')[0]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model_for(name)
    model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    result = {}
    for events in [12,48]:
        for rate in [0,.2]:
            x,y = irregular(np.random.default_rng(625000+events+int(rate*100)),4096,events,rate)
            z = torch.cat([model(b.to(device)).argmax(1).cpu()
                           for b in queries(x).split(256)]).reshape(-1,3)
            key = f'{events}_{rate}'
            result[key] = dict(query=(z==y).float().mean().item(),
                               complete=(z==y).all(1).float().mean().item())
    (path/'irregular.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    import sys
    root = Path('delayed_confirm')
    if '--score' in sys.argv:
        for p in sorted(root.glob('*/model.pt')):
            score(p.parent)
    for name in ['signed','gru','transformer']:
        data = [json.loads(p.read_text()) for p in sorted(root.glob(name+'-*/irregular.json'))]
        for k in data[0]:
            a = np.array([d[k]['complete']*100 for d in data])
            print(name,k,round(a.mean(),2),round(a.std(ddof=1),2))

