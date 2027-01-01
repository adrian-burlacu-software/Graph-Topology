"""New random directed graphs throughout the stream, including its final edges."""
import json
from pathlib import Path
import numpy as np
import torch
from linked import PERMS
from models import build
from memory_eval import queries


def streams(n,depth,seed):
    rng = np.random.default_rng(seed)
    rows = np.arange(n)
    x = np.zeros((n,depth+4,3),dtype=np.int64)
    state = rng.integers(4,size=(n,3))
    order = PERMS[rng.integers(6,size=n)]
    x[:,:3,1] = order
    x[:,:3,2] = np.take_along_axis(state,order,axis=1)
    for i in range(3,3+depth):
        src,dst = PERMS[rng.integers(6,size=n),:2].T
        code = rng.integers(4,7,size=n)
        x[:,i] = np.stack([src,dst,code],1)
        test = np.where(code==5,2,1)
        value = np.where(code==4,1,2)
        state[rows,dst] ^= np.where(state[rows,src]&test,value,0)
    x[:,-1,2] = 7
    return torch.from_numpy(x),torch.from_numpy(state).long()


@torch.no_grad()
def score(root):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build('two')
    model.load_state_dict(torch.load(root/'model.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    result = {}
    for d in (4,16,64,128):
        x,y = streams(2048,d,991100+d)
        p = torch.cat([model(b.to(device)).argmax(1).cpu()
                       for b in queries(x).split(384)]).reshape(-1,3)
        result[str(d)] = (p==y).all(1).float().mean().item()
    (root/'stress.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    import sys
    for mode in ('plain','aligned'):
        data = []
        for seed in range(401,404):
            root = Path('repeat_paths')/mode/f'two-{seed}'
            d = score(root) if '--score' in sys.argv else json.loads((root/'stress.json').read_text())
            data.append([d[str(k)] for k in (4,16,64,128)])
        a = np.array(data)*100
        print(mode,'4,16,64,128')
        print(a.round(2))
        print('mean',a.mean(0).round(2),'sd',a.std(0,ddof=1).round(2))

