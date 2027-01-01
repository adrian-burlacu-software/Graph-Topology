"""Paired delayed-query evaluation, including a one-register counterfactual."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from delayed import streams
from task import TABLE
from memory_run import model_for


CASES = dict(recall=(0,'seen',2), familiar=(4,'seen',2), novel=(4,'new',2),
             extra=(4,'new',12), uniform=(4,'uniform',2), long=(16,'uniform',2))


def queries(x):
    copies = x[:,None].expand(-1,3,-1,-1).clone()
    copies[:,:,-1,1] = torch.arange(3)
    return copies.flatten(0,1)


def edit(x,y):
    # Change the last write of the originally sampled address.
    n = len(x)
    rows = torch.arange(n)
    q = x[:,-1,1]
    mask = x[:,:-1,1] == q[:,None]
    writes = mask & (x[:,:-1,2]>=4)
    pos = (writes*torch.arange(mask.size(1))).amax(1)
    other = x.clone()
    other[rows,pos,2] ^= 1
    answer = y.clone()
    value = other[rows,pos,2]-4
    ops = x[:,:-1,2][mask & ~writes].reshape(n,-1)
    for op in ops.T:
        value = torch.as_tensor(TABLE)[op,value]
    answer[rows,q] = value
    return other,answer


@torch.no_grad()
def score(path,offset):
    cfg = json.loads((path/'config.json').read_text())
    model = model_for(cfg['name'])
    model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()

    def predict(x):
        return torch.cat([model(b.to(device)).argmax(1).cpu()
                          for b in queries(x).split(256)]).reshape(-1,3)

    result = dict(offset=offset,n=4096)
    for i,(name,(depth,split,stale)) in enumerate(CASES.items()):
        x,y = streams(np.random.default_rng(43000+i+offset),4096,depth,split,stale)
        p = predict(x)
        right = p==y
        d = dict(query=right.float().mean().item(),complete=right.all(1).float().mean().item())
        if name=='novel':
            other,answer = edit(x,y)
            p2 = predict(other)
            d['paired'] = (right.all(1)&(p2==answer).all(1)).float().mean().item()
            d['select'] = ((p!=p2)==(y!=answer)).all(1).float().mean().item()
            last = x[:,-2,1]
            recent = torch.arange(3)==last[:,None]
            d['last'] = right[recent].float().mean().item()
            d['earlier'] = right[~recent].float().mean().item()
        result[name] = d
    (path/'eval.json').write_text(json.dumps(result,indent=2))
    print(path,result['novel'],flush=True)


def report(root):
    groups = {}
    for p in sorted(root.glob('*/eval.json')):
        cfg = json.loads((p.parent/'config.json').read_text())
        data = json.loads(p.read_text())
        groups.setdefault(cfg['name'],[]).append(data)
        print(p.parent.name,round(data['novel']['complete']*100,3),round(data['long']['complete']*100,3))
    print('metric',*groups,sep=' | ')
    for case in CASES:
        for metric in next(iter(groups.values()))[0][case]:
            cells = []
            for group in groups.values():
                a = np.array([d[case][metric]*100 for d in group])
                cells.append(f'{a.mean():.2f} +/- {a.std(ddof=1):.2f}' if len(a)>1 else f'{a[0]:.2f}')
            print(case+'.'+metric,*cells,sep=' | ')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('memory'))
    parser.add_argument('--score',action='store_true')
    parser.add_argument('--offset',type=int,default=0)
    args = parser.parse_args()
    if args.score:
        for p in sorted(args.root.glob('*/model.pt')):
            score(p.parent,args.offset)
    report(args.root)

