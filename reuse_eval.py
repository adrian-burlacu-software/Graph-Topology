"""Five paths to the same register values, then an identical two-link suffix."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from linked import PERMS, HIDDEN, program
from memory_eval import queries
from models import build
from reuse import trajectory


def paths(n=4096,seed=823710,novel=True,random_edges=False):
    rng = np.random.default_rng(seed)
    rows = np.arange(n)
    common = rng.integers(4,size=(n,3))
    roles = PERMS[rng.integers(6,size=n)]
    pairs = HIDDEN if novel else [(4,4),(5,5)]
    suffix = np.array(pairs)[rng.integers(2,size=n)]
    q = rng.integers(3,size=n)
    tail,y = program(common,PERMS[rng.integers(6,size=n)],roles,suffix,q)
    histories = [tail]
    for depth in range(1,5):
        initial = common.copy()
        following = suffix[:,0]
        prefix = np.empty((n,depth,3),dtype=np.int64)
        # Each operation is its own inverse. Walk backwards from the meeting
        # point, excluding any extra withheld pair, even across the join.
        for j in range(depth-1,-1,-1):
            op = rng.integers(4,7,size=n)
            bad = ((op==4)&(following==6)) | ((op==6)&(following==5))
            while bad.any():
                op[bad] = rng.integers(4,7,size=bad.sum())
                bad = ((op==4)&(following==6)) | ((op==6)&(following==5))
            if random_edges:
                src,dst = PERMS[rng.integers(6,size=n),:2].T
            else:
                src = roles[:,(j-depth)%3]
                dst = roles[:,(j-depth+1)%3]
            prefix[:,j] = np.stack([src,dst,op],axis=1)
            mask = np.where(op==5,2,1)
            triggered = (initial[rows,src]&mask)!=0
            initial[rows,dst] ^= np.where(triggered,np.where(op==4,1,2),0)
            following = op
        order = PERMS[rng.integers(6,size=n)]
        sets = np.stack([np.zeros_like(order),order,np.take_along_axis(initial,order,axis=1)],axis=2)
        histories.append(torch.cat([torch.from_numpy(sets),torch.from_numpy(prefix),tail[:,3:]],1))
    return histories,torch.from_numpy(common),y


@torch.no_grad()
def measure(model,device,case):
    histories,common,y = case
    predictions,states = [],[]
    for x in histories:
        z = []
        h = []
        for b in queries(x).split(768):
            trajectory_batch = trajectory(model,b.to(device))
            z.append(model.out(trajectory_batch[:,-1]).argmax(1).cpu())
            h.append(trajectory_batch[::3,-4].cpu())
        states.append(torch.cat(h))
        predictions.append(torch.cat(z).reshape(-1,3))
    p = torch.stack(predictions)
    h = torch.stack(states)
    correct = (p==y).all(2)
    same = (p==p[:1]).all(2).all(0)
    # Normalize the path-dependent variation by the total variation.
    within = (h-h.mean(0)).square().mean()
    total = (h-h.mean((0,1))).square().mean()
    return dict(all_five=correct.all(0).double().mean().item(),
                agreement=same.double().mean().item(),
                unanimous_wrong=(same&~correct[0]).double().mean().item(),
                mean_complete=correct.double().mean().item(),
                path_fraction=(within/total.clamp_min(1e-12)).item(),
                total_variance=total.item(),
                by_depth=correct.double().mean(1).tolist())


def evaluate(root):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cases = dict(heldout=paths(),familiar=paths(seed=823711,novel=False),
                 arbitrary=paths(seed=823712,random_edges=True))
    for file in sorted(root.glob('*/model.pt')):
        name = file.parent.name.split('-')[0]
        if name not in ('signed','gru','two'):
            continue
        model = build(name)
        model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        model.to(device).eval()
        result = {key:measure(model,device,case) for key,case in cases.items()}
        (file.parent/'reuse.json').write_text(json.dumps(result,indent=2))
        print(file.parent,round(100*result['heldout']['all_five'],2),flush=True)


def report(roots):
    for name in ['signed','gru','two']:
        for root in roots:
            scores = [json.loads(p.read_text()) for p in sorted(root.glob(name+'-*/reuse.json'))]
            if not scores:
                continue
            print(name,root,len(scores))
            for key in scores[0]:
                cells = []
                for metric in ('all_five','agreement','mean_complete','path_fraction'):
                    a = np.array([s[key][metric] for s in scores])*100
                    cells.append(f'{a.mean():.2f} +/- {a.std(ddof=1):.2f}' if len(a)>1 else f'{a[0]:.2f}')
                print(key,*cells,sep=' | ')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--roots',type=Path,nargs='+',default=[Path('links'),Path('aligned')])
    parser.add_argument('--score',action='store_true')
    args = parser.parse_args()
    if args.score:
        for folder in args.roots:
            evaluate(folder)
    report(args.roots)


