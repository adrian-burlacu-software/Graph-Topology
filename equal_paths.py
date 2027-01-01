"""Fixed-length control with identical write order and exhaustive starting states."""
import json
from pathlib import Path
import sys
import torch
from linked import exhaustive, HIDDEN
from models import build
from reuse_eval import measure


def equal_paths():
    tail,y = exhaustive(HIDDEN)
    n = len(y)
    rows = torch.arange(n)
    order = tail[:,:3,1]
    common = torch.zeros_like(y).scatter(1,order,tail[:,:3,2])
    b,a,c = tail[:,3,0],tail[:,3,1],tail[:,4,1]
    histories = []
    # The four legal pairs that can precede either withheld suffix without
    # adding another withheld pair, on the same cyclic A -> C -> B prefix.
    for left,right in [(4,5),(5,5),(5,6),(6,6)]:
        initial = common.clone()
        initial[rows,b] ^= ((initial[rows,c] & (2 if right==5 else 1))!=0).long()*2
        initial[rows,c] ^= ((initial[rows,a] & (2 if left==5 else 1))!=0).long()*(1 if left==4 else 2)
        sets = tail[:,:3].clone()
        sets[:,:,2] = initial.gather(1,order)
        edges = torch.stack([torch.stack([a,c,torch.full_like(a,left)],1),
                             torch.stack([c,b,torch.full_like(b,right)],1)],1)
        histories.append(torch.cat([sets,edges,tail[:,3:]],1))
    return histories,common,y


def score(root):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    case = equal_paths()
    for path in sorted(root.glob('*/model.pt')):
        name = path.parent.name.split('-')[0]
        if name not in ('signed','gru','two'):
            continue
        model = build(name)
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        result = measure(model.to(device).eval(),device,case)
        # Reuse the scoring implementation with the correct number of paths.
        result['all_four'] = result.pop('all_five')
        (path.parent/'equal.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    for folder in ('links','writes','plain','aligned'):
        root = Path(folder)
        if '--score' in sys.argv:
            score(root)
        for name in ('signed','gru','two'):
            items = [json.loads(p.read_text()) for p in sorted(root.glob(name+'-*/equal.json'))]
            if items:
                print(folder,name,*(round(sum(d[k] for d in items)*100/len(items),2)
                                    for k in ('all_four','agreement','mean_complete','path_fraction')))

