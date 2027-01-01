"""Evaluate all questions and matched source edits on the same histories."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from linked import exhaustive, sample, HIDDEN, FAMILIAR
from memory_eval import queries
from memory_run import model_for


def matched(x):
    # The exhaustive set already contains both versions of every program.
    rows = torch.arange(len(x))
    b = x[:,3,0]
    where = (x[:,:3,1]==b[:,None]).long().argmax(1)
    lookup = {row.tobytes():i for i,row in enumerate(x.numpy())}
    def sibling(bit):
        edited = x.clone()
        edited[rows,where,2] ^= bit
        return torch.tensor([lookup[r.tobytes()] for r in edited.numpy()])
    return sibling(1), sibling(2), (x[rows,where,2]%2==1)


def rate(mask):
    return mask.double().mean().item()


def metrics(p,y):
    return dict(query=rate(p==y),complete=rate((p==y).all(1)))


def diagnostic(x,y,p):
    flip,control,active = matched(x)
    rows = torch.arange(len(x))
    b,a,c = x[:,3,0],x[:,3,1],x[:,4,1]
    result = metrics(p,y)
    for name,q in [('B',b),('A',a),('C',c)]:
        result[name] = rate(p[rows,q]==y[rows,q])
    right = (p==y).all(1)
    correct_c = p[rows,c]==y[rows,c]
    result.update(active_C=rate(correct_c[active]),
                  inactive_C=rate(correct_c[~active]),
                  paired_C=rate(correct_c & correct_c[flip]),
                  paired_all=rate(right & right[flip]),
                  control_C=rate(p[rows,c]==p[control,c]))
    for op in (4,6):
        result[f'first{op}'] = rate(right[x[:,3,2]==op])
    return result


@torch.no_grad()
def score(path):
    cfg = json.loads((path/'config.json').read_text())
    model = model_for(cfg['name'])
    model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()

    def predict(x):
        return torch.cat([model(b.to(device)).argmax(1).cpu()
                          for b in queries(x).split(256)]).reshape(-1,3)
    x,y = exhaustive(HIDDEN)
    results = {'new':diagnostic(x,y,predict(x))}
    for key,pairs in [('seen',FAMILIAR),('flow',[(4,4),(5,5)]),
                      ('one',[(4,),(5,),(6,)])]:
        x,y = exhaustive(pairs)
        results[key] = metrics(predict(x),y)
    for d in (4,8,16):
        x,y = sample(np.random.default_rng(60100+d),4096,d,uniform=True)
        results[f'uniform{d}'] = metrics(predict(x),y)
    (path/'eval.json').write_text(json.dumps(results,indent=2))
    print(path,results['new']['complete'],flush=True)


def report(root):
    groups = {}
    for p in sorted(root.glob('*/eval.json')):
        cfg = json.loads((p.parent/'config.json').read_text())
        groups.setdefault(cfg['name'],[]).append(json.loads(p.read_text()))
    print('metric',*groups,sep=' | ')
    for key,metrics_dict in next(iter(groups.values()))[0].items():
        for metric in metrics_dict:
            cells = []
            for group in groups.values():
                a = np.array([d[key][metric]*100 for d in group])
                cells.append(f'{a.mean():.2f} +/- {a.std(ddof=1):.2f}' if len(a)>1 else f'{a[0]:.2f}')
            print(key+'.'+metric,*cells,sep=' | ')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('links'))
    parser.add_argument('--score',action='store_true')
    args = parser.parse_args()
    if args.score:
        for p in sorted(args.root.glob('*/model.pt')):
            score(p.parent)
    report(args.root)

