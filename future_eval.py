"""Evaluate all checkpoints on identical fresh samples without changing old files."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from reuse_eval import measure,paths
from reuse_stress import streams
from memory_eval import queries
from models import build
from linked import exhaustive,HIDDEN
from linked_eval import diagnostic


def source(mode,seed):
    root = 'repeat_paths' if mode in ('plain','aligned') and seed in (401,402,403) else 'futures'
    return Path(root)/mode/f'two-{seed}'


@torch.no_grad()
def score(mode,seed,cases,stress_seed=816700):
    path = source(mode,seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build('two')
    model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    def predict(x):
        return torch.cat([model(b.to(device)).argmax(1).cpu()
                          for b in queries(x).split(384)]).reshape(-1,3)
    result = {k:measure(model,device,case) for k,case in cases.items()}
    x,y = exhaustive(HIDDEN)
    result['linked'] = diagnostic(x,y,predict(x))
    for d in (4,16,64,128):
        x,y = streams(2048,d,stress_seed+d)
        result[str(d)] = (predict(x)==y).all(1).double().mean().item()
    output = Path('future_results')/f'{mode}-{seed}.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result,indent=2))
    print(mode,seed,round(result['heldout']['all_five']*100,2),flush=True)


def report(modes,seeds):
    print('five | agree | arbitrary | fraction | linked | 4 | 16 | 64 | 128 | training seconds')
    for mode in modes:
        rows = []
        for seed in seeds:
            r = json.loads((Path('future_results')/f'{mode}-{seed}.json').read_text())
            h = r['heldout']
            cfg = json.loads((source(mode,seed)/'config.json').read_text())
            rows.append([h['all_five'],h['agreement'],r['arbitrary']['all_five'],
                         h['path_fraction'],r['linked']['complete'],
                         *[r[str(d)] for d in (4,16,64,128)],cfg['seconds']/100])
        a = 100*np.array(rows)
        print(mode,'by seed',a[:,0].round(2))
        print(' | '.join(f'{v.mean():.2f} +/- {v.std(ddof=1):.2f}' for v in a.T))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--score',action='store_true')
    p.add_argument('--modes',nargs='+',default=['plain','self','observed','aligned'])
    p.add_argument('--seeds',type=int,nargs='+',default=[401,402,403])
    args = p.parse_args()
    if args.score:
        cases = dict(heldout=paths(seed=816600),arbitrary=paths(seed=816601,random_edges=True))
        for mode in args.modes:
            for seed in args.seeds:
                score(mode,seed,cases)
    report(args.modes,args.seeds)


