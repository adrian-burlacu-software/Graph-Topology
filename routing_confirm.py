"""Paired sparse replication on five new split/alphabet/model seeds."""
from pathlib import Path
import itertools
import json
import sys
import time
import numpy as np
import torch
from routing import build, train
from routing_stress import robust, data
from routing_induce import Induced

ROOT = Path('confirm_route')
ARMS = ('transformer','gru','shared','expert','infer_shared','infer_expert')


def run(seed,perm):
    (x,y),(test,target) = data(seed,perm)
    subset = torch.randperm(len(x),generator=torch.Generator().manual_seed(seed+500))[:768]
    rest = torch.ones(len(x),dtype=torch.bool)
    rest[subset] = False
    dataset = x[subset],y[subset],None
    start = time.perf_counter()
    try:
        weights,_ = robust(*dataset[:2])
    except ValueError:
        weights = None
    ms = 1000*(time.perf_counter()-start)
    def builder(kind):
        if not kind.startswith('infer_'):
            return build(kind)
        model = Induced(kind[6:])
        with torch.no_grad():
            model.route.weight.copy_(weights)
            model.route.bias.zero_()
        model.route.requires_grad_(False)
        return model
    for kind in ARMS:
        folder = ROOT/f'{kind}-{seed}'
        file = folder/'confirm.json'
        if file.exists():
            continue
        if weights is None and kind.startswith('infer_'):
            folder.mkdir(parents=True,exist_ok=True)
            file.write_text(json.dumps(dict(seed=seed,perm=perm,abstain=True,held=0)))
            continue
        train(kind,seed,ROOT,builder,dataset=dataset)
        model = builder(kind)
        model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
        model.eval()
        with torch.inference_mode():
            def exact(a,b):
                return int(((model(a)>.5)==b).all(1).sum())
            row = dict(seed=seed,perm=perm,fit=exact(x[subset],y[subset]),
                       omitted=exact(x[rest],y[rest]),held=exact(test,target),
                       induction_ms=ms if kind.startswith('infer_') else 0)
        file.write_text(json.dumps(row,indent=2))
        print(seed,kind,row['held'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--train' in sys.argv:
        for i,perm in enumerate(list(itertools.permutations(range(3)))[1:]):
            run(921+i,perm)
    for k in ARMS:
        rows = [json.loads((ROOT/f'{k}-{s}'/'confirm.json').read_text()) for s in range(921,926)]
        print(k,[round(np.mean([r.get(p,0) for r in rows])*100/n,2)
                 for p,n in [('fit',768),('omitted',384),('held',288)]],[r['held'] for r in rows])

