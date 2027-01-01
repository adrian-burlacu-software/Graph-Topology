"""Exhaustive command composition and intervention audit."""
import itertools
import json
import sys
import time
import numpy as np
import torch
from routing import ROOT, SEEDS, ARMS, Controller, build, cases, commands, encode


@torch.no_grad()
def alignment(model):
    result = {}
    mapping = None
    for held in (False,True):
        ops = commands(held)
        g = model.gates(encode(ops),ops if model.kind=='oracle' else None)
        a,b,k = g.argmax(-1).T
        if mapping is None:
            mapping = max(itertools.permutations(range(3)),
                          key=lambda p:int((torch.tensor(p)[k]==ops[:,2]).sum()))
        q = torch.stack([a,b,torch.tensor(mapping)[k]],1)==ops
        result['held' if held else 'familiar'] = dict(matches=q.sum(0).tolist(),
            joint=int(q.all(1).sum()),n=len(q),confidence=g.amax(-1).mean(0).tolist(),
            codes=g.argmax(-1).tolist())
    return result


@torch.inference_mode()
def evaluate(kind,seed,root=ROOT,builder=build):
    folder = root/f'{kind}-{seed}'
    file = folder/'eval.json'
    if file.exists():
        return
    model = builder(kind)
    model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
    model.eval()
    row = json.loads((folder/'config.json').read_text())
    structured = isinstance(model,Controller)
    if structured:
        row['route'] = alignment(model)
    for pattern in ('FF','FH','HF','HH'):
        x,y,ops = cases(pattern)
        labels = ops if kind=='oracle' else None
        pred = model(x,labels)
        def right(p):
            return int(((p>.5)==y).all(1).sum())
        r = dict(n=len(x),correct=right(pred),bit=float(((pred>.5)==y).float().mean()),
                 copy=right(x[:,0,:3]))
        if structured:
            for alter in ('swap','uniform','hard'):
                r[alter] = right(model(x,labels,alter))
        row[pattern] = r
    row['ms'] = []
    for _ in range(21):
        start = time.perf_counter()
        model(x,labels)
        row['ms'].append(1000*(time.perf_counter()-start))
    file.write_text(json.dumps(row,indent=2))


def report(arms=ARMS,seeds=SEEDS,root=ROOT):
    for kind in arms:
        rows = [json.loads((root/f'{kind}-{s}'/'eval.json').read_text()) for s in seeds]
        def rates(p,key='correct'):
            return np.array([100*r[p][key]/r[p]['n'] for r in rows])
        print(kind,rows[0]['params'],round(np.mean([r['seconds'] for r in rows]),2),
              round(np.median([r['ms'] for r in rows]),3),
              np.round([rates(p).mean() for p in ('FF','FH','HF','HH')],2),
              np.round(rates('HH'),2),flush=True)
        if 'route' in rows[0]:
            print('match',np.mean([r['route']['held']['matches'] for r in rows],0),
                  'swap uniform hard', np.round([rates('HH',k).mean() for k in ('swap','uniform','hard')],2))


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--score' in sys.argv:
        for seed in SEEDS:
            for kind in ARMS:
                evaluate(kind,seed)
    report()

