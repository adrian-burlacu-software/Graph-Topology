"""Distill a two-slot rule from the canonical frozen model's own answers."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from skip import alphabet
from timing import Engine, DEVICE
from vote_refresh import ballots, plurality, audit

ROOT = Path('local_runs')
MODES = ('plain','rand3','nine','ramp','learn3')


def extract(table):
    values, ops = alphabet(table.device)
    v = values.repeat_interleave(18,0)
    src,dst,k = ops.repeat(64,1).T
    i = torch.arange(len(v),device=table.device)
    group = (v[i,src]*4 + v[i,dst])*3 + k-4
    predicted = values[table]
    pair = predicted[i,src]*4 + predicted[i,dst]
    by_context = pair[group.argsort(stable=True)].view(48,24)
    return plurality(by_context.T), by_context[:,0]


def roll(rule, width, n, depth, seed):
    rng = np.random.default_rng(seed)
    pred = rng.integers(4,size=(n,width))
    truth = pred.copy()
    rows = np.arange(n)
    out = {}
    for step in range(1,depth+1):
        a = rng.integers(width,size=n)
        b = rng.integers(width-1,size=n)
        b += b>=a
        op = rng.integers(3,size=n)
        pair = rule[(pred[rows,a]*4 + pred[rows,b])*3 + op]
        pred[rows,a],pred[rows,b] = pair//4,pair%4
        truth[rows,b] ^= np.where(truth[rows,a] & np.where(op==1,2,1),np.where(op==0,1,2),0)
        if step in (128,depth):
            out[str(step)] = int((pred==truth).all(1).sum())
    return out


def evaluate(mode,seed,file):
    e = Engine(seed,mode=mode)
    votes = ballots(e,DEVICE)
    base = votes[0,0]
    named = plurality(votes[:,0])
    pooled, single = extract(base)
    # From here on use the interpreter only to evaluate.
    truth = audit(DEVICE)
    target = extract(truth)[0]
    row = dict(canonical=int((base!=truth).sum()),rename=int((named!=truth).sum()),
               order=int((plurality(votes[0])!=truth).sum()))
    for name,rule in [('single',single),('pooled',pooled)]:
        row[name] = dict(errors=int((rule!=target).sum()),rule=rule.tolist())
        for width in (3,32):
            row[name][str(width)] = roll(rule.cpu().numpy(),width,512,1024,996000+width)
    file.write_text(json.dumps(row,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True)
    for mode in MODES:
        rows = []
        for seed in range(601,606):
            file = ROOT/f'{mode}-{seed}.json'
            if '--score' in sys.argv and not file.exists():
                evaluate(mode,seed,file)
            rows.append(json.loads(file.read_text()))
        print(mode,[[r[k] for r in rows] for k in ('canonical','order','rename')],flush=True)
        for k in ('single','pooled'):
            print(k,[r[k]['errors'] for r in rows],[r[k]['32']['1024'] for r in rows],flush=True)

