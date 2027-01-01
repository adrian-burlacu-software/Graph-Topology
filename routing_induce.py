"""Infer sparse symbol roles from familiar final answers only."""
from pathlib import Path
import sys
import torch
from routing import cases, Controller, SEEDS, train
from routing_prefix import consensus
from routing_eval import evaluate, report

ROOT = Path('induced_runs')
ARMS = ('expert','shared')


def infer(x,y):
    # No references to the interpreter, its vocabulary, or command IDs.
    last = consensus(x,y).long()
    before = x[:,0,:3].long()
    cue,cmd = x[:,1,3:].unique(dim=0,return_inverse=True)
    records = []
    for i in range(len(cue)):
        a,b = before[cmd==i],last[cmd==i]
        changed = (a!=b).any(0).nonzero().flatten()
        if len(changed)!=1:
            raise ValueError('Ambiguous changed register')
        dest = int(changed[0])
        candidates = []
        for source in range(3):
            if source==dest:
                continue
            keys = 2*a[:,source]+a[:,dest]
            groups = [b[keys==k,dest].unique() for k in range(4)]
            if all(len(g)==1 for g in groups):
                candidates.append((source,dest,*[int(g[0]) for g in groups]))
        if len(candidates)!=1:
            raise ValueError('Ambiguous dependency')
        records.append(candidates[0])
    return identify(cue,torch.tensor(records))


def identify(cue,records):
    functions,op = records[:,2:].unique(dim=0,return_inverse=True)
    if len(functions)!=3:
        raise ValueError('Expected three distinct local functions')
    roles = torch.column_stack((records[:,:2],op))
    weights = torch.zeros(9,9)
    for symbol in range(9):
        subset = roles[cue[:,symbol].bool()]
        fixed = (subset==subset[0]).all(0).nonzero().flatten()
        if len(fixed)!=1:
            raise ValueError('Unidentified cue')
        role = int(fixed[0])
        weights[3*role+subset[0,role],symbol] = 1
    if not torch.all(weights.sum(1)==1):
        raise ValueError('Ambiguous code')
    return weights,functions


def builder(kind):
    model = Induced(kind)
    x,y,_ = cases('FF')
    weights,_ = infer(x,y)
    # Discard induced truth tables. Both cells learn from the original final labels.
    with torch.no_grad():
        model.route.weight.copy_(weights)
        model.route.bias.zero_()
    model.route.requires_grad_(False)
    return model


class Induced(Controller):
    def gates(self,cues,labels):
        return self.route(cues).unflatten(-1,(3,3))


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--train' in sys.argv:
        for seed in SEEDS:
            for kind in ARMS:
                train(kind,seed,ROOT,builder)
                evaluate(kind,seed,ROOT,builder)
                print(seed,kind,flush=True)
    report(ARMS,SEEDS,ROOT)


