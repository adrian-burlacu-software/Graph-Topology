"""Induce pseudo-targets by pooling training answers under shared prefixes."""
from pathlib import Path
import sys
import torch
from routing import SEEDS, train
from routing_eval import evaluate, report

ROOT = Path('prefix_runs')
ARMS = ('expert','shared','gru','transformer')


def consensus(x,y):
    _,idx = x[:,:2].flatten(1).unique(dim=0,return_inverse=True)
    total = torch.bincount(idx)
    votes = y.new_zeros(len(total),3).index_add_(0,idx,y)
    return (2*votes[idx]>total[idx,None]).float()


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--train' in sys.argv:
        for s in SEEDS:
            for k in ARMS:
                train(k,s,ROOT,prefix=consensus)
                evaluate(k,s,ROOT)
                print(s,k,flush=True)
    report(ARMS,SEEDS,ROOT)

