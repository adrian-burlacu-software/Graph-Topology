"""Paired curriculum. The generator alone knows which examples compete."""
import numpy as np
import torch
from context_train import conditional,unique,train,frozen,Learned
from context_selector import run
from context_eval import evaluate,suite

SEEDS = (2901,2902,2903)
ARMS = ('rival','neighbor','uniform')


def bank():
    y,p,_ = conditional(97000,32768,'local')
    assert len(unique(y,True))==len(y)
    return y,p


def sample(p,k,seed,n,steps):
    rng = np.random.default_rng(seed+300)
    size = n*steps
    w = rng.integers(len(p),size=size)
    q = rng.integers(64,size=size)
    rows = np.arange(size)
    partner = p[w,q]
    changes = p^np.arange(64)
    rival = partner^changes.min(1)[w]^changes.max(1)[w]
    scores = rng.random((size,6))
    scores[(1<<np.arange(6))==(q^partner)[:,None]] = -1
    other = q^(1<<scores.argmax(1))
    ranks = rng.random((size,64),dtype=np.float32)
    ranks[rows,q] = 2
    if k!='uniform':
        ranks[rows,partner] -= 1
        ranks[rows,rival if k=='rival' else other] -= 1
    ids = rng.permuted(ranks.argsort(1)[:,:32],axis=1)
    return w.reshape(steps,n),np.column_stack([ids,q]).reshape(steps,n,33)


def model(k):
    return Learned()


def load(k,s):
    return frozen(k,s,model)


if __name__=='__main__':
    torch.set_num_threads(2)
    y,p = bank()
    for s in SEEDS:
        for k in ARMS:
            train(k,s,y,builder=model,sampler=lambda *args:sample(p,k,*args))
    run(ARMS,SEEDS,load,98000)
    tests = suite(99000)
    evaluate(ARMS,SEEDS,load,tests)

