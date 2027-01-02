"""Only the training convention varies. Train three-bit changes, test two."""
import numpy as np
import torch
from context_counts import Masked,train,sample,frozen,DEVICE
from context_stress import stress,run_tests,unique

SEEDS = (3101,3102,3103)
ARMS = ('independent','universal')


def banks(seed=110000,n=32768,width=3):
    rng = np.random.default_rng(seed)
    ids = np.arange(64)
    order = rng.random((n,6)).argsort(1)
    mask = (1<<order[:,:width]).sum(1)[:,None]
    p = ids^mask
    raw = rng.integers(2,size=p.shape,dtype=np.int8)
    base = np.take_along_axis(raw,np.minimum(ids,p),1)
    lookup = rng.integers(2,size=p.shape,dtype=np.int8)
    signs = np.take_along_axis(lookup,ids&~mask,1)
    shared = base^((ids>p)*signs[:,:1])
    local = base^((ids>p)*signs)
    # Rare all-equal sign draws are intentionally retained in both arms.
    return dict(independent=local,universal=shared)


def build(k):
    return Masked('vary')


def load(k,s):
    return frozen(k,s,build)


if __name__=='__main__':
    torch.set_num_threads(2)
    tables = banks()
    info = stress(111000,2048)
    for y in tables.values():
        all_y = np.vstack([y]+[v for pair in info[-1].values() for v in pair])
        assert len(unique(all_y,True))==len(all_y)
    for s in SEEDS:
        for k in ARMS:
            train(k,s,tables[k],builder=build,sampler=sample)
    run_tests(info,ARMS,SEEDS,load)

