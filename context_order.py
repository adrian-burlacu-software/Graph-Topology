"""Only reorder complete training batches. No model inputs identify the stage."""
import numpy as np
import torch
from context_exception import banks,train,build,load,sample,stress,run_tests,unique
from context_one import make,run

ARMS = ('ordered','shuffled')
SEEDS = (3201,3202,3203)


def tables():
    return np.vstack([banks(113000+i,n,width)['independent']
                      for i,(width,n) in enumerate(((5,10923),(4,10923),(3,10922)))])


def stream(k,s,n,steps):
    assert steps%3==0
    w,idx = sample(s,n,steps)
    rng = np.random.default_rng(s+600)
    for part,ids in zip(np.split(w,3),np.array_split(np.arange(32768),3)):
        part[:] = rng.choice(ids,size=part.shape)
    if k=='shuffled':
        perm = rng.permutation(steps)
        return w[perm],idx[perm]
    return w,idx


if __name__=='__main__':
    torch.set_num_threads(2)
    y = tables()
    info = stress(114000,2048)
    all_y = np.vstack([y]+[v for pair in info[-1].values() for v in pair])
    assert len(unique(all_y,True))==len(all_y)
    for s in SEEDS:
        for k in ARMS:
            train(k,s,y,builder=build,sampler=lambda *args:stream(k,*args))
    run(make(115000),ARMS,SEEDS,load)
    run_tests(info,ARMS,SEEDS,load)

