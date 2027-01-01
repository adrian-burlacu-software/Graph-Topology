"""Three-register delayed recall. No query-dependent event generation."""
import numpy as np
import torch
from task import TABLE


def streams(rng, n, depth, split='seen', stale=2):
    if split not in ('seen','new','uniform') or depth < (2 if split=='new' else 0):
        raise ValueError('invalid split or depth')
    value = rng.integers(4,size=(n,3))
    codes = [value+4]
    boundary = rng.integers(max(1,depth-1),size=(n,3))
    for step in range(depth):
        if step == 0 or split == 'uniform':
            op = rng.integers(4,size=(n,3))
        else:
            delta = rng.choice([0,2,3],size=(n,3))
            if split == 'new':
                delta[boundary==step-1] = 1
            op = (op+delta)%4
        value = TABLE[op,value]
        codes.append(op)

    # Uniformly interleave three ordered streams. Additional writes go
    # before the last SET of their own register, at random global times.
    per = depth+1
    length = 3*per + stale
    keys = np.broadcast_to(np.arange(3)[None,:,None],(n,3,per)).reshape(n,-1)
    keys = np.concatenate([keys,rng.integers(3,size=(n,stale))],axis=1)
    keys = np.take_along_axis(keys,rng.random(keys.shape).argsort(1),axis=1)
    # Reverse rank 1 is the last event for an address.
    rank = sum((keys==k)*np.cumsum((keys==k)[:,::-1],axis=1)[:,::-1] for k in range(3))
    opcode = np.stack(codes,axis=-1)[np.arange(n)[:,None],keys,(per-rank).clip(min=0)]
    opcode = np.where(rank>per,4+rng.integers(4,size=keys.shape),opcode)
    x = np.zeros((n,length+1,3),dtype=np.int64)
    x[:,:-1,1] = keys
    x[:,:-1,2] = opcode
    x[:,-1,0] = 1
    x[:,-1,1] = rng.integers(3,size=n)
    return torch.from_numpy(x),torch.from_numpy(value).long()


def training_batch(rng,n,i):
    depth = i % (1+min(4,i//250))
    x,values = streams(rng,n,depth,stale=i%5 if i<1000 else (i//5)%5)
    return x,values[torch.arange(n),x[:,-1,1]]

