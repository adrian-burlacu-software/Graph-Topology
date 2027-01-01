"""Programs with directed, conditional updates. Only labels use the interpreter."""
from itertools import permutations, product
import numpy as np
import torch

PERMS = np.array(list(permutations(range(3))),dtype=np.int64)
HIDDEN = ((4,6),(6,5))
FAMILIAR = tuple(p for p in product((4,5,6),repeat=2) if p not in HIDDEN)
NEXT = np.array([[4,5,4,5,4,5],[4,5,6,4,5,6],[4,6,4,6,4,6]])


def program(initial, order, roles, ops, query):
    """Fields are source, destination and action. Roles cycle B -> A -> C -> B."""
    n,d = ops.shape
    rows = np.arange(n)
    x = np.zeros((n,d+4,3),dtype=np.int64)
    x[:,:3,1] = order
    x[:,:3,2] = np.take_along_axis(initial,order,axis=1)
    values = initial.copy()
    for i,op in enumerate(ops.T):
        src,dst = roles[:,i%3],roles[:,(i+1)%3]
        x[:,i+3] = np.stack([src,dst,op],axis=1)
        flag = (values[rows,src] >> (op==5).astype(np.int64)) & 1
        values[rows,dst] ^= flag << (op!=4).astype(np.int64)
    x[:,-1,1] = query
    x[:,-1,2] = 7
    return torch.from_numpy(x),torch.from_numpy(values).long()


def sample(rng,n,depth,uniform=False):
    initial = rng.integers(4,size=(n,3))
    order = PERMS[rng.integers(6,size=n)]
    roles = PERMS[rng.integers(6,size=n)]
    ops = rng.integers(4,7,size=(n,depth))
    if not uniform:
        for i in range(1,depth):
            ops[:,i] = NEXT[ops[:,i-1]-4,rng.integers(6,size=n)]
    return program(initial,order,roles,ops,rng.integers(3,size=n))


def training_batch(rng,n,i):
    depth = i % (1+min(4,i//500))
    x,y = sample(rng,n,depth)
    return x,y[torch.arange(n),x[:,-1,1]]


def exhaustive(pairs):
    values,order,roles,ops = zip(*product(product(range(4),repeat=3),PERMS,PERMS,pairs))
    return program(np.array(values),np.array(order),np.array(roles),np.array(ops),0)

