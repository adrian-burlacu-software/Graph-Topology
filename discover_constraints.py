"""Eliminate impossible deterministic transitions by composing raw answer tables."""
import numpy as np


def constrain(t):
    # t[a,b,s] is the observed final answer, with integer state IDs.
    m,_,n = t.shape
    ids = np.arange(m*n*n).reshape(m,n,n)
    # P_a[s,i] = P_c[t[a,b,s],j] when i is the sole preimage of j under t[b,c].
    counts = np.eye(n,dtype=int)[t].sum(2)
    a,s,b,c,i = np.indices((m,n,m,m,n),dtype=np.int32).reshape(5,-1)
    j = t[b,c,i]
    src = ids[a,s,i]
    dst = ids[c,t[a,b,s],j]
    single = counts[b,c,j]==1
    u,v = src[single],dst[single]
    labels = np.arange(ids.size)
    while True:
        old = labels.copy()
        np.minimum.at(labels,u,old[v])
        np.minimum.at(labels,v,old[u])
        labels = labels[labels]
        if np.array_equal(old,labels):
            break
    # Within one categorical row, two forced-equal indicators must both be zero.
    rows = labels[ids]
    same = (rows[...,None]==rows[:,:,None,:]).sum(-1)>1
    blocked = np.zeros(len(labels),dtype=bool)
    blocked[rows[same]] = True
    # A missing preimage on the left forces a zero on the right.
    j = i
    missing = counts[b,c,j]==0
    blocked[labels[ids[c,t[a,b,s],j][missing]]] = True
    # If exactly one remaining indicator in a row is possible it must be true.
    while True:
        allowed = ~blocked[rows]
        if not allowed.any(-1).all():
            raise ValueError('Inconsistent observations')
        forced = allowed.sum(-1)==1
        true = np.zeros_like(blocked)
        true[rows[allowed & forced[...,None]]] = True
        selected = true[rows]
        prev = blocked.copy()
        blocked[rows[selected.any(-1)[...,None]&~selected]] = True
        if np.array_equal(prev,blocked):
            break
    return allowed

