"""Conservative partial-grid identification with distinguishable prefix anchors."""
import numpy as np
from discover import CODE,LABELS


def anchors(obs):
    # A clique of eight conflicting partial rows assigns eight distinct states.
    a,b = obs[:,None,:],obs[None,:,:]
    conflict = ((a>=0)&(b>=0)&(a!=b)).any(2)
    pool = np.arange(len(obs))
    chosen = []
    coverage = (obs>=0).sum(1)
    while len(pool):
        degree = conflict[np.ix_(pool,pool)].sum(1)
        j = pool[np.argmax(degree*(obs.shape[1]+1)+coverage[pool])]
        chosen.append(j)
        pool = pool[conflict[j,pool]]
    if len(chosen)!=8:
        raise ValueError('No eight anchors found')
    sig = obs[chosen].copy()
    while True:
        u,v = obs[:,None,:],sig[None,:,:]
        allowed = ~((u>=0)&(v>=0)&(u!=v)).any(2)
        if not allowed.any(1).all():
            raise ValueError('Inconsistent signatures')
        groups = np.where(allowed.sum(1)==1,allowed.argmax(1),-1)
        merged = sig.copy()
        for g in range(8):
            merged[g] = obs[groups==g].max(0)
        if np.array_equal(merged,sig):
            return sig,groups
        sig = merged


def recover(x,y):
    cues,idx = np.unique(x[:,1:,3:].reshape(-1,x.shape[-1]-3),axis=0,return_inverse=True)
    first,second = idx.reshape(-1,2).T
    start = x[:,0,:3].astype(int)@CODE
    end = y.astype(int)@CODE
    obs = np.full((len(cues),8,len(cues)),-1,dtype=int)
    obs[first,start,second] = end
    sig,groups = anchors(obs.reshape(-1,len(cues)))
    groups = groups.reshape(len(cues),8)
    candidates = LABELS
    for g,c in zip(*np.where(sig>=0)):
        inferred = groups[c,candidates[:,g]]
        answer = candidates[np.arange(len(candidates)),inferred]
        candidates = candidates[(inferred<0)|(answer==sig[g,c])]
    if len(candidates)>256:
        raise ValueError('Too many labelings')
    solutions = []
    for labels in candidates:
        maps = np.where(groups>=0,labels[groups],-1)
        maps[:,labels] = np.maximum(maps[:,labels],sig.T)
        if (maps<0).any():
            raise ValueError('Missing transitions')
        if np.array_equal(maps[second,maps[first,start]],end):
            solutions.append(maps)
    if len(solutions)!=1:
        raise ValueError('Ambiguous or inconsistent labeling')
    return cues,solutions[0]


