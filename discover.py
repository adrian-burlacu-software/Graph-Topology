"""Recover arbitrary command maps from final outputs of ordered command pairs."""
from itertools import permutations, product
import numpy as np

BITS = np.array(list(product(range(2),repeat=3)))
CODE = np.array([4,2,1])
LABELS = np.array(list(permutations(range(8))),dtype=np.int16)


def identify(x,y):
    # All command names and state labels are inferred from observed raw columns.
    x,y = np.asarray(x),np.asarray(y)
    cues,idx = np.unique(x[:,1:,3:].reshape(-1,9),axis=0,return_inverse=True)
    first,second = idx.reshape(-1,2).T
    start = x[:,0,:3].astype(int)@CODE
    observed = np.full((len(cues),8,len(cues)),-1,dtype=int)
    observed[first,start,second] = y.astype(int)@CODE
    if np.any(observed<0) or not np.array_equal(observed[first,start,second],y@CODE):
        raise ValueError('Need consistent complete ordered pairs')
    # Two prefixes that differ on some suffix cannot be the same state.
    signatures,groups = np.unique(observed.reshape(-1,len(cues)),axis=0,return_inverse=True)
    if len(signatures)!=8:
        raise ValueError(f'Found {len(signatures)} distinguishable prefixes')
    groups = groups.reshape(len(cues),8)
    # A labeling L determines f_c(s) = L[group(c,s)]. Require
    # f_c(L[g]) = signatures[g,c] for every command and prefix group.
    candidates = LABELS
    for cmd in range(len(cues)):
        for group in range(8):
            keep = candidates[np.arange(len(candidates)),groups[cmd,candidates[:,group]]]
            candidates = candidates[keep==signatures[group,cmd]]
    if not len(candidates):
        raise ValueError('No common command maps')
    return cues,candidates[:,groups],signatures,groups


def majority(signatures,groups):
    return ((BITS[signatures].mean(1)>.5).astype(int)@CODE)[groups]


def dependencies(maps):
    # Exact Boolean dependence graph via all single-bit interventions.
    out = BITS[maps]
    changed = (out!=BITS).any(-2)
    influence = np.stack([(out!=BITS[maps[...,np.arange(8)^mask]]).any(-2)
                          for mask in CODE],axis=-1)
    return changed,influence

