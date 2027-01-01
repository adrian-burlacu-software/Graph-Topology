"""Induce reusable full-state transformations and their orientations."""
from itertools import permutations, product
import numpy as np
from discover import BITS,CODE

P = np.array(list(permutations(range(3))))
Q = np.stack([BITS[:,p]@CODE for p in P])
INV = Q.argsort(1)


def variants(m):
    # Q converts observed to local coordinates. Conjugate the full map.
    return Q[np.arange(len(Q))[:,None],m[INV]]


def expand(template,j):
    return INV[j,template[Q[j]]]


def implicants(cues,labels):
    # Facts shared by all observations containing this symbol.
    return [frozenset(labels[rows].tolist()) for rows in cues.T.astype(bool)]


def infer_rules(cues,maps,align=True):
    transforms = [variants(m) for m in maps]
    keys = [min(map(tuple,v)) for v in transforms]
    templates,family = np.unique(keys,axis=0,return_inverse=True)
    family = family.reshape(-1)
    support = implicants(cues,family)
    forced = np.array([next(iter(v)) if len(v)==1 else -1 for v in support])
    # Require coverage by at least one pure symbol for every observed command.
    if not ((forced==family[:,None]) & (cues>0)).any(1).all():
        return []
    choices = []
    for t in templates:
        choices.append(np.unique(variants(t),axis=0) if align and len(choices) else [t])
    # A global permutation is arbitrary. Fix the first template's coordinates.
    fits = []
    for ts in product(*choices):
        options = [np.flatnonzero((v==ts[f]).all(1)) for v,f in zip(transforms,family)]
        # Keep every observationally possible orientation, including symmetries.
        facts = np.ones((cues.shape[1],3,3),dtype=bool)
        for row,possible in zip(cues,options):
            mask = np.eye(3,dtype=bool)[P[possible]].any(0)
            facts[row.astype(bool)] &= mask
        # A fact is retained only if it fixes a local coordinate uniquely.
        fixed = facts.sum(2)==1
        allowed = np.stack([((~fixed)|facts[:,np.arange(3),p]).all(1) for p in P],1)
        valid = (cues @ (~allowed).astype(int))==0
        # All eligible orientations must produce the observed map.
        if not valid.any(1).all():
            continue
        if not all(set(np.flatnonzero(ok)).issubset(poss) for ok,poss in zip(valid,options)):
            continue
        fits.append((np.stack(ts),forced,allowed))
    return fits


def predict(fits,cue):
    predictions = set()
    for ts,forced,allowed in fits:
        labels = set(forced[cue.astype(bool)])-{-1}
        if len(labels)!=1:
            return None
        f = labels.pop()
        for j in np.flatnonzero(allowed[cue.astype(bool)].all(0)):
            predictions.add(tuple(expand(ts[f],j)))
    return np.array(predictions.pop()) if len(predictions)==1 else None

