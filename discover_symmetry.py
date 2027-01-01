"""Learn paired state/symbol permutations without a register layout."""
import numpy as np
from discover import LABELS


def learn(cues,maps,partial=False):
    # A state permutation induces a new function s f s^-1.
    # Encode length-eight rows as integers for exact vectorized comparisons.
    keys = 8**np.arange(8,dtype=np.int64)
    code = maps@keys
    order = np.argsort(code)
    if len(set(code))!=len(code):
        return []
    inverse = LABELS.argsort(1)
    weights = keys[LABELS]
    # sum_j s[f[j]] * 8**s[j] directly encodes the conjugated map
    mapped = np.empty((len(LABELS),len(code)),dtype=np.int16)
    for j,f in enumerate(maps):
        values = (LABELS[:,f]*weights).sum(1)
        matched = order[np.searchsorted(code[order],values).clip(max=len(code)-1)]
        mapped[:,j] = np.where(code[matched]==values,matched,-1)
    support = (mapped>=0).sum(1)
    rules = []
    for i in np.flatnonzero((2*support>=len(code))&(support<len(code))):
        matched = mapped[i]>=0
        left = cues[matched]
        right = cues[mapped[i,matched]]
        # Each symbol has a binary incidence column over all matched commands.
        eq = (left.T[:,None,:]==right.T[None,:,:]).all(-1)
        eligible = np.ones(len(cues),dtype=bool)
        if partial:
            # Restrict the proposed symmetry to symbols with direct support.
            eligible = ~cues[:,~left.any(0)].any(1)
            eq &= left.any(0)[:,None] & right.any(0)[None,:]
            if not np.array_equal(eq.sum(0),right.any(0)) or not np.array_equal(eq.sum(1),left.any(0)):
                continue
        elif not (eq.sum(0)==1).all() or not (eq.sum(1)==1).all():
            continue
        moved = cues @ eq.astype(int)
        known = (moved[:,None,:]==cues[None,:,:]).all(2).any(1)
        if not np.array_equal(known[eligible],matched[eligible]):
            continue
        transfer = LABELS[i,maps[:,inverse[i]]]
        rules.append((int(support[i]),{tuple(c):f for c,f in zip(moved[eligible],transfer[eligible])}))
    return rules


def predict(rules,c):
    candidates = [(s,tuple(d[c])) for s,d in rules if c in d]
    if not candidates:
        return None
    best = max(s for s,_ in candidates)
    choices = {v for s,v in candidates if s==best}
    return np.array(choices.pop()) if len(choices)==1 else None


