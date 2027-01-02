"""Data audit only. Exclude all sign, input permutation and inversion variants."""
from itertools import permutations
import numpy as np
from meta_data import X,unique
from meta_shift import fingerprints,augmented
from meta_gate import fresh

ORDER = np.array(list(permutations(range(6))))
INDEX = ((X[:,ORDER]@(1<<np.arange(6))).T[:,:,None]^np.arange(64)).transpose(0,2,1).reshape(-1,64)


def orbit(y):
    return unique(y[INDEX],True)


def proposed():
    weights = np.array([4,2,1])
    return dict(compare=(X[:,:3]@weights>X[:,3:]@weights).astype(np.int8),
                both=((X[:,:3].sum(1)>=2)&(X[:,3:].sum(1)>=2)).astype(np.int8),
                count=np.isin(X.sum(1),[0,1,4,5]).astype(np.int8))


def screen(bank):
    previous,new = fresh(bank)
    tables = {**previous,**new,**{k:y[None] for k,y in proposed().items()}}
    known = fingerprints(bank)
    result = {}
    for k,y in tables.items():
        if k not in ('familiar','random5','noise'):
            worlds = orbit(y[0])
            assert fingerprints(y)<=fingerprints(worlds)
            result[k] = (len(worlds),len(fingerprints(worlds)&known))
    return result


if __name__=='__main__':
    print(screen(augmented()))

