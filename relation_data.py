"""Generator only. Hidden transformations never enter the neural forward pass."""
from itertools import combinations
import numpy as np
from meta_data import X,unique

MASKS = np.array([sum(1<<i for i in c) for n in range(1,7)
                  for c in combinations(range(6),n)])
SIZES = X[MASKS].sum(1)


def worlds(seed,n,sizes):
    rng = np.random.default_rng(seed)
    ids = np.arange(64)
    tables,changes,signs = [],[],[]
    while sum(map(len,tables))<n:
        m = min(2048,n+16)
        mask = rng.choice(MASKS[np.isin(SIZES,sizes)],m)
        sign = rng.integers(2,size=m,dtype=np.int8)
        pair = ids[None,:]^mask[:,None]
        raw = rng.integers(2,size=(m,64),dtype=np.int8)
        y = np.take_along_axis(raw,np.minimum(ids,pair),1)^((ids>pair)*sign[:,None])
        # Filter using the data generator only. Neither counts nor masks are inputs.
        count = np.zeros(m,dtype=int)
        for t in MASKS:
            count += ((y[:,ids^t]^y)==(y[:,t]^y[:,0])[:,None]).all(1)
        keep = count==1
        tables.append(y[keep])
        changes.append(mask[keep])
        signs.append(sign[keep])
    y = np.vstack(tables)[:n]
    return y,np.concatenate(changes)[:n],np.concatenate(signs)[:n]


def bank():
    y = worlds(61001,32900,[1,2,3])[0]
    out = unique(y,True)[:32768]
    assert len(out)==32768
    return out


def draw(seed,n,steps):
    rng = np.random.default_rng(seed+300)
    roles = rng.integers(32768,size=(steps,n))
    idx = rng.permuted(np.broadcast_to(np.arange(64,dtype=np.int16),(steps,n,64)),axis=2)
    return roles,idx[:,:,:33]

