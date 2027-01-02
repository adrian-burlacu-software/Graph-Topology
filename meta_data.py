"""Only the sampler sees complete tables. No decoding rules enter model inputs."""
from itertools import combinations, permutations
import numpy as np

X = ((np.arange(64)[:,None]>>np.arange(6))&1).astype(np.int8)


def influence(y):
    return np.stack([(y!=y[:,np.arange(64)^(1<<j)]).any(1) for j in range(6)],1)


def unique(y,complements=False):
    key = y^y[:,:1] if complements else y
    return y[np.sort(np.unique(np.packbits(key,axis=1),axis=0,return_index=True)[1])]


def random_bank(k,n,seed):
    rng = np.random.default_rng(seed)
    choices = np.array(list(combinations(range(6),k)))
    ids = (X[:,choices]@(1<<np.arange(k))).T
    out = np.empty((0,64),dtype=np.int8)
    while len(out)<n:
        m = n-len(out)+max(100,n//6)
        tables = rng.integers(2,size=(m,2**k),dtype=np.int8)
        index = ids[rng.integers(len(ids),size=m)]
        y = np.take_along_axis(tables,index,axis=1)
        good = influence(y).sum(1)==k
        if k==4:
            # Exclude every parity orientation.
            good &= np.stack([(y!=y[:,np.arange(64)^(1<<j)]).all(1)
                                for j in range(6)],1).sum(1)!=4
        out = unique(np.concatenate([out,y[good]]),True)
    return out[:n]


def banks():
    y = random_bank(4,32768+128,81137)
    return y[:32768],y[32768:]


def signed(k,majority=False):
    out = []
    for cols in combinations(range(6),k):
        if majority:
            for signs in X[:1<<k,:k]:
                out.append(((X[:,cols]^signs).sum(1)>k//2).astype(np.int8))
        else:
            p = X[:,cols].sum(1).astype(np.int8)%2
            out.extend([p,1-p])
    return np.array(out)


def mux():
    out = []
    for i,j in combinations(range(6),2):
        select = X[:,i]+2*X[:,j]
        for order in permutations(sorted(set(range(6))-{i,j})):
            values = X[:,order][np.arange(64),select]
            for signs in X[:16,:4]:
                out.append(values^signs[select])
    return unique(np.array(out))


def families():
    rng = np.random.default_rng(81477)
    return dict(familiar=banks()[1],parity4=signed(4),majority=signed(5,True),
                parity5=signed(5),mux=mux()[rng.permutation(5760)[:128]],
                random5=random_bank(5,128,81479),noise=rng.integers(2,size=(128,64),dtype=np.int8))


if __name__=='__main__':
    train,_ = banks()
    print('training',len(train))
    for name,y in families().items():
        print(name,len(y),np.unique(influence(y).sum(1)))

