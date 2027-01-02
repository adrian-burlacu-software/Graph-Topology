"""Intervention on demonstration correlation. No changes to network inputs."""
import sys
import zlib
from pathlib import Path
import numpy as np
import torch
from meta_data import X,banks,families,unique,influence
from meta_train import SEEDS,train,ROOT as BASE
from meta_eval import episodes,evaluate,report

ROOT = Path('meta_shift')
ARMS = ('expert','pooled','transformer')
NEW = ('middle','adjacent','pairs')


def confirm():
    # Build full sets under input sign changes and output inversion.
    z = (X[:,None,:]^X[None,:,:])
    middle = z.sum(-1)==3
    adjacent = (z & np.roll(z,1,axis=-1)).any(-1)
    pairs = (z.reshape(64,64,3,2).all(-1).sum(-1)%2)==1
    return {k:unique(np.vstack([v,~v]).astype(np.int8)) for k,v in zip(NEW,(middle,adjacent,pairs))}


def fingerprints(y):
    return set(np.packbits(y^y[:,:1],axis=1).view('V8').ravel().tolist())


def augmented(neutral=False):
    base = banks()[0]
    excluded = set.union(*(fingerprints(y) for y in {**families(),**confirm()}.values()))
    rng = np.random.default_rng(81552)
    edges = np.arange(64)[:,None]^(1<<np.arange(6))
    parts = [base[:16384]]
    for direction in (1,-1):
        # Random outcomes, resampled toward agreement or disagreement with neighbors.
        y = rng.integers(2,size=(20000,64),dtype=np.int8)*2-1
        order = rng.permutation(64)
        for j in ([] if neutral else order):
            vote = y[:,edges[j]].sum(1)*direction
            y[:,j] = np.where(vote==0,y[:,j],np.sign(vote))
        y = ((y+1)//2).astype(np.int8)
        y = unique(y[influence(y).sum(1)==6],True)
        keep = [k not in excluded for k in np.packbits(y^y[:,:1],axis=1).view('V8').ravel().tolist()]
        assert sum(keep)>=8192
        parts.append(y[keep][:8192])
    bank = np.vstack(parts)
    assert len(fingerprints(bank))==32768
    assert not fingerprints(bank)&excluded
    return bank[rng.permutation(len(bank))]


def agreement(y):
    return round(float(np.mean([np.mean(y==y[:,np.arange(64)^(1<<j)]) for j in range(6)])),4)


def tests():
    return {name:episodes(y,31001+i) for i,(name,y) in enumerate({**families(),**confirm()}.items())}


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv:
        bank = augmented()
        print(zlib.crc32(bank.tobytes()),agreement(bank),flush=True)
        for s in SEEDS:
            for k in ARMS:
                train(k,s,bank,ROOT)
    if '--score' in sys.argv:
        e = tests()
        for s in SEEDS:
            for k in ARMS:
                evaluate(k,s,e,ROOT)
                # Reuse frozen base weights, store additional scores separately.
                evaluate(k,s,e,BASE,filename='shift.json')
    if '--show' in sys.argv:
        report(BASE,ARMS,SEEDS,NEW,filename='shift.json')
        report(ROOT,ARMS,SEEDS,NEW)


