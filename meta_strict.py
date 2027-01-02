"""Stricter test using full input/output relabeling exclusion."""
import json
import sys
import numpy as np
from pathlib import Path
import torch
from meta_orbits import orbit,proposed,screen
from meta_shift import fingerprints,augmented
from meta_data import X,unique
from meta_gate import ROOT as PREVIOUS, ARMS,fit,score,load,SEEDS,fresh

ROOT = Path('meta_strict')


def teachers(excluded):
    rng = np.random.default_rng(51503)
    parts = []
    for fn in (np.tanh,np.sin):
        w = rng.normal(size=(8192,6,12))
        h = fn((X*2.-1)@w + rng.normal(size=(8192,1,12)))
        out = h@rng.normal(size=(8192,12,1))
        y = unique((out[:,:,0]>0).astype(np.int8),True)
        rows = [k not in excluded for k in np.packbits(y^y[:,:1],axis=1).view('V8').ravel().tolist()]
        kept = y[rows][:4096]
        assert len(kept)==4096
        excluded |= fingerprints(kept)
        parts.append(kept)
    return np.vstack(parts)


def clean():
    bank = augmented()
    audit = screen(bank)
    rng = np.random.default_rng(51677)
    old,new = fresh(bank)
    excluded = fingerprints(bank)
    for k,y in {**old,**new}.items():
        excluded |= fingerprints(orbit(y[0]) if k in audit else y)
    tests = {}
    for key,v in proposed().items():
        group = orbit(v)
        assert not fingerprints(group)&excluded
        excluded |= fingerprints(group)
        chosen = group[rng.permutation(len(group))[:128]]
        tests[key] = np.concatenate([chosen,1-chosen])
    train = teachers(excluded)
    for key,v in proposed().items():
        assert not fingerprints(train)&fingerprints(orbit(v))
    return train,tests,audit


def summarize(root):
    rows = [json.loads((root/str(s)/'result.json').read_text()) for s in SEEDS]
    for name in rows[0]:
        print(name,np.round(np.mean([r[name]['weights'] for r in rows],0),2),
              np.round([np.mean([r[name]['scores'][k] for r in rows])*100/32
                        for k in rows[0][name]['scores']],2))
    for k in rows[0]['compare']['scores']:
        print(k,np.round([np.mean([np.mean(r[n]['scores'][k]) for n in r])*100/32 for r in rows],2))


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv:
        train,tests,audit = clean()
        for s in SEEDS:
            folder = ROOT/str(s)
            if not (folder/'model.pt').exists():
                fit([load(k,s) for k in ARMS],s,train,folder)
        (ROOT/'audit.json').write_text(json.dumps(audit,indent=2))
        for s in SEEDS:
            models = [load(k,s) for k in ARMS]
            for root in (ROOT,ROOT/'previous'):
                folder = root/str(s)
                if root!=ROOT:
                    folder.mkdir(parents=True,exist_ok=True)
                    if not (folder/'model.pt').exists():
                        torch.save(torch.load(PREVIOUS/str(s)/'model.pt',weights_only=True),folder/'model.pt')
                if not (folder/'result.json').exists():
                    score(models,folder,tests)
    for root in (ROOT,ROOT/'previous'):
        print(root)
        summarize(root)

