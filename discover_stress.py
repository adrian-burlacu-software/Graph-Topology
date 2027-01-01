"""New worlds with unrestricted random shared functions and incomplete answers."""
import json
from itertools import permutations
import numpy as np
from discover import BITS,CODE
from discover_eval import ROOT,world
from discover_sparse import recover
from discover_rules import infer_rules,predict
from discover_transfer import score_predictions


def generated(seed):
    rng = np.random.default_rng(seed)
    # Three arbitrary functions. Outputs sampled independently with replacement.
    functions = rng.integers(8,size=(3,8))
    vocab = rng.permutation(9).reshape(3,3)
    split = rng.permutation(3)
    train,test = {},{}
    for a,b,c in permutations(range(3)):
        for k,f in enumerate(functions):
            key = tuple(np.eye(9,dtype=int)[vocab[np.arange(3),[a,b,k]]].sum(0))
            # Generate by assigning local truth table bits into physical columns.
            initial = BITS[:,[a,b,c]]@CODE
            out = np.empty_like(BITS)
            out[:,[a,b,c]] = BITS[f[initial]]
            (test if k==split[(a+b)%3] else train)[key] = out@CODE
    cues,maps = np.array(list(train)),np.array(list(train.values()))
    first,second,init = np.indices((12,12,8)).reshape(3,-1)
    x = np.zeros((len(init),3,12),dtype=int)
    x[:,0,:3] = BITS[init]
    x[:,1,3:],x[:,2,3:] = cues[first],cues[second]
    return (x,BITS[maps[second,maps[first,init]]],train),test


def experiment(seed,kind):
    if kind=='generated':
        (x,y,seen),held = generated(seed)
    else:
        (x,y,seen),(_,_,held) = world(seed,np.random.default_rng(seed+300).permutation(3),kind)
    order = np.random.default_rng(seed+500).permutation(len(x))
    rows = []
    for n in (288,384,576,768,960,1152):
        idx = order[:n]
        row = dict(seed=seed,n=n)
        rows.append(row)
        try:
            cues,maps = recover(x[idx],y[idx])
        except ValueError as exc:
            row.update(reason=str(exc))
            continue
        row['seen'] = int(sum(np.array_equal(m,seen[tuple(c)]) for c,m in zip(cues,maps)))
        fits = infer_rules(cues,maps)
        row.update(fits=len(fits),**score_predictions(held,{c:predict(fits,np.array(c)) for c in held}))
    return rows


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for kind in ('original','mixed','generated'):
        file = ROOT/f'{kind}_sparse.json'
        if not file.exists():
            rows = [r for s in range(15001,15031) for r in experiment(s,kind)]
            file.write_text(json.dumps(rows,indent=2))
        rows = json.loads(file.read_text())
        for n in (288,384,576,768,960,1152):
            a = [r for r in rows if r['n']==n]
            print(kind,n,sum('seen' in r for r in a),sum(r.get('seen')==12 for r in a),
                  sum(r.get('pairs')==288 for r in a),
                  sum(r.get('coverage',0)-r.get('exact',0) for r in a),flush=True)

