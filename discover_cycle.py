"""No register semantics. A random cycle acts on eight atomic state IDs."""
import json
import numpy as np
from discover import BITS
from discover_eval import ROOT
from discover_partial import complete
from discover_sparse import recover
from discover_symmetry import learn,predict
from discover_transfer import score_predictions


def cycle(seed,shared=4):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(8)
    codebook = rng.permutation(12)
    bases = rng.integers(8,size=(4,8))
    # Each operator excluded in two positions, shuffled independently of the cycle.
    missing = rng.permutation(np.arange(8)%4)
    seen,held = {},{}
    for pos in range(8):
        local = np.roll(ids,pos)
        for k in range(4):
            c = tuple(np.eye(12,dtype=int)[codebook[[pos,8+k]]].sum(0))
            out = np.empty(8,dtype=int)
            out[local] = local[bases[k]]
            if k>=shared:
                out = rng.integers(8,size=8)
            (held if k==missing[pos] else seen)[c] = out
    cues,maps = np.array(list(seen)),np.array(list(seen.values()))
    first,second,init = np.indices((24,24,8)).reshape(3,-1)
    x = np.zeros((len(init),3,15),dtype=int)
    x[:,0,:3] = BITS[init]
    x[:,1,3:],x[:,2,3:] = cues[first],cues[second]
    y = BITS[maps[second,maps[first,init]]]
    idx = rng.permutation(len(x))
    return x[idx],y[idx],held


def evaluate(seed,shared):
    x,y,held = cycle(seed,shared)
    rows = []
    for n in (1152,2304,4608):
        r = dict(seed=seed,n=n,shared=shared)
        rows.append(r)
        try:
            if n<len(x):
                cues,maps = recover(x[:n],y[:n])
            else:
                cues,answers,_ = complete(x,y)
                if len(answers)!=1:
                    raise ValueError('Ambiguous')
                maps = answers[0]
        except ValueError as exc:
            r.update(reason=str(exc))
            continue
        rules = learn(cues,maps)
        preds = {c:predict(rules,c) for c in held}
        r.update(support=[s for s,_ in rules],**score_predictions(held,preds))
    return rows


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for shared in (4,3,0):
        file = ROOT/f'cycle_{shared}.json'
        if not file.exists():
            rows = [r for s in range(18001,18031) for r in evaluate(s,shared)]
            file.write_text(json.dumps(rows,indent=2))
        rows = json.loads(file.read_text())
        for n in (1152,2304,4608):
            a = [r for r in rows if r['n']==n]
            print(shared,n,sum('coverage' in r for r in a),sum(r.get('pairs')==512 for r in a),
                  sum(r.get('coverage',0) for r in a),sum(r.get('exact',0) for r in a),flush=True)

