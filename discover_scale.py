"""Larger scrambled cycles with no layout, operation or transition labels."""
import json
import time
import numpy as np
from discover_eval import ROOT
from discover_graph import assign,learn_graph
from discover_symmetry import predict


def data(seed,n,shared):
    rng = np.random.default_rng(seed)
    # Eight positions related by an unknown permutation with cycles of length eight.
    layout = rng.permutation(n).reshape(-1,8)
    codebook = rng.permutation(12)
    bases = rng.integers(n,size=(4,n))
    missing = rng.permutation(np.arange(8)%4)
    seen,held = {},{}
    for pos in range(8):
        local = np.roll(layout,pos,axis=1).flatten()
        for k in range(4):
            c = tuple(np.eye(12,dtype=int)[codebook[[pos,8+k]]].sum(0))
            out = np.empty(n,dtype=int)
            out[local] = local[bases[k]]
            if k>=shared:
                out = rng.integers(n,size=n)
            (held if k==missing[pos] else seen)[c] = out
    idx = rng.permutation(len(seen))
    cues,maps = np.array(list(seen))[idx],np.array(list(seen.values()))[idx]
    table = maps[:,maps].transpose(1,2,0)
    return cues,table,maps,held


def evaluate(seed,n,shared):
    cues,table,ref,held = data(seed,n,shared)
    row = dict(seed=seed,n=n,shared=shared)
    start = time.perf_counter()
    try:
        maps = assign(table)
    except ValueError as exc:
        return dict(row,reason=str(exc))
    row['assign_ms'] = 1000*(time.perf_counter()-start)
    start = time.perf_counter()
    rules = learn_graph(cues,maps)
    row['learn_ms'] = 1000*(time.perf_counter()-start)
    pred = {c:predict(rules,c) for c in held}
    available = [c for c in held if pred[c] is not None]
    return dict(row,known=bool(np.array_equal(maps,ref)),coverage=len(available),
                exact=sum(np.array_equal(pred[c],held[c]) for c in available),
                pairs=sum(int((pred[d][pred[c]]==held[d][held[c]]).sum()) for c in available for d in available))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for n in (8,16,32,64,128):
        file = ROOT/f'graph_{n}.json'
        if not file.exists():
            rows = [evaluate(s,n,k) for k in (4,3,0) for s in range(20001,20011)]
            file.write_text(json.dumps(rows,indent=2))
        rows = json.loads(file.read_text())
        for k in (4,3,0):
            a = [r for r in rows if r['shared']==k]
            print(n,k,sum(r.get('known',False) for r in a),sum(r.get('coverage',0) for r in a),
                  sum(r.get('exact',0) for r in a),
                  round(float(np.median([r['learn_ms'] for r in a if 'learn_ms' in r])),2),flush=True)

