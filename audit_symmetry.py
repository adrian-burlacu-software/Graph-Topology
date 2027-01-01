"""Randomly rename all eight states before fit, including initial and final bits."""
import json
import time
import numpy as np
from discover import BITS,CODE
from discover_eval import ROOT,world
from discover_partial import complete
from discover_stress import generated
from discover_symmetry import learn,predict
from discover_transfer import score_predictions
import discover_rules


def scrambled(seed,kind):
    rng = np.random.default_rng(seed+178)
    if kind=='generated':
        (x,y,_),held = generated(seed)
    else:
        (x,y,_),(_,_,held) = world(seed,rng.permutation(3),kind)
    codec = rng.permutation(8)
    x[:,0,:3] = BITS[codec[x[:,0,:3]@CODE]]
    y = BITS[codec[y@CODE]]
    held = {c:codec[m[codec.argsort()]] for c,m in held.items()}
    return x,y,held


def evaluate(seed,kind):
    x,y,held = scrambled(seed,kind)
    row = dict(seed=seed)
    try:
        cues,answers,_ = complete(x,y)
    except ValueError as exc:
        return dict(row,reason=str(exc))
    if len(answers)!=1:
        return dict(row,reason='Ambiguous')
    maps = answers[0]
    start = time.perf_counter()
    rules = learn(cues,maps)
    row.update(ms=1000*(time.perf_counter()-start),support=[s for s,_ in rules])
    row['blind'] = score_predictions(held,{c:predict(rules,c) for c in held})
    old = discover_rules.infer_rules(cues,maps)
    row['coordinates'] = score_predictions(held,{c:discover_rules.predict(old,np.array(c)) for c in held})
    return row


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for kind in ('original','mixed','generated','random'):
        file = ROOT/f'{kind}_scrambled.json'
        if not file.exists():
            rows = [evaluate(s,kind) for s in range(17001,17021)]
            file.write_text(json.dumps(rows,indent=2))
        rows = json.loads(file.read_text())
        print(kind,rows[0],flush=True)
        for key in ('blind','coordinates'):
            print(key,sum(r.get(key,{}).get('pairs')==288 for r in rows),
                  sum(r.get(key,{}).get('coverage',0) for r in rows),
                  sum(r.get(key,{}).get('exact',0) for r in rows),flush=True)

