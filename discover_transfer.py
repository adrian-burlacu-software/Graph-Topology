"""Measure recovered wiring and full behavior separately."""
import json
from itertools import permutations
import time
import numpy as np
from discover import identify,dependencies,BITS,CODE
from discover_rules import infer_rules,predict,variants
from discover_eval import world,ROOT


def score_predictions(held,preds):
    n = len(held)
    available = [c for c in held if preds[c] is not None]
    row = dict(coverage=len(available),exact=0,changed=0,influence=0,transitions=0,pairs=0)
    for c in available:
        pred,truth = preds[c],held[c]
        a,b = dependencies(pred)
        u,v = dependencies(truth)
        row['exact'] += int(np.array_equal(pred,truth))
        row['changed'] += int(np.array_equal(a,u))
        row['influence'] += int(np.array_equal(b,v))
        row['transitions'] += int((pred==truth).sum())
        for d in available:
            row['pairs'] += int((preds[d][pred]==held[d][truth]).sum())
    return row


def trial(seed,perm,kind):
    (x,y,_),(_,_,held) = world(seed,perm,kind)
    cues,fits,_,_ = identify(x,y)
    assert len(fits)==1
    maps = fits[0]
    row = dict(seed=seed,perm=perm,
               families=len(set(min(map(tuple,variants(m))) for m in maps)))
    for align in (False,True):
        start = time.perf_counter()
        rules = infer_rules(cues,maps,align)
        ms = 1000*(time.perf_counter()-start)
        preds = {c:predict(rules,np.array(c)) for c in held}
        row['aligned' if align else 'unaligned'] = dict(score_predictions(held,preds),fits=len(rules),ms=ms)
    # Command lookup with Hamming nearest-neighbor backoff, vote per input.
    def nearest(c):
        dist = (cues!=c).sum(1)
        candidates = maps[dist==dist.min()]
        return np.array([np.bincount(col,minlength=8).argmax() for col in candidates.T])
    row['nearest'] = score_predictions(held,{c:nearest(c) for c in held})
    return row


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for kind in ('original','mixed','random'):
        file = ROOT/f'{kind}_transfer.json'
        if not file.exists():
            rows = [trial(14001+i,p,kind) for i,p in enumerate(permutations(range(3)))]
            file.write_text(json.dumps(rows,indent=2))
        rows = json.loads(file.read_text())
        print(kind,rows[0]['families'])
        for arm in ('nearest','unaligned','aligned'):
            print(arm,[(r[arm].get('fits'),r[arm]['coverage'],r[arm]['exact'],r[arm]['pairs']) for r in rows])

