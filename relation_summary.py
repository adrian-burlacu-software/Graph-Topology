"""Audit disjoint functions up to answer inversion and aggregate paired scores."""
import json
import numpy as np
from relation_train import ROOT,ARMS,SEEDS
from relation_data import worlds,bank
from relation_kernel import ARMS as EXTRA
from relation_confirm import FAMILIES,generate


def fingerprints(y):
    return set(np.packbits(y^y[:,:1],axis=1).view('V8').ravel().tolist())


def overlaps():
    train = fingerprints(bank())
    assert len(train)==32768
    counts = {}
    seen = set()
    for d in range(1,7):
        y = worlds(63000+d,4096,[d])[0]
        codes = fingerprints(y)
        counts[str(d)] = [len(codes),len(codes&train)]
        seen |= codes
    for i,k in enumerate(FAMILIES):
        y = generate(k,2048,66291+i)[0]
        codes = fingerprints(y)
        counts[k] = [len(codes),len(codes&train),len(codes&seen)]
    return counts


def summarize(rows,keys):
    rates = []
    for row in rows:
        a = [row[str(k)] for k in keys]
        def pct(k,condition='present'):
            return round(100*sum(v[condition][k] for v in a)/sum(v[condition]['n'] for v in a),3)
        rates.append([pct('correct'),pct('correct','absent'),pct('both'),pct('flips'),
                      pct('placebo'),pct('shuffled'),pct('noise')])
    return dict(by_seed=rates,mean=np.round(np.mean(rates,0),3).tolist())


if __name__=='__main__':
    out = {'distinct_and_overlaps':overlaps()}
    print(out)
    for k in (*ARMS,*EXTRA):
        rows = [json.loads((ROOT/f'{k}-{s}'/'eval.json').read_text()) for s in SEEDS]
        confirm = [json.loads((ROOT/f'{k}-{s}'/'confirm.json').read_text()) for s in SEEDS]
        out[k] = {'familiar':summarize(rows,[1,2,3]),'far':summarize(rows,[4,5,6]),
                  **{f:summarize(confirm,[f]) for f in FAMILIES}}
        print(k,[(f,round(v['mean'][0],2),round(min(b[0] for b in v['by_seed']),2)) for f,v in out[k].items()])
    file = ROOT/'summary.json'
    if file.exists():
        assert json.loads(file.read_text())==out
    else:
        file.write_text(json.dumps(out,indent=2))

