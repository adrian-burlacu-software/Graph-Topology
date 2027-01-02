"""Intervene on frozen distances. Hold their values fixed or permute their roles."""
import json
import torch
from context_eval import suite,SEEDS,ROOT,frozen


@torch.inference_mode()
def probe(m,tests):
    saved = m.distance.clone()
    out = {}
    for variant in ('trained','equal','wrong','merge'):
        m.distance.copy_(saved)
        if variant=='equal':
            m.distance.fill_(1.5)
        elif variant=='wrong':
            m.distance.copy_(saved.roll(1))
        elif variant=='merge':
            m.distance[1] = -20
        out[variant] = {}
        for k,(x,y,q,t,loc,*_) in tests.items():
            z = torch.cat([m(*b) for b in zip(x.split(256),y.split(256),q.split(256))])
            right = (z>=0)==(t>0)
            out[variant][k] = [int(right[mask].sum()) for mask in (loc.any(1),~loc.any(1))]
    m.distance.copy_(saved)
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    tests = suite()
    rows = []
    for s in SEEDS:
        row = probe(frozen('ctxlearn',s),tests)
        rows.append(row)
        (ROOT/f'ctxlearn-{s}'/'probe.json').write_text(json.dumps(row,indent=2))
    for k,b in tests.items():
        print(k,[round(100*sum(r[v][k][0] for r in rows)/len(rows)/int(b[4].sum()),2) for v in rows[0]])

