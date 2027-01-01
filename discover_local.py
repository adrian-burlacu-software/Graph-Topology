"""Evaluate local coverage, wrong transfers and abstentions on new cycles."""
import json
from discover_eval import ROOT
from discover_cycle import cycle
from discover_sparse import recover
from discover_symmetry import learn,predict
from discover_transfer import score_predictions


def audit(seed,shared):
    x,y,held = cycle(seed,shared)
    row = dict(seed=seed,shared=shared)
    try:
        cues,maps = recover(x[:1152],y[:1152])
    except ValueError as exc:
        return dict(row,reason=str(exc))
    # Generator inserts commands by position. Recover evaluation-only family
    # status by comparing with the identical all-shared generator.
    truth = cycle(seed,4)[2]
    targets = {c for c in held if (held[c]==truth[c]).all()}
    for local in (False,True):
        rules = learn(cues,maps,partial=local)
        pred = {c:predict(rules,c) for c in held}
        row['local' if local else 'global'] = dict(score_predictions(held,pred),
            shared_covered=sum(pred[c] is not None for c in targets),
            independent_covered=sum(pred[c] is not None for c in held if c not in targets))
    return row


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for shared in (3,4,0):
        file = ROOT/f'local_{shared}.json'
        if not file.exists():
            rows = [audit(s,shared) for s in range(19001,19031)]
            file.write_text(json.dumps(rows,indent=2))
        rows = json.loads(file.read_text())
        for name in ('global','local'):
            print(shared,name,sum(name in r for r in rows),
                  [sum(r.get(name,{}).get(k,0) for r in rows)
                   for k in ('coverage','exact','shared_covered','independent_covered','pairs')],flush=True)

