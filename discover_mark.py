"""Paired graph matching ablation with one temporary distinguished state."""
import json
import time
from audit_symmetry import scrambled,ROOT,complete,predict,score_predictions
from discover_graph import learn_graph


def evaluate(seed,kind):
    x,y,held = scrambled(seed,kind)
    cues,answers,_ = complete(x,y)
    assert len(answers)==1
    row = dict(seed=seed)
    for mark in (False,True):
        start = time.perf_counter()
        rules = learn_graph(cues,answers[0],mark)
        ms = 1000*(time.perf_counter()-start)
        pred = {c:predict(rules,c) for c in held}
        row['marked' if mark else 'plain'] = dict(score_predictions(held,pred),ms=ms)
    return row


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for kind in ('original','mixed','generated','random'):
        file = ROOT/f'mark_{kind}.json'
        if not file.exists():
            rows = [evaluate(s,kind) for s in range(17001,17021)]
            file.write_text(json.dumps(rows,indent=2))
        rows = json.loads(file.read_text())
        for method in ('plain','marked'):
            print(kind,method,[sum(r[method][key] for r in rows) for key in ('coverage','exact','pairs')],
                  round(sum(r[method]['ms'] for r in rows)/len(rows),2),flush=True)

