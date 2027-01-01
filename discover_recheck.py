"""Independent, fresh complete-grid replication plus original failures."""
import json
from discover_eval import ROOT
from discover_stress import generated
from discover_partial import complete
from discover_rules import infer_rules,predict
from discover_transfer import score_predictions
import numpy as np


def audit(seed):
    (x,y,seen),held = generated(seed)
    try:
        cues,answers,size = complete(x,y)
    except ValueError as exc:
        return dict(seed=seed,reason=str(exc))
    row = dict(seed=seed,classes=size,solutions=len(answers))
    if len(answers)==1:
        maps = answers[0]
        fits = infer_rules(cues,maps)
        preds = {c:predict(fits,np.array(c)) for c in held}
        row.update(known=int(sum(np.array_equal(m,seen[tuple(c)]) for c,m in zip(cues,maps))),
                   fits=len(fits),**score_predictions(held,preds))
    return row


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for name,seeds in [('recheck',range(15001,15031)),('fresh',range(16001,16101))]:
        file = ROOT/f'partial_{name}.json'
        if not file.exists():
            results = [audit(s) for s in seeds]
            file.write_text(json.dumps(results,indent=2))
        results = json.loads(file.read_text())
        print(name,len(results),sum(r.get('known')==12 for r in results),
              sum(r.get('pairs')==288 for r in results),
              sum(r.get('coverage',0)-r.get('exact',0) for r in results))
        for r in results:
            if r.get('pairs')!=288 or r['classes']!=8:
                print(r)

