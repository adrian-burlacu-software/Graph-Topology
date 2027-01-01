"""Post-training diagnostics only. No group labels are returned to training."""
import json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from futures import observe,encode,bank,signatures,predict
from future_eval import source
from linked import sample
from models import build


def separation():
    sets = torch.zeros(64,3,3,dtype=torch.long)
    sets[:,:,1] = torch.arange(3)
    sets[:,:,2] = torch.tensor(list(product(range(4),repeat=3)))
    counts = {m:{} for m in ['self','select','nine']}
    for step in range(1000,4000):
        answers = observe(sets,bank(step))
        for mode in counts:
            size = str(len(signatures(answers,mode).unique()))
            counts[mode][size] = counts[mode].get(size,0)+1
    return counts


@torch.no_grad()
def audit(mode,seed,offset=0,probes=None):
    # Compare sampled non-identical histories, including all pairs of distinct
    # row indices. All labels below serve only to measure grouping quality.
    model = build('two')
    model.load_state_dict(torch.load(source(mode,seed)/'model.pt',map_location='cpu',weights_only=True))
    model.eval()
    rng = np.random.default_rng(632619+offset)
    positive = predicted = matched = 0
    for step in range(120):
        x,y = sample(rng,256,1+step%4)
        h = model.trajectory(x[:,:-1])[:,-1]
        q = bank(step+32000+offset) if probes is None else probes
        if mode=='observed':
            ids = encode(observe(x[:,:-1],q[:3]))
        else:
            ids = signatures(predict(model,h,q),'nine' if mode in ('plain','ramp') else mode)
        truth = encode(y)
        same = (truth[:,None]==truth[None,:]).triu(1)
        group = (ids[:,None]==ids[None,:]).triu(1)
        positive += int(same.sum())
        predicted += int(group.sum())
        matched += int((same & group).sum())
    return dict(precision=matched/predicted,recall=matched/positive,
                true_pairs=positive,predicted_pairs=predicted,hits=matched)


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    if '--score' in sys.argv:
        data = dict(separation=separation())
        for mode in ('self','observed','select','nine'):
            data[mode] = [audit(mode,s) for s in range(401,404)]
        data['nine_replication'] = [audit('nine',s,50000) for s in range(501,504)]
        Path('future_results/audit.json').write_text(json.dumps(data,indent=2))
    data = json.loads(Path('future_results/audit.json').read_text())
    print(data.pop('separation'))
    for mode,rows in data.items():
        print(mode,*(round(np.mean([r[key] for r in rows])*100,2)
                     for key in ('precision','recall')))




