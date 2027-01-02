"""Remove random nonessential observations while preserving the twin contrast."""
import json
import numpy as np
import torch
from context_fuse import ARMS,SEEDS,ROOT,DEVICE,load,make,Fusion,evaluate


def restore(k,s):
    m = Fusion(k)
    m.load_state_dict(torch.load(ROOT/f'{k}-{s}'/'model.pt',map_location='cpu',weights_only=True))
    return m.to(DEVICE).eval().requires_grad_(False)


if __name__=='__main__':
    torch.set_num_threads(2)
    for count in (32,48,60,63):
        b = make(120000,2048,count)
        rows = []
        for s in SEEDS:
            m = load('ordered',s)
            models = {k:restore(k,s) for k in ARMS}
            row = evaluate(m,models,b)
            (ROOT/f'ordered-{s}'/f'partial{count}.json').write_text(json.dumps(row,indent=2))
            rows.append(row)
        for k in (*ARMS,'base'):
            print(count,k,np.round([100*np.mean([r[k][f]/r[k]['n'] for r in rows])
                                    for f in rows[0][k] if f!='n'],2),flush=True)

