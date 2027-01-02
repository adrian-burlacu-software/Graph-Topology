"""Intervene on assignment of the frozen network's per-coordinate weights."""
import json
import numpy as np
import torch
from meta_axis import ROOT,Axis,axis_tests
from meta_eval import episodes
from meta_train import SEEDS,DEVICE
from meta_shift import augmented
from meta_gate import fresh


class Rotated(Axis):
    offset = 0

    def weights(self,obs):
        return super().weights(obs).roll(self.offset,1)


@torch.inference_mode()
def intervention(model,e):
    x,y,_ = e
    result = []
    for model.offset in range(6):
        p = model.all_inputs(x[:,:32],y[:,:32]).gather(1,model.index(x[:,32:]))
        result.append(int(((p>=0)==(y[:,32:]>0)).sum()))
    model.offset = 0
    return dict(correct=result,n=len(x)*32)


if __name__=='__main__':
    torch.set_num_threads(2)
    bank = augmented()
    old,_ = fresh(bank)
    tables = {**axis_tests(bank),**{k:old[k] for k in ('familiar','parity5','mux','majority','noise')}}
    rows = []
    for s in SEEDS:
        folder = ROOT/f'axis-{s}'
        file = folder/'rotate.json'
        if not file.exists():
            model = Rotated('axis')
            model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
            model.to(DEVICE).eval().requires_grad_(False)
            saved = json.loads((folder/'result.json').read_text())
            row = {}
            for i,(name,table) in enumerate(tables.items()):
                r = intervention(model,episodes(table,37001+i))
                assert r['correct'][0]==sum(saved[name]['true'])
                row[name] = r
            file.write_text(json.dumps(row,indent=2))
        rows.append(json.loads(file.read_text()))
    for name in tables:
        rates = np.array([r[name]['correct'] for r in rows])/rows[0][name]['n']
        print(name,round(rates[:,0].mean()*100,2),round(rates[:,1:].mean()*100,2))

