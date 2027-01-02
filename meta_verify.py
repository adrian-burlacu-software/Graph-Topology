"""Replay final predictions. Essential inputs enter scoring after inference only."""
import json
import numpy as np
import torch
from meta_final import generate,relevant,ROOT,SEEDS,DEVICE,model_for,transfer
from meta_seven import expanded
from meta_shift import augmented


@torch.inference_mode()
def verify(width,k,trained,seed,d):
    bits,y,random,_,_,_ = d
    model = model_for('axis',seed)
    if trained==7:
        model.load_state_dict(transfer(seed).state_dict())
    n = 2**(width-1)
    x = torch.tensor(bits[random],device=DEVICE,dtype=torch.float32)*2-1
    t = torch.tensor(np.take_along_axis(y,random,1),device=DEVICE,dtype=torch.float32)*2-1
    parts = []
    for a,b in zip(x.split(128),t.split(128)):
        p = model.predict_all(a[:,:n],b[:,:n])
        parts.append(p.gather(1,model.index(a[:,n:]))>=0)
    right = (torch.cat(parts)==(t[:,n:]>0)).cpu().numpy()
    saved = json.loads((ROOT/f'{width}-{k}-{trained}-{seed}.json').read_text())
    np.testing.assert_array_equal(right.sum(1),saved['correct'])
    # These diagnostics do not feed a prediction to the model.
    cols = np.nonzero(relevant(y,width))[1].reshape(-1,k)
    groups = (bits[:,cols]@(1<<np.arange(k))).T
    g = np.take_along_axis(groups,random,1)
    present = np.zeros((len(y),1<<k),dtype=bool)
    present[np.arange(len(y))[:,None],g[:,:n]] = True
    covered = present[np.arange(len(y))[:,None],g[:,n:]]
    missing = (~present).sum(1)
    return dict(correct=int(right.sum()),queries=right.size,covered=int(covered.sum()),
                covered_right=int(right[covered].sum()),absent_right=int(right[~covered].sum()),
                missing=np.bincount(missing).tolist(),solved=np.bincount(missing[right.all(1)]).tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    for w,bank in [(6,augmented()),(7,expanded()[1])]:
        arity,counts = np.unique(relevant(bank,w).sum(1),return_counts=True)
        assert arity.tolist()==[4,6] and counts.tolist()==[16384,16384]
    out = {}
    for w in (6,7):
        for k in (3,5):
            d = generate(w,k)
            for trained in (6,7):
                rows = [verify(w,k,trained,s,d) for s in SEEDS]
                out[f'{w}-{k}-{trained}'] = rows
                c = rows[0]['covered']
                absent = rows[0]['queries']-c
                hist = rows[0]['missing']
                print(w,k,trained,'avg missing',np.average(np.arange(len(hist)),weights=hist),
                      'all present',hist[0],'uncovered queries',absent/rows[0]['queries'],
                      'correct covered',np.mean([r['covered_right'] for r in rows])/c,
                      'correct absent',np.mean([r['absent_right'] for r in rows])/absent if absent else None)
    file = ROOT/'audit.json'
    if file.exists():
        assert json.loads(file.read_text())==out
    else:
        file.write_text(json.dumps(out,indent=2))

