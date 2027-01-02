"""Confirm frozen weight transfer under new support draws and larger rules."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
from meta_arity import all_functions,model_for,Wider
from meta_seven import transfer,SEEDS
from meta_train import DEVICE

ROOT = Path('meta_final')


def relevant(worlds,width):
    ids = np.arange(2**width)
    return np.stack([(worlds!=worlds[:,ids^(1<<j)]).any(1) for j in range(width)],axis=1)


def generate(width,k):
    n = 1<<width
    if k==3:
        bits,y = all_functions(width,k)
        cols = np.nonzero(relevant(y,width))[1].reshape(-1,k)
        groups = (bits[:,cols]@(1<<np.arange(k))).T
    else:
        bits = ((np.arange(n)[:,None]>>np.arange(width))&1).astype(np.int8)
        tables = np.random.default_rng(86401).integers(2,size=(4608,32),dtype=np.int8)
        tables = tables[relevant(tables,k).all(1)][:4096]
        assert len(tables)==4096 and len(np.unique(tables^tables[:,:1],axis=0))==4096
        cols = np.random.default_rng(86402+width).random((4096,width)).argsort(1)[:,:k]
        groups = (bits[:,cols]@(1<<np.arange(k))).T
        y = np.take_along_axis(tables,groups,1)
    rng = np.random.default_rng(86200+10*width+k)
    random = rng.permuted(np.broadcast_to(np.arange(n),y.shape),axis=1)
    reps = 2**(width-k)
    ordered = np.argsort(groups+rng.random(y.shape),axis=1).reshape(len(y),2**k,reps)
    hole = rng.integers(2**k,size=(len(y),1))
    other = ordered[np.arange(2**k)!=hole].reshape(len(y),-1,reps)
    hidden = ordered[np.arange(2**k)==hole]
    # Give half the examples of every nonhidden group, then top up.
    support = other[:,:,:reps//2].reshape(len(y),-1)
    remaining = rng.permuted(other[:,:,reps//2:].reshape(len(y),-1),axis=1)
    order = np.concatenate([support,remaining,hidden],axis=1)
    assert (np.sort(order)==np.arange(n)).all()
    twin = y^(groups==hole).astype(np.int8)
    valid = relevant(twin,width).sum(1)==k
    assert (relevant(y,width).sum(1)==k).all()
    return bits,y,random,order,twin,valid


@torch.inference_mode()
def run(model,width,k,design):
    bits,y,random,order,twin,valid = design
    n,repeat = 2**width,2**(width-k)
    m = n//2
    before = [p.clone() for p in model.parameters()]
    def predict(idx,table,ids):
        x = torch.tensor(bits[idx[:,ids]],device=DEVICE,dtype=torch.float32)*2-1
        t = torch.tensor(np.take_along_axis(table,idx[:,ids],1),device=DEVICE,dtype=torch.float32)*2-1
        pred = torch.cat([model.predict_all(a,b) for a,b in zip(x.split(128),t.split(128))])
        return np.take_along_axis(pred.cpu().numpy()>=0,idx,1)
    baseline = predict(random,y,np.arange(m))
    right = (baseline==np.take_along_axis(y,random,1))[:,m:]
    idx = order[valid]
    trials = []
    for mode,extra in [('control',m),('reveal',n-repeat)]:
        answers = []
        for table in (y[valid],twin[valid]):
            pred = predict(idx,table,np.r_[np.arange(m),extra])
            answers.append(pred==np.take_along_axis(table,idx,1))
        hidden = np.stack(answers)[:,:,-repeat+1:]
        known = np.stack(answers)[:,:,m+1:n-repeat]
        trials.append(dict(accuracy=float(hidden.mean()),both=float(hidden.all((0,2)).mean()),
                           retained=float(known.mean()),strict=float((known.all((0,2))&hidden.all((0,2))).mean())))
    assert trials[0]['accuracy']==.5
    assert all(torch.equal(a,b) for a,b in zip(before,model.parameters()))
    return dict(correct=right.sum(1).tolist(),pairs=int(valid.sum()),control=trials[0],reveal=trials[1])


if __name__=='__main__':
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True)
    for width in (6,7):
        for k in (3,5):
            if '--score' in sys.argv:
                d = generate(width,k)
            for trained in (6,7):
                rows = []
                for s in SEEDS:
                    file = ROOT/f'{width}-{k}-{trained}-{s}.json'
                    if '--score' in sys.argv and not file.exists():
                        m = model_for('axis',s)
                        if trained==7:
                            m.load_state_dict(transfer(s).state_dict())
                        row = run(m,width,k,d)
                        file.write_text(json.dumps(row,separators=(',',':')))
                    rows.append(json.loads(file.read_text()))
                a = np.array([r['correct'] for r in rows])
                n = 2**(width-1)
                print(width,k,trained,a.shape[1],rows[0]['pairs'],
                      np.round(np.array([a.mean()/n,(a==n).mean(),(a==n).mean(1).min(),
                      *[np.mean([r['reveal'][p] for r in rows]) for p in ('accuracy','both','retained','strict')]])*100,2),flush=True)

