"""Fresh training seeds and paired omissions. No fitting during inference."""
import json
import sys
import numpy as np
import torch
from meta_arity import all_functions,model_for,AXIS
from meta_train import train,DEVICE
from meta_axis import augmented,Axis,KINDS
from meta_data import influence

SEEDS = (2401,2402,2403)


def designs():
    bits,y = all_functions(6,3)
    rng = np.random.default_rng(55122)
    ids = rng.permuted(np.broadcast_to(np.arange(64),y.shape),axis=1)
    # Evaluation-only group IDs, never passed to a neural module.
    cols = np.nonzero(influence(y))[1].reshape(-1,3)
    group = (bits[:,cols]@np.array([1,2,4])).T
    hole = rng.integers(8,size=(len(y),1))
    missing = group==hole
    # Cover all seven other combinations with at least four examples apiece.
    sorted_ids = np.argsort(group+rng.random(y.shape),axis=1).reshape(len(y),8,8)
    available = sorted_ids[np.arange(8)!=hole].reshape(len(y),7,8)
    first = available[:,:,:4].reshape(len(y),28)
    rest = rng.permuted(available[:,:,4:].reshape(len(y),28),axis=1)
    train_ids = np.concatenate([first,rest[:,:4]],axis=1)
    train_ids = rng.permuted(train_ids,axis=1)
    hidden = np.nonzero(missing)[1].reshape(-1,8)
    order = np.concatenate([train_ids,rest[:,4:],hidden],axis=1)
    assert (np.sort(order)==np.arange(64)).all()
    twin = y^missing.astype(np.int8)
    valid = influence(twin).sum(1)==3
    assert (np.take_along_axis(y,train_ids,1)==np.take_along_axis(twin,train_ids,1)).all()
    return bits,y,ids,order,valid,twin


@torch.inference_mode()
def evaluate(model,design):
    bits,y,ids,order,valid,twin = design
    def results(index,labels):
        x = torch.tensor(bits[index],device=DEVICE,dtype=torch.float32)*2-1
        t = torch.tensor(np.take_along_axis(labels,index,1),device=DEVICE,dtype=torch.float32)*2-1
        pred = []
        for a,b in zip(x.split(256),t.split(256)):
            p = model.all_inputs(a[:,:32],b[:,:32])
            pred.append(p.gather(1,model.index(a[:,32:]))>=0)
        return (torch.cat(pred)==(t[:,32:]>0)).cpu().numpy()
    standard = results(ids,y)
    blocked = results(order,y)
    other = results(order,twin)[valid,24:]
    paired = blocked[valid,24:]
    return dict(standard=standard.sum(1).tolist(),covered=blocked[:,:24].sum(1).tolist(),
                absent=blocked[:,24:].sum(1).tolist(),pairs=len(paired),
                paired_correct=int(paired.sum()+other.sum()),paired_total=2*paired.size)


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv:
        bank = augmented()
        for s in SEEDS:
            for k in KINDS:
                train(k,s,bank,AXIS,Axis)
    if '--score' in sys.argv:
        d = designs()
        for s in SEEDS:
            for k in KINDS:
                folder = AXIS/f'{k}-{s}'
                file = folder/'replicate.json'
                if not file.exists():
                    model = model_for(k,s)
                    before = [v.clone() for v in model.state_dict().values()]
                    row = evaluate(model,d)
                    assert all(torch.equal(a,b) for a,b in zip(before,model.state_dict().values()))
                    file.write_text(json.dumps(row,separators=(',',':')))
    for k in KINDS:
        rows = [json.loads((AXIS/f'{k}-{s}'/'replicate.json').read_text()) for s in SEEDS]
        print(k,rows[0]['pairs'])
        for key,n in [('standard',32),('covered',24),('absent',8)]:
            v = np.array([r[key] for r in rows])
            print(key,np.round(v.mean(1)*100/n,3),np.round((v==n).mean(1)*100,3))


