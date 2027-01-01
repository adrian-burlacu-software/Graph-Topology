"""Frozen-checkpoint diagnostic. No true state is passed to the intervention."""
import json
from pathlib import Path
import numpy as np
import torch
from reuse_stress import streams
from models import build


def truth(x):
    state = torch.zeros(len(x),3,dtype=torch.long)
    rows = torch.arange(len(x))
    history = []
    for i,(src,dst,op) in enumerate(x[:,:-1].permute(1,2,0).unbind()):
        if i<3:
            state[rows,dst] = op
        else:
            flag = (state[rows,src] & torch.where(op==5,2,1))!=0
            state[rows,dst] ^= torch.where(flag,torch.where(op==4,1,2),0)
        if i>=2:
            history.append(state.clone())
    return torch.stack(history,1)


@torch.no_grad()
def probe(seed):
    root = Path('futures/learn3')/f'two-{seed}'
    model = build('two')
    model.load_state_dict(torch.load(root/'model.pt',map_location='cpu',weights_only=True))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    x,y = streams(2048,128,961828)
    labels = truth(x)
    assert torch.equal(labels[:,-1],y)
    x = x.to(device)
    labels = labels.to(device)
    tokens = torch.cartesian_prod(torch.arange(3),torch.arange(3),torch.arange(8)).to(device)
    rules = model.rules(model.features(tokens)).reshape(3,3,8,-1)
    def step(h,z):
        u = torch.einsum('bi,bij->bj',h,z[:,:288].reshape(-1,12,24))
        return (h+model.mix((u+z[:,288:]).tanh())).tanh()
    def read(h):
        return torch.stack([model.out(step(h,rules[0,k,7].expand(len(h),-1))).argmax(1)
                            for k in range(3)],1)
    def refresh(pred):
        h = model.start.expand(len(pred),-1)
        for k in range(3):
            h = step(h,rules[0,k,pred[:,k]])
        return h

    h = model.trajectory(x[:,:3])[:,-1]
    reset = h
    correct = []
    edited = []
    for i in range(129):
        if i:
            z = rules[tuple(x[:,i+2].T)]
            h = step(h,z)
            reset = step(reset,z)
        correct.append((read(h)==labels[:,i]).all(1))
        if i%2==0:
            prediction = read(reset)
            edited.append((prediction==labels[:,i]).all(1))
            if 0<i<128:
                reset = refresh(prediction)
    ok = torch.stack(correct,1).cpu().numpy()
    fixed = torch.stack(edited,1).cpu().numpy()
    ref = json.loads(Path(f'future_results/learn3-{seed}.json').read_text())
    from memory_eval import queries
    exact = torch.cat([model(b).argmax(1) for b in queries(x.cpu()).to(device).split(384)]).reshape(-1,3)
    original = (exact==labels[:,-1]).all(1).double().mean().item()
    print(seed,original,ref['128'],ok[:,-1].mean(),flush=True)
    assert original==ref['128']
    curve = np.loadtxt(root/'curve.csv',delimiter=',',skiprows=1)
    # First error rate at each depth conditional on a correct trajectory so far.
    alive = np.logical_and.accumulate(ok,axis=1)
    first = np.argmax(np.column_stack([~ok,np.ones(len(ok),bool)]),axis=1)
    result = dict(original=original,accuracy=ok.mean(0).tolist(),survival=alive.mean(0).tolist(),
                  median_first_error=float(np.median(first)),refresh_even=fixed.mean(0).tolist(),
                  train250=curve[:,1].reshape(-1,250).mean(1).tolist())
    return result


if __name__=='__main__':
    import sys
    path = Path('future_results/diagnostic603.json')
    if '--score' in sys.argv:
        results = {str(s):probe(s) for s in range(601,606)}
        path.write_text(json.dumps(results,indent=2))
    for seed,r in json.loads(path.read_text()).items():
        print(seed,'depth 0/1/2/4/8/16/32/64/128',
              np.round(np.array(r['accuracy'])[[0,1,2,4,8,16,32,64,128]]*100,2),
              'first',r['median_first_error'],'refresh',round(100*r['refresh_even'][-1],2))



