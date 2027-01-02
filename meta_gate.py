"""Neural policy over frozen models. Only support answers enter its test inputs."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from torch import nn
from meta_train import SEEDS,DEVICE
from meta_data import X,unique,families,banks
from meta_shift import augmented,confirm,fingerprints
from meta_cube import extra
from meta_gap import load
from meta_eval import episodes,sync

ROOT = Path('meta_controller')
ARMS = ('cube','pooled','expert','transformer')
NEW = ('conditional','run3','difference1')


def fresh(bank):
    z = X[:,None,:]^X[None,:,:]
    cond = np.where(z[:,:,0],z[:,:,1]&z[:,:,2],z[:,:,3]^z[:,:,4]^z[:,:,5])
    run = (z & np.roll(z,1,2) & np.roll(z,2,2)).any(2)
    diff = np.abs(z[:,:,:3].sum(2)-z[:,:,3:].sum(2))==1
    old = {**families(),**confirm(),**extra(bank)}
    excluded = set.union(*(fingerprints(y) for y in [bank,banks()[0],*old.values()]))
    new = {}
    for key,v in zip(NEW,(cond,run,diff)):
        y = unique(np.vstack([v,1-v.astype(np.int8)]).astype(np.int8))
        new[key] = y[[not fingerprints(t[None,:])&excluded for t in y]]
        assert len(new[key])>0
        excluded |= fingerprints(new[key])
    return old,new


def predict(m,x,y,q):
    if hasattr(m,'all_inputs'):
        return m.all_inputs(x,y).gather(1,m.index(q)).sigmoid()
    n,t = q.shape[:2]
    ids = torch.arange(n,device=x.device).repeat_interleave(t)
    return torch.cat([m(x[i],y[i],p) for i,p in zip(ids.split(1024),q.reshape(-1,6).split(1024))]).view(n,t).sigmoid()


@torch.no_grad()
def features(models,x,y,q):
    # y contains exactly the 32 demonstrations. Query labels are absent.
    assert y.size(1)==32
    feats,outputs = [],[]
    for model in models:
        a = predict(model,x[:,:16],y[:,:16],x[:,16:])
        b = predict(model,x[:,16:],y[:,16:],x[:,:16])
        correct = (torch.cat([b,a],1)-.5)*y+.5
        feats.extend([correct.mean(1),(correct>.5).float().mean(1),correct.std(1),
                      correct.clamp_min(1e-6).log().mean(1)])
        outputs.append(predict(model,x,y,q))
    return torch.stack(feats,1),torch.stack(outputs,2)


def controller():
    return nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,4),nn.Softmax(-1)).to(DEVICE)


def fit(models,s,bank,folder):
    torch.manual_seed(s)
    folder.mkdir(exist_ok=True,parents=True)
    net = controller()
    train = bank[np.random.default_rng(s).permutation(len(bank))[:8192]]
    x,y,_ = episodes(train,s+94000)
    sync()
    start = time.perf_counter()
    parts = [features(models,a[:,:32],b[:,:32],a[:,32:40]) for a,b in zip(x.split(256),y.split(256))]
    f,p = [torch.cat(z) for z in zip(*parts)]
    target = (y[:,32:40]+1)/2
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    for _ in range(1200):
        i = torch.randint(len(f),(128,),device=DEVICE)
        pred = (p[i]*net(f[i])[:,None]).sum(2)
        loss = nn.functional.binary_cross_entropy(pred.clamp(1e-6,1-1e-6),target[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    sync()
    torch.save(net.state_dict(),folder/'model.pt')
    (folder/'config.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,seed=s)))


@torch.inference_mode()
def score(models,folder,tests):
    net = controller()
    net.load_state_dict(torch.load(folder/'model.pt',weights_only=True,map_location=DEVICE))
    net.eval().requires_grad_(False)
    before = [v.clone() for m in [net,*models] for v in m.state_dict().values()]
    batches = []
    for i,(name,bank) in enumerate(tests.items()):
        x,y,_ = episodes(bank,34000+i)
        f,p = features(models,x[:,:32],y[:,:32],x[:,32:])
        batches.append((name,net(f),p,y[:,32:]))
    weights = torch.cat([r[1] for r in batches])
    shifted = weights.roll(len(weights)//2,0)
    offset = 0
    results = {}
    for name,w,p,target in batches:
        candidates = dict(zip(ARMS,p.unbind(2)))
        candidates['mean'] = p.mean(2)
        candidates['gate'] = (w[:,None]*p).sum(2)
        candidates['displaced'] = (shifted[offset:offset+len(w),None]*p).sum(2)
        offset += len(w)
        result = {k:((v>=.5)==(target>0)).sum(1).tolist() for k,v in candidates.items()}
        results[name] = dict(weights=w.mean(0).tolist(),scores=result)
    assert all(torch.equal(a,b) for a,b in zip(before,[v for m in [net,*models] for v in m.state_dict().values()]))
    (folder/'result.json').write_text(json.dumps(results,separators=(',',':')))


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv or '--score' in sys.argv:
        bank = augmented()
        for s in SEEDS:
            folder = ROOT/str(s)
            if '--train' in sys.argv and not (folder/'model.pt').exists():
                fit([load(k,s) for k in ARMS],s,bank,folder)
                print(s,'trained',flush=True)
        if '--score' in sys.argv:
            old,new = fresh(bank)
            print({k:len(v) for k,v in new.items()},flush=True)
            for s in SEEDS:
                folder = ROOT/str(s)
                if not (folder/'result.json').exists():
                    score([load(k,s) for k in ARMS],folder,{**old,**new})
    rows = [json.loads((ROOT/str(s)/'result.json').read_text()) for s in SEEDS]
    for name in rows[0]:
        print(name,np.round(np.mean([r[name]['weights'] for r in rows],0),2),
              np.round([np.mean([r[name]['scores'][k] for r in rows])*100/32
                        for k in rows[0][name]['scores']],2))
    for k in rows[0][NEW[0]]['scores']:
        print(k,np.round([np.mean([np.mean(r[n]['scores'][k]) for n in NEW])*100/32 for r in rows],2))

