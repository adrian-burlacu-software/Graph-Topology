"""Paired frozen evaluation. No gradients, optimizer, retrieval or program fitting."""
import json
import sys
import time
import numpy as np
import torch
from meta_data import X,families
from meta_train import Meta,ROOT,SEEDS,KINDS,DEVICE,SHOTS

PRIMARY = ('majority','parity5','mux')


def episodes(y,seed):
    # At least 128 context draws per family, equal repeats per distinct function.
    y = np.tile(y,((127//len(y))+1,1))
    rng = np.random.default_rng(seed)
    ids = rng.permuted(np.broadcast_to(np.arange(64),y.shape),axis=1)
    bits = torch.tensor(X[ids],device=DEVICE,dtype=torch.float32)*2-1
    labels = torch.tensor(np.take_along_axis(y,ids,axis=1),device=DEVICE,dtype=torch.float32)*2-1
    unrelated = torch.tensor(rng.integers(2,size=y.shape),device=DEVICE,dtype=torch.float32)*2-1
    return bits,labels,unrelated


def sync():
    if DEVICE=='cuda':
        torch.cuda.synchronize()


@torch.inference_mode()
def measure(model,episode,k,mode):
    x,y,noise = episode
    n,m = len(x),64-k
    labels = y[:,:k]
    if mode=='inverted':
        labels = -labels
    elif mode=='shuffled':
        labels = labels.roll(k//2,1)
    elif mode=='unrelated':
        labels = noise[:,:k]
    elif mode=='blank':
        labels = torch.zeros_like(labels)
    index = torch.arange(n,device=x.device).repeat_interleave(m)
    q = x[:,k:].reshape(-1,6)
    ps = []
    if hasattr(model,'all_inputs'):
        full = model.all_inputs(x[:,:k],labels)
        ps.append(full.gather(1,model.index(x[:,k:])).flatten())
        index = index[:0]
    for i,ids in enumerate(index.split(1024) if index.numel() else ()):
        ps.append(model(x[ids,:k],labels[ids],q[i*1024:i*1024+len(ids)]))
    p = torch.cat(ps).reshape(n,m)
    target = -y[:,k:] if mode=='inverted' else y[:,k:]
    correct = ((p>=0)==(target>0)).sum(1)
    return dict(correct=correct.tolist(),queries=m,
                accuracy=float(correct.sum())/(n*m),exact=float((correct==m).sum())/n,
                nll=float(torch.nn.functional.softplus(-p*target).mean()))


def evaluate(kind,seed,tests,root=ROOT,builder=Meta,filename='scores.json'):
    folder = root/f'{kind}-{seed}'
    file = folder/filename
    if file.exists():
        return
    m = builder(kind)
    m.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
    m.to(DEVICE).eval().requires_grad_(False)
    before = {name:v.clone() for name,v in m.state_dict().items()}
    output = {}
    sync()
    start = time.perf_counter()
    for name,e in tests.items():
        scores = {str(k):measure(m,e,k,'normal') for k in SHOTS}
        for mode in ('inverted','shuffled','unrelated','blank'):
            scores[mode] = measure(m,e,32,mode)
        output[name] = scores
    sync()
    assert all(torch.equal(v,before[name]) for name,v in m.state_dict().items())
    result = dict(seed=seed,kind=kind,seconds=time.perf_counter()-start,scores=output)
    file.write_text(json.dumps(result,separators=(',',':')))
    print(kind,seed,round(result['seconds'],2),flush=True)


def report(root=ROOT,kinds=KINDS,seeds=SEEDS,primary=PRIMARY,filename='scores.json'):
    for kind in kinds:
        rows = [json.loads((root/f'{kind}-{s}'/filename).read_text())['scores'] for s in seeds]
        def avg(names,key,metric='accuracy'):
            return np.array([np.mean([r[f][str(key)][metric] for f in names]) for r in rows])*100
        print(kind,'primary',np.round(avg(primary,32),2),'curve',np.round([avg(primary,k).mean() for k in SHOTS],2))
        print('family32',np.round([avg([f],32).mean() for f in rows[0]],2),
              'exact',np.round([avg([f],32,'exact').mean() for f in rows[0]],2))
        print('controls',np.round([avg(primary,k).mean() for k in ('inverted','shuffled','unrelated','blank')],2))


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        assert all((ROOT/f'{k}-{s}'/'model.pt').exists() for k in KINDS for s in SEEDS)
        tests = {name:episodes(y,31001+i) for i,(name,y) in enumerate(families().items())}
        for s in SEEDS:
            for k in KINDS:
                evaluate(k,s,tests)
    report()



