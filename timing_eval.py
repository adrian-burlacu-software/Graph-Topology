"""Balanced online allocation with no ground truth or lookahead at inference."""
import json
import time
import sys
import numpy as np
import torch
from timing import Engine,SEEDS,ROOT,DEVICE,head,sync,streams

STEP = 12*24+24*12
READ = 3*(STEP+12*4)
REFRESH = READ+3*STEP
SCORE = 12*24+24
MODES = ['none','always']+[f'{mode}{d}' for d in (8,4)
        for mode in ('period','cost','shuffle','adaptive')]


def schedule(n,depth,mode,device):
    if mode in ('none','always'):
        return None
    d = int(mode[-1])
    assert n%d==0
    k = n//d
    if mode.startswith('shuffle'):
        rng = np.random.default_rng(90000+d)
        return torch.as_tensor(np.stack([rng.permutation(n) for _ in range(depth-1)]),device=device)
    if mode.startswith('adaptive'):
        return None
    count = k + (n*SCORE/REFRESH if mode.startswith('cost') else 0)
    idx = torch.arange(round(count*(depth-1)),device=device)%n
    return [idx[round(count*i):round(count*(i+1))] for i in range(depth-1)]


@torch.no_grad()
def run(engine,model,x,mode,plan,trace=None):
    n = len(x)
    h = engine.init(x)
    events = x[:,3:-1].unbind(1)
    for i,event in enumerate(events):
        h = engine.update(h,event)
        if i==len(events)-1 or mode=='none':
            continue
        if mode=='always':
            h = engine.fresh(h)
            continue
        if mode.startswith(('adaptive','shuffle')):
            idx = model(h).flatten().topk(n//int(mode[-1]),sorted=False).indices
            if mode.startswith('shuffle'):
                idx = plan[i][idx]
        else:
            idx = plan[i]
        if trace is not None:
            trace.append(idx)
        updated = engine.fresh(h.index_select(0,idx))
        h.index_copy_(0,idx,updated)
    return engine.logits(h).argmax(-1)


def evaluate(seed,depth):
    folder = ROOT/str(seed)
    path = folder/f'eval{depth}.json'
    if path.exists():
        return
    e = Engine(seed)
    model = head()
    model.load_state_dict(torch.load(folder/'controller.pt',map_location='cpu',weights_only=True))
    model.to(DEVICE).eval()
    x,y = streams(2048,depth,882000+depth)
    x,y = x.to(DEVICE),y.to(DEVICE)
    n = len(x)
    plans = {m:schedule(n,depth,m,DEVICE) for m in MODES}
    results = {}
    for mode in MODES:
        trace = []
        p = run(e,model,x,mode,plans[mode],trace)
        if trace:
            counts = torch.bincount(torch.cat(trace),minlength=n).cpu().numpy()
        else:
            counts = np.full(n,depth-1 if mode=='always' else 0)
        calls = int(counts.sum())
        scores = n*(depth-1) if mode.startswith(('adaptive','shuffle')) else 0
        mac = n*((depth+3)*STEP+READ)+calls*REFRESH+scores*SCORE
        results[mode] = dict(correct=int((p==y).all(1).sum()),n=n,refreshes=calls,
            min_refresh=int(counts.min()),max_refresh=int(counts.max()),
            scores=scores,mac=mac,token_updates=n*(depth+6)+calls*6,ms=[])
    rng = np.random.default_rng(1200+seed)
    for _ in range(3):
        for m in rng.permutation(MODES):
            sync()
            start = time.perf_counter()
            run(e,model,x,m,plans[m])
            sync()
            results[m]['ms'].append((time.perf_counter()-start)*1000)
    path.write_text(json.dumps(results,indent=2))
    print(seed,depth,{m:round(v['correct']*100/n,2) for m,v in results.items()},flush=True)


def report(seeds,depth):
    rows = [json.loads((ROOT/str(s)/f'eval{depth}.json').read_text()) for s in seeds]
    print('depth',depth,'seeds',seeds,'mean sd min refreshes MAC/input median_ms/batch')
    for m in MODES:
        records = [r[m] for r in rows]
        v = records[0]
        a = np.array([100*r['correct']/r['n'] for r in records])
        print(m,*np.round([a.mean(),a.std(ddof=1),a.min(),v['refreshes']/v['n'],
            v['mac']/v['n'],np.median([r['ms'] for r in records])],2))


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        for seed in SEEDS:
            for depth in (128,64):
                evaluate(seed,depth)
    for d in (128,64):
        report(SEEDS[:5],d)
        report(SEEDS[5:],d)

