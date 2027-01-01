"""Evaluate histories not used to fit the skip policies."""
import time
import sys
import json
import numpy as np
import torch
from skip import ROOT,alphabet,rebuild
from timing import Engine,SEEDS,DEVICE,streams,sync
from timing_eval import STEP,READ,REFRESH


def compile_gate(ids,device):
    lookup = torch.zeros(64*18,dtype=torch.bool,device=device)
    lookup[ids] = True
    events = alphabet(device)[1]
    mapping = torch.zeros((3,3,8),dtype=torch.long,device=device)
    mapping[tuple(events.T)] = torch.arange(18,device=device)
    return lookup,mapping


@torch.no_grad()
def execute(e,x,policy,gate=None,plan=None,trace=None):
    n = len(x)
    h = e.init(x)
    ids = torch.arange(n,device=x.device)
    last = torch.zeros(n,dtype=torch.long,device=x.device)
    allowed = torch.zeros_like(last,dtype=torch.bool)
    events = x[:,3:-1].unbind(1)
    for i,event in enumerate(events):
        h = e.update(h,event)
        if i==len(events)-1:
            break
        if policy=='always':
            h = e.fresh(h)
            continue
        if policy=='alternate':
            if i%2==0:
                h = e.fresh(h)
            continue
        if policy=='gate':
            table,mapping = gate
            skip = allowed & table[last*18+mapping[tuple(event.T)]]
            keep = ids[~skip]
            if trace is not None:
                trace.append(skip)
            allowed = ~skip
        else:
            keep = plan[i]
        pred = e.logits(h.index_select(0,keep)).argmax(-1)
        if policy=='gate':
            last[keep] = pred[:,0]*16+pred[:,1]*4+pred[:,2]
        h.index_copy_(0,keep,rebuild(e,pred))
    return e.logits(h).argmax(-1)


def controls(skips):
    # Offline matched ablations: transplant schedules across rows or spread
    # each row's number of skips evenly across eligible times.
    t,n = skips.shape
    count = skips.long().sum(0)
    grid = torch.arange(t,device=skips.device)[:,None]
    periodic = (grid*count//(t-1))!=((grid-1).clamp_min(0)*count//(t-1))
    shuffled = skips.roll(n//2,1)
    plans = {}
    for key,mask in [('periodic',periodic),('shuffled',shuffled)]:
        assert mask.sum()==skips.sum() and not mask[0].any()
        assert not (mask[1:]&mask[:-1]).any()
        plans[key] = [(~row).nonzero().flatten() for row in mask]
    return plans


def evaluate(seed,depth):
    folder = ROOT/str(seed)
    output = folder/f'eval{depth}.json'
    if output.exists():
        return
    gate = compile_gate(json.loads((folder/'gate.json').read_text())['skip_ids'],DEVICE)
    e = Engine(seed)
    x,y = streams(2048,depth,988400+depth)
    x,y = x.to(DEVICE),y.to(DEVICE)
    n = len(x)
    trace = []
    learned = execute(e,x,'gate',gate,trace=trace)
    masks = torch.stack(trace)
    plans = controls(masks)
    policies = ['always','alternate','gate','periodic','shuffled']
    outcomes = {p:execute(e,x,p,gate,plans.get(p)) for p in policies}
    assert torch.equal(outcomes['gate'],learned)
    baseline = outcomes['always']
    reference = (baseline==y).all(1)
    results = {}
    for p,v in outcomes.items():
        right = (v==y).all(1)
        calls = {'always':n*(depth-1),'alternate':n*(depth//2)}.get(p,int((~masks).sum()))
        results[p] = dict(n=n,correct=int(right.sum()),changed=int((v!=baseline).any(1).sum()),
            lost=int((reference&~right).sum()),gained=int((~reference&right).sum()),
            refreshes=calls,mac=n*((depth+3)*STEP+READ)+calls*REFRESH,ms=[])
    rng = np.random.default_rng(seed+depth)
    for _ in range(3):
        for p in rng.permutation(policies):
            sync()
            start = time.perf_counter()
            execute(e,x,p,gate,plans.get(p))
            sync()
            results[p]['ms'].append(1000*(time.perf_counter()-start))
    output.write_text(json.dumps(results,indent=2))
    print(seed,depth,[(p,r['correct'],r['changed']) for p,r in results.items()],flush=True)


def report(seeds,d):
    rows = [json.loads((ROOT/str(s)/f'eval{d}.json').read_text()) for s in seeds]
    print(d,seeds,'mean min changed lost gained refreshes MAC/input median_ms')
    for p in rows[0]:
        a = [r[p] for r in rows]
        rate = np.array([100*r['correct']/r['n'] for r in a])
        print(p,round(rate.mean(),3),round(rate.min(),3),
              *[sum(r[k] for r in a) for k in ('changed','lost','gained')],
              *[round(np.mean([r[k]/r['n'] for r in a]),2) for k in ('refreshes','mac')],
              round(np.median([r['ms'] for r in a]),2))


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        for seed in SEEDS:
            for depth in (128,64):
                evaluate(seed,depth)
    for depth in (128,64):
        for seeds in (SEEDS,SEEDS[:5],SEEDS[5:]):
            report(seeds,depth)

