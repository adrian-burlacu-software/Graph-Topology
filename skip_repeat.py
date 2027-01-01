"""Paired schedule replays on fresh always-refresh trajectories."""
import json
import sys
import numpy as np
import torch
from skip import ROOT, Engine, SEEDS, DEVICE, rebuild
from skip_budget import cut
from skip_eval import compile_gate, execute
from timing import streams


@torch.no_grad()
def path(e, x):
    mapping = compile_gate([], x.device)[1]
    h = e.init(x)
    keys = []
    for i, event in enumerate(x[:,3:-2].unbind(1)):
        if i:
            keys.append(last*18 + mapping[tuple(event.T)])
        h = e.update(h,event)
        pred = e.logits(h).argmax(-1)
        last = pred[:,0]*16 + pred[:,1]*4 + pred[:,2]
        h = rebuild(e,pred)
    return torch.stack(keys).cpu().numpy()


def replay(keys, masks):
    # A checked skip guarantees agreement after the next mandatory refresh.
    # Only use a baseline key if the preceding step refreshed.
    prev = np.zeros((keys.shape[1],len(masks)),dtype=bool)
    total = np.zeros(len(masks),dtype=np.int64)
    table = masks.T.copy()
    for row in keys:
        prev = table[row] & ~prev
        total += prev.sum(0)
    return total


def trial(seed, file):
    e = Engine(seed)
    unsafe = np.array(json.loads((file.parent/'gate.json').read_text())['failures_by_id'])>0
    boundary = cut(e).cpu().numpy()
    policies = []
    for i in range(32):
        rank = np.random.default_rng(5500+i).random(1152)
        for priority in (rank,rank-boundary):
            chosen = priority.argsort()[:288]
            mask = np.zeros(1152,dtype=bool)
            mask[chosen] = ~unsafe[chosen]
            policies.append(mask)
    learned = json.loads((file.parent/'budget.json').read_text())['arms']['learned']['tested']
    mask = np.zeros(1152,dtype=bool)
    mask[learned] = ~unsafe[learned]
    policies.append(mask)
    results = []
    for tape in (992752,992753,992754):
        x,y = streams(1024,128,tape)
        x = x.to(DEVICE)
        keys = path(e,x)
        counts = replay(keys,np.stack(policies))
        base = execute(e,x,'always')
        # Cross-check a different pair plus the learned ranking each time.
        index = 2*len(results)
        for i in (index,index+1,64):
            gate = compile_gate(np.flatnonzero(policies[i]).tolist(),DEVICE)
            trace = []
            pred = execute(e,x,'gate',gate,trace=trace)
            assert torch.equal(pred,base) and int(torch.stack(trace).sum())==counts[i]
        results.append(dict(tape=tape, correct=int((base.cpu()==y).all(1).sum()),
                            random=counts[:64:2].tolist(), cut=counts[1:64:2].tolist(),
                            learned=int(counts[64]), checked=[index,index+1,64]))
    file.write_text(json.dumps(results,indent=2))


if __name__ == '__main__':
    torch.set_num_threads(2)
    rows = []
    for s in SEEDS:
        file = ROOT/str(s)/'repeat.json'
        if '--score' in sys.argv and not file.exists():
            trial(s,file)
        rows.extend(json.loads(file.read_text()))
        print(s,flush=True)
    for name in ('random','cut','learned'):
        a = np.array([r[name] for r in rows])/1024/1.27
        print(name,a.mean(),a.mean(0).min(),a.mean(0).max())
    delta = np.array([np.subtract(r['cut'],r['random']) for r in rows])/1024/1.27
    print(delta.min(),delta.max(),(delta>0).sum(),delta.size)

