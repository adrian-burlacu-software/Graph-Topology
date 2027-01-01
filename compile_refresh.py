"""Compile the frozen decoder's decisions into finite transition tables."""
import json
import sys
import time
import numpy as np
import torch
from skip import ROOT, alphabet, rebuild
from skip_eval import compile_gate, execute
from skip_cache import cached, code
from timing import Engine, DEVICE, SEEDS, streams, sync


@torch.no_grad()
def compile_model(e, ids, device):
    values, ops = alphabet(device)
    canonical = rebuild(e, values)
    h = e.update(canonical.repeat_interleave(18,0), ops.repeat(64,1))
    next_id = code(e,h)
    refreshed = canonical[next_id]
    gate, mapping = compile_gate(ids,device)
    hybrid = torch.where(gate[:,None],h,refreshed)
    # Verify the compiled hybrid against all ordered operation pairs.
    for op in ops:
        event = op.expand(len(h),-1)
        assert torch.equal(code(e,e.update(hybrid,event)),code(e,e.update(refreshed,event)))
    return values, mapping, next_id, dict(hybrid=hybrid, full=refreshed, blind=h), canonical


@torch.no_grad()
def run(e,x,tables,mode):
    values, mapping, transition, vectors, _ = tables
    events = x[:,3:-1]
    state = code(e,e.update(e.init(x),events[:,0]))
    idx = mapping[tuple(events[:,1:].permute(2,0,1))].T.contiguous()
    if mode=='discrete':
        for op in idx.unbind():
            state = transition.index_select(0,state*18+op)
    else:
        for i in range(0,len(idx)-1,2):
            h = vectors[mode].index_select(0,state*18+idx[i])
            state = code(e,e.update(h,events[:,i+2]))
        if len(idx)%2:
            state = transition.index_select(0,state*18+idx[-1])
    return values.index_select(0,state)


def benchmark(seed,file):
    e = Engine(seed)
    ids = json.loads((file.parent/'gate.json').read_text())['skip_ids']
    tables = compile_model(e,ids,DEVICE)
    gate = compile_gate(ids,DEVICE)
    x,y = streams(2048,128,994001)
    x,y = x.to(DEVICE),y.to(DEVICE)
    ref = execute(e,x,'always')
    def predict(p):
        if p in ('always','adaptive'):
            return cached(e,x,tables[-1],gate,p)[0]
        return run(e,x,tables,p)
    results = {}
    for p in ('always','adaptive','full','hybrid','blind','discrete'):
        pred = predict(p)
        changes = int((pred!=ref).any(1).sum())
        assert not changes or p=='blind'
        results[p] = dict(changed=changes,correct=int((pred==y).all(1).sum()),ms=[])
    rng = np.random.default_rng(seed)
    for _ in range(7):
        for p in rng.permutation(list(results)):
            sync()
            start = time.perf_counter()
            predict(p)
            sync()
            results[p]['ms'].append(1000*(time.perf_counter()-start))
    file.write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    rows = []
    for s in SEEDS:
        file = ROOT/str(s)/'compiled.json'
        if '--score' in sys.argv and not file.exists():
            benchmark(s,file)
        row = json.loads(file.read_text())
        rows.append(row)
        print(s,row['always']['correct'],row['blind']['changed'],
              [round(float(np.median(v['ms'])),2) for v in row.values()],flush=True)
    for p in rows[0]:
        print(p,np.median([r[p]['ms'] for r in rows]))

