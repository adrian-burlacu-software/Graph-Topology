"""Specialize the checked gate to alternating opportunities."""
import json
import sys
import time
import numpy as np
import torch
from skip import ROOT, rebuild
from skip_eval import compile_gate, execute
from timing import Engine, SEEDS, DEVICE, streams, sync
from timing_eval import STEP, READ, REFRESH


@torch.no_grad()
def paired(e, x, gate):
    table, mapping = gate
    h = e.init(x)
    calls = 0
    events = x[:, 3:-1].unbind(1)
    for i, event in enumerate(events):
        h = e.update(h, event)
        if i == len(events)-1:
            break
        if i % 2 == 0:
            pred = e.logits(h).argmax(-1)
            h = rebuild(e, pred)
            last = pred[:, 0]*16 + pred[:, 1]*4 + pred[:, 2]
            calls += len(x)
        else:
            keep = (~table[last*18 + mapping[tuple(event.T)]]).nonzero().flatten()
            if len(keep):
                h.index_copy_(0, keep, e.fresh(h.index_select(0, keep)))
                calls += len(keep)
    return e.logits(h).argmax(-1), calls


def benchmark(seed):
    folder = ROOT/str(seed)
    ids = json.loads((folder/'gate.json').read_text())['skip_ids']
    gate = compile_gate(ids, DEVICE)
    universal = bool(gate[0].all())
    e = Engine(seed)
    x, y = streams(2048, 128, 988528)
    x, y = x.to(DEVICE), y.to(DEVICE)
    n = len(x)
    runs = dict(always=lambda: execute(e, x, 'always'),
                dynamic=lambda: execute(e, x, 'gate', gate),
                specialized=lambda: execute(e, x, 'alternate') if universal else paired(e, x, gate)[0])
    predictions = {p: run() for p, run in runs.items()}
    assert all(torch.equal(v, predictions['always']) for v in predictions.values())
    calls = dict(always=127*n, specialized=64*n if universal else paired(e, x, gate)[1],
                 dynamic=json.loads((folder/'eval128.json').read_text())['gate']['refreshes'])
    times = {p: [] for p in runs}
    rng = np.random.default_rng(seed)
    for _ in range(5):
        for p in rng.permutation(list(runs)):
            sync()
            start = time.perf_counter()
            runs[p]()
            sync()
            times[p].append(1000*(time.perf_counter()-start))
    result = dict(device=torch.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',
                  torch=torch.__version__, universal=universal, ms=times, refreshes=calls,
                  mac={p: n*(131*STEP+READ)+c*REFRESH for p,c in calls.items()},
                  n=n, correct=int((predictions['always']==y).all(1).sum()), changed=0)
    (folder/'fast.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    torch.set_num_threads(2)
    rows = []
    for seed in SEEDS:
        file = ROOT/str(seed)/'fast.json'
        if '--score' in sys.argv and not file.exists():
            benchmark(seed)
        r = json.loads(file.read_text())
        rows.append(r)
        print(seed, r['device'], r['universal'], [round(np.median(t),2) for t in r['ms'].values()], flush=True)
    for p in rows[0]['ms']:
        print(p, np.median([r['ms'][p] for r in rows]),
              *[np.mean([r[k][p]/r['n'] for r in rows]) for k in ('refreshes','mac')])

