"""Equal access to 64 cached canonical states for each policy."""
import json
import sys
import time
import numpy as np
import torch
from skip import ROOT, alphabet, rebuild
from skip_eval import compile_gate, execute
from timing import Engine, SEEDS, DEVICE, streams, sync
from timing_eval import STEP, READ


def code(e, h):
    p = e.logits(h).argmax(-1)
    return p[:, 0]*16 + p[:, 1]*4 + p[:, 2]


@torch.no_grad()
def cached(e, x, cache, gate, mode):
    table, mapping = gate
    h = e.init(x)
    calls = 0
    events = x[:, 3:-1].unbind(1)
    for i, event in enumerate(events):
        h = e.update(h, event)
        if i == len(events)-1:
            break
        if mode == 'always' or i % 2 == 0:
            last = code(e, h)
            h = cache.index_select(0, last)
            calls += len(h)
        elif mode == 'adaptive':
            keep = (~table[last*18 + mapping[tuple(event.T)]]).nonzero().flatten()
            if len(keep):
                ids = code(e, h.index_select(0, keep))
                h.index_copy_(0, keep, cache.index_select(0, ids))
                calls += len(keep)
        elif mode != 'alternate':
            raise ValueError(mode)
    return e.logits(h).argmax(-1), calls


def measure(seed, file):
    e = Engine(seed)
    folder = file.parent
    ids = json.loads((folder/'gate.json').read_text())['skip_ids']
    gate = compile_gate(ids, DEVICE)
    universal = bool(gate[0].all())
    cache = rebuild(e, alphabet(DEVICE)[0])
    x, y = streams(2048, 128, 988528)
    x, y = x.to(DEVICE), y.to(DEVICE)
    base = execute(e, x, 'always')
    modes = ['always', 'alternate', 'adaptive']
    def run(mode):
        return cached(e, x, cache, gate, 'alternate' if mode=='adaptive' and universal else mode)
    result = {}
    for mode in modes:
        pred, calls = run(mode)
        changed = int((pred!=base).any(1).sum())
        if mode != 'alternate':
            assert not changed, (seed,mode,changed)
        result[mode] = dict(changed=changed, correct=int((pred==y).all(1).sum()),
                            calls=calls, mac=len(x)*(131*STEP+READ)+calls*READ, ms=[])
    rng = np.random.default_rng(seed)
    for _ in range(5):
        for mode in rng.permutation(modes):
            sync()
            start = time.perf_counter()
            run(mode)
            sync()
            result[mode]['ms'].append(1000*(time.perf_counter()-start))
    file.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    torch.set_num_threads(2)
    rows = []
    for seed in SEEDS:
        file = ROOT/str(seed)/'cache.json'
        if '--score' in sys.argv and not file.exists():
            measure(seed, file)
        row = json.loads(file.read_text())
        rows.append(row)
        print(seed, [(p, round(float(np.median(v['ms'])),2), v['changed']) for p,v in row.items()], flush=True)
    for p in rows[0]:
        print(p, np.median([r[p]['ms'] for r in rows]),
              np.mean([r[p]['mac']/2048 for r in rows]))

