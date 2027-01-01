"""Replay a verification budget using only selected entries of the safety oracle."""
import json
import sys
import torch
from skip import ROOT, Engine, SEEDS, DEVICE, alphabet, rebuild
from skip_eval import compile_gate, execute
from skip_transfer import scores, signals
from timing import streams


@torch.no_grad()
def cut(e):
    v, events = alphabet(DEVICE)
    v = v.repeat_interleave(18,0)
    pred = e.logits(e.update(rebuild(e,v),events.repeat(64,1))).argmax(-1)
    def odd(values):
        return ((values % 2 + values // 2).sum(1) % 2).bool()
    return (~odd(v) & odd(pred)).cpu()


def rankings(features, risk, s, boundary):
    others = [k for k in SEEDS if k != s]
    metrics = scores(torch.cat([features[k] for k in others]),
                     torch.cat([risk[k] for k in others]),features[s])
    random = torch.rand(1152,generator=torch.Generator().manual_seed(4103))
    learned = metrics['learned'][0].argsort().argsort() / 1152
    return dict(random=random, distance=metrics['distance'][0], learned=learned,
                cut=random-boundary.float(), cut_learned=learned-boundary.float())


def score():
    data = {s: signals(Engine(s),DEVICE) for s in SEEDS}
    risk = {s: torch.tensor(json.loads((ROOT/str(s)/'gate.json').read_text())['failures_by_id'])>0
            for s in SEEDS}
    x,y = streams(2048,128,992751)
    x,y = x.to(DEVICE),y.to(DEVICE)
    for s in SEEDS:
        file = ROOT/str(s)/'budget.json'
        if file.exists():
            continue
        e = Engine(s)
        boundary = cut(e)
        base = execute(e,x,'always')
        result = dict(n=len(x),cut_size=int(boundary.sum()),correct=int((base==y).all(1).sum()),arms={})
        for name, priority in rankings(data,risk,s,boundary).items():
            chosen = priority.argsort()[:288]
            accepted = chosen[~risk[s][chosen]]
            gate = compile_gate(accepted.tolist(),DEVICE)
            trace = []
            pred = execute(e,x,'gate',gate,trace=trace)
            assert torch.equal(pred,base)
            result['arms'][name] = dict(tested=chosen.tolist(),accepted=len(accepted),
                                         skips=int(torch.stack(trace).sum()),changed=0)
        file.write_text(json.dumps(result))
        print(s,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        score()
    rows = [json.loads((ROOT/str(s)/'budget.json').read_text()) for s in SEEDS]
    print('correct',sum(r['correct'] for r in rows), min(r['correct'] for r in rows))
    for p in rows[0]['arms']:
        a = [r['arms'][p] for r in rows]
        print(p, sum(v['accepted'] for v in a),sum(v['skips'] for v in a)/16384/1.27,
              [round(v['skips']/2048/1.27,3) for v in a])

