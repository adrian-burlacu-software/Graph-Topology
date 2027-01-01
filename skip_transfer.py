"""Leave one frozen model out. No continuation tests of the target at fit time."""
import json
import sys
import torch
from torch import nn
from skip import ROOT, Engine, SEEDS, DEVICE, alphabet, rebuild
from skip_eval import compile_gate, execute
from timing import streams


@torch.no_grad()
def signals(e, device):
    values, events = alphabet(device)
    h = e.update(rebuild(e, values.repeat_interleave(18,0)), events.repeat(64,1))
    logits = e.logits(h)
    pred = logits.argmax(-1)
    canonical = rebuild(e,pred)
    again = e.logits(canonical)
    def margins(z):
        top = z.topk(2).values
        return (top[:,:,0]-top[:,:,1]).sort().values
    delta = (h-canonical).abs()
    return torch.cat([delta.norm(dim=1,keepdim=True), delta.amax(1,keepdim=True),
                      margins(logits), margins(again),
                      (logits-again).flatten(1).norm(dim=1,keepdim=True)],1).cpu()


def scores(x, unsafe, target):
    # Set each cutoff to reject all unsafe training cases. Ties refresh.
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    train = (x-mean)/std
    test = (target-mean)/std
    torch.manual_seed(130)
    net = nn.Sequential(nn.Linear(9,24),nn.SiLU(),nn.Linear(24,1))
    opt = torch.optim.AdamW(net.parameters(),lr=.01)
    weight = (~unsafe).sum()/unsafe.sum()
    for _ in range(300):
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(train).flatten(),unsafe.float(),pos_weight=weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return dict(distance=(target[:,0],x[unsafe,0].min()),
                    confidence=(-target[:,2],-x[unsafe,2].max()),
                    learned=(net(test).flatten(),net(train[unsafe]).min()))


def decisions(x, unsafe, target):
    return {k: v < threshold for k,(v,threshold) in scores(x,unsafe,target).items()}


def score():
    data = {}
    risk = {}
    for s in SEEDS:
        data[s] = signals(Engine(s),DEVICE)
        raw = json.loads((ROOT/str(s)/'gate.json').read_text())
        risk[s] = torch.tensor(raw['failures_by_id'])>0
    tape, y = streams(2048,128,988528)
    tape,y = tape.to(DEVICE),y.to(DEVICE)
    for s in SEEDS:
        file = ROOT/str(s)/'transfer.json'
        if file.exists():
            continue
        others = [k for k in SEEDS if k!=s]
        policies = decisions(torch.cat([data[k] for k in others]),
                             torch.cat([risk[k] for k in others]),data[s])
        e = Engine(s)
        base = execute(e,tape,'always')
        result = {}
        for name, mask in policies.items():
            trace = []
            gate = compile_gate(mask.nonzero().flatten().tolist(),DEVICE)
            pred = execute(e,tape,'gate',gate,trace=trace)
            result[name] = dict(accepted=int(mask.sum()),unsafe=int((risk[s]&mask).sum()),
                                changed=int((pred!=base).any(1).sum()),
                                correct=int((pred==y).all(1).sum()),skips=int(torch.stack(trace).sum()),
                                skip_ids=mask.nonzero().flatten().tolist())
        file.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        score()
    rows = [json.loads((ROOT/str(s)/'transfer.json').read_text()) for s in SEEDS]
    for name in rows[0]:
        print(name)
        for k in ('accepted','unsafe','changed','correct','skips'):
            values = [r[name][k] for r in rows]
            print(k,values,sum(values))


