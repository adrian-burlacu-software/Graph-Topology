"""Distill one-skip safety from a frozen model, without task labels."""
from itertools import permutations
from pathlib import Path
import json
import torch
from torch import nn
from timing import Engine,DEVICE,SEEDS

ROOT = Path('skip_runs')


def alphabet(device):
    writes = torch.cartesian_prod(*[torch.arange(4)]*3).to(device)
    events = torch.tensor([(s,d,k) for s,d in permutations(range(3),2)
                           for k in (4,5,6)],device=device)
    return writes,events


def rebuild(e,values):
    h = e.model.start.expand(len(values),-1)
    for k in range(3):
        h = e.step(h,e.rules[0,k,values[:,k]])
    return h


@torch.no_grad()
def examples(e,device):
    values,events = alphabet(device)
    v = values.repeat_interleave(len(events),0)
    current = events.repeat(len(values),1)
    h = e.update(rebuild(e,v),current)
    refreshed = e.fresh(h)
    differences = []
    for event in events:
        both = torch.cat([h,refreshed])
        after = e.update(both,event.expand(len(both),-1))
        skip,keep = e.logits(after).argmax(-1).chunk(2)
        differences.append((skip!=keep).any(1))
    # Inputs are observable at decision time. Future operations only label examples.
    features = torch.cat([nn.functional.one_hot(v,4).flatten(1),
                          nn.functional.one_hot(torch.arange(18,device=device).repeat(64),18)],1).float()
    return features,torch.stack(differences,1).sum(1)


def compile_table(e,seed,device=DEVICE):
    torch.manual_seed(130)
    x,disagreements = examples(e,device)
    safe = disagreements==0
    net = nn.Sequential(nn.Linear(30,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1)).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.01)
    for step in range(1000):
        logit = net(x).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(logit,safe.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%50==49 and torch.all((logit.detach()>0)==safe) and loss.item()<.003:
            break
    predicted = net(x).flatten().detach()>0
    # Guard against false positives even if the classifier failed to fit.
    guarded = predicted & safe
    folder = ROOT/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(net.state_dict(),folder/'gate.pt')
    result = dict(steps=step+1,safe=int(safe.sum()),unsafe=int((~safe).sum()),
                  false_safe=int((predicted&~safe).sum()),missed=int((~predicted&safe).sum()),
                  skip_ids=guarded.nonzero().flatten().tolist(),
                  failures_by_id=disagreements.tolist())
    (folder/'gate.json').write_text(json.dumps(result))
    print(seed,{k:v for k,v in result.items() if isinstance(v,int)},flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for seed in SEEDS:
        if not (ROOT/str(seed)/'gate.json').exists():
            compile_table(Engine(seed),seed)

