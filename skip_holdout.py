"""Cross-fit the classifier, withholding every prediction triple in turn."""
import json
import sys
import torch
from torch import nn
from skip import ROOT,SEEDS,DEVICE,alphabet,Engine,examples
from skip_eval import compile_gate,execute
from reuse_stress import streams


def test(seed):
    folder = ROOT/str(seed)
    engine = Engine(seed)
    x,risk = examples(engine,DEVICE)
    safe = risk==0
    torch.manual_seed(130)
    # All 18 possible events for any one triple belong to the same fold.
    fold = (torch.randperm(64)%4).repeat_interleave(18).to(DEVICE)
    decisions = torch.zeros_like(safe)
    for k in range(4):
        train = fold!=k
        torch.manual_seed(130)
        model = nn.Sequential(nn.Linear(30,64),nn.SiLU(),nn.Linear(64,32),
                              nn.SiLU(),nn.Linear(32,1)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(),lr=.01)
        xx,yy = x[train],safe[train]
        for step in range(1000):
            z = model(xx).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(z,yy.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%50==49 and torch.all((z.detach()>0)==yy) and loss.item()<.003:
                break
        decisions[~train] = model(x[~train]).flatten().detach()>0
    gate = compile_gate(decisions.nonzero().flatten(),DEVICE)
    tape,y = streams(2048,128,988528)
    tape,y = tape.to(DEVICE),y.to(DEVICE)
    trace = []
    pred = execute(engine,tape,'gate',gate,trace=trace)
    base = execute(engine,tape,'always')
    result = dict(unsafe=int((~safe).sum()),unsafe_skipped=int((~safe&decisions).sum()),
                  safe_rejected=int((safe&~decisions).sum()),
                  changes=int((pred!=base).any(1).sum()),correct=int((pred==y).all(1).sum()),
                  skips=int(torch.stack(trace).sum()))
    (folder/'holdout.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    for seed in SEEDS:
        file = ROOT/str(seed)/'holdout.json'
        if '--score' in sys.argv and not file.exists():
            test(seed)
        print(seed,json.loads(file.read_text()),flush=True)

