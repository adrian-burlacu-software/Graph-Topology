"""Prediction-only memory reconstruction, paired on the same weights and histories."""
from pathlib import Path
from itertools import product, permutations
import json
import sys
import torch
from models import build
from memory_eval import queries
from failure603 import truth
from reuse_stress import streams


def sets(values):
    out = values.new_zeros((len(values),3,3))
    out[:,:,1] = torch.arange(3,device=values.device)
    out[:,:,2] = values
    return out


def read(model,history):
    q = history.new_zeros((len(history),3,1,3))
    q[:,:,:,2] = 7
    q[:,:,0,1] = torch.arange(3,device=history.device)
    tape = torch.cat([history[:,None].expand(-1,3,-1,-1),q],2)
    return model(tape.flatten(0,1)).argmax(1).reshape(-1,3)


def rollout(model,x,interval):
    # No test labels, operation semantics or simulator calls in the rollout.
    prefix = x[:,:3]
    for chunk in x[:,3:-1].split(interval,1):
        output = read(model,torch.cat([prefix,chunk],1))
        prefix = sets(output)
    return output


def local():
    edges = [(s,d,k) for s,d in permutations(range(3),2) for k in (4,5,6)]
    vals,orders,ops = zip(*product(product(range(4),repeat=3),permutations(range(3)),edges))
    order = torch.tensor(orders)
    x = sets(torch.tensor(vals)).gather(1,order[:,:,None].expand(-1,-1,3))
    end = torch.zeros(len(x),1,3,dtype=torch.long)
    end[:,:,2] = 7
    return torch.cat([x,torch.tensor(ops)[:,None],end],1)


@torch.no_grad()
def evaluate(seed):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build('two')
    model.load_state_dict(torch.load(Path('futures/learn3')/f'two-{seed}'/'model.pt',
                                     weights_only=True,map_location='cpu'))
    model.to(device).eval()
    tape = local()
    expected = truth(tape)[:,-1]
    tape = tape.to(device)
    before = read(model,tape[:,:3]).cpu()
    after = read(model,tape[:,:4]).cpu()
    canonical = read(model,torch.cat([sets(before.to(device)),tape[:,3:4]],1)).cpu()
    wrong = (after!=expected).any(1)
    ids = wrong.nonzero().flatten()
    result = dict(initial_errors=int((before!=truth(tape.cpu())[:,0]).any(1).sum()),
                  one_step_errors=len(ids),reordered_errors=int((canonical!=expected).any(1).sum()))
    if len(ids):
        i = ids[0]
        result['first_case'] = dict(events=tape[i,:4].tolist(),before=before[i].tolist(),
                                    predicted=after[i].tolist(),expected=expected[i].tolist(),
                                    reencoded=canonical[i].tolist())
    x,y = streams(2048,128,961828 if seed<700 else 1007128)
    for d in (64,128):
        part = torch.cat([x[:,:3+d],x[:,-1:]],1)
        target = truth(part)[:,-1]
        if d==128:
            assert torch.equal(target,y)
        base = torch.cat([model(b.to(device)).argmax(1).cpu()
                          for b in queries(part).split(384)]).reshape(-1,3)
        ok = (base==target).all(1)
        entry = dict(original=int(ok.sum()))
        for stride in (2,1):
            pred = rollout(model,part.to(device),stride).cpu()
            correct = (pred==target).all(1)
            entry[str(stride)] = dict(hits=int(correct.sum()),rescued=int((~ok&correct).sum()),
                                      lost=int((ok&~correct).sum()))
        result[str(d)] = entry
    return result


if __name__=='__main__':
    for s in (601,602,603,604,605,701,702,703):
        path = Path('future_results')/f'refresh-{s}.json'
        if '--score' in sys.argv:
            path.write_text(json.dumps(evaluate(s),indent=2))
        d = json.loads(path.read_text())
        print(s,d['one_step_errors'],d['reordered_errors'],d['64'],d['128'],flush=True)
        if 'first_case' in d:
            print(d['first_case'])

