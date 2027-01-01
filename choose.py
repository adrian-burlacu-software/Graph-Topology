"""Fit small question policies from predicted outcomes alone, after training."""
from itertools import permutations, product
from pathlib import Path
import json
import sys
import numpy as np
import torch
from futures import predict,questions
from future_eval import source
from linked import sample
from models import build


def candidates():
    return torch.tensor([[[a,b,4],[b,d,op],[0,d,7]]
                         for d in range(3)
                         for a,b in permutations([k for k in range(3) if k!=d])
                         for op in [4,5]])


def cost(ids):
    counts = np.bincount(ids,minlength=64)
    return int(counts@counts)


def fit(answers):
    """Minimize empirical collisions. One branch per destination."""
    a = np.asarray(answers)
    choices = list(product(range(4),range(4,8),range(8,12)))
    best = min(choices,key=lambda q:cost(a[:,q]@np.array([16,4,1])))
    tree = [[0]*(4**j) for j in range(3)]

    def split(j,node,subset,remaining):
        if j==3:
            return
        k = min(remaining,key=lambda col:cost(subset[:,col]))
        tree[j][node] = k
        for bit in range(4):
            split(j+1,4*node+bit,subset[subset[:,k]==bit],
                  [i for i in remaining if i//4!=k//4])
    split(0,0,a,list(range(12)))
    return dict(static=[[k]*(4**j) for j,k in enumerate(best)],adaptive=tree)


def random_policy(step):
    pool = candidates().tolist()
    return [[pool.index(q)]*(4**j) for j,q in enumerate(questions(step).tolist())]


@torch.no_grad()
def execute(model,h,rules,policy):
    # Gather only the chosen question's parameters at each tree level.
    node = torch.zeros(len(h),dtype=torch.long)
    for level in policy:
        ids = torch.tensor(level)[node]
        state = h
        for all_rules in rules.unbind(1):
            z = all_rules[ids]
            m = z[:,:288].reshape(-1,12,24)
            u = ((state[:,None] @ m).squeeze(1)+z[:,288:]).tanh()
            state = (state+model.mix(u)).tanh()
        node = 4*node+model.out(state).argmax(1)
    return node


@torch.no_grad()
def evaluate(seed):
    model = build('two')
    model.load_state_dict(torch.load(source('nine',seed)/'model.pt',
                                     map_location='cpu',weights_only=True))
    model.eval()
    pool = candidates()
    rules = model.rules(model.features(pool))
    rng = np.random.default_rng(126500)
    calibration = []
    for step in range(16):
        x,_ = sample(rng,256,1+step%4)
        h = model.trajectory(x[:,:-1])[:,-1]
        calibration.append(predict(model,h,pool))
    policies = fit(torch.cat(calibration).numpy())
    counts = {key:np.zeros(3,dtype=np.int64) for key in ('random','static','adaptive')}
    rng = np.random.default_rng(126501)
    for step in range(120):
        x,y = sample(rng,256,1+step%4)
        h = model.trajectory(x[:,:-1])[:,-1]
        ids = {k:execute(model,h,rules,p) for k,p in
               dict(random=random_policy(135000+step),**policies).items()}
        # Audit only after all predictions have been made.
        truth = (y[:,None,:]==y[None,:,:]).all(-1).triu(1)
        for k,v in ids.items():
            same = (v[:,None]==v[None,:]).triu(1)
            counts[k] += [int(truth.sum()),int(same.sum()),int((truth&same).sum())]
    scores = {}
    for key,(n,p,tp) in counts.items():
        scores[key] = dict(true=int(n),predicted=int(p),hits=int(tp),
                           precision=tp/p,recall=tp/n,f1=2*tp/(n+p))
    return dict(policies=policies,scores=scores)


if __name__=='__main__':
    torch.set_num_threads(1)
    path = Path('future_results/selection.json')
    if '--score' in sys.argv:
        rows = {seed:evaluate(seed) for seed in range(601,606)}
        path.write_text(json.dumps(rows,indent=2))
    rows = json.loads(path.read_text())
    for arm in ('random','static','adaptive'):
        a = 100*np.array([[r['scores'][arm][k] for k in ('precision','recall','f1')]
                          for r in rows.values()])
        print(arm,'precision recall F1',a.mean(0).round(2),'min',a.min(0).round(2))

