"""Neural axis-conditioned message passing with a tied-axis control."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from meta_cube import Cube
from meta_train import SEEDS,train
from meta_eval import episodes,measure
from meta_shift import augmented,fingerprints
from meta_strict import proposed
from meta_orbits import orbit,screen
from meta_gate import fresh
from meta_data import X
from meta_probe import probe
from meta_gap import load

ROOT = Path('meta_axis')
KINDS = ('axis','tied')


class Axis(Cube):
    def __init__(self,kind):
        super().__init__('cube')
        self.tied = kind=='tied'
        ids = torch.arange(64)[:,None]^(1<<torch.arange(6))
        self.register_buffer('other',ids)
        edges = torch.nn.functional.one_hot(ids.T,64).float()
        self.register_buffer('edges',edges.flatten(1)/6**.5)
        self.pair = nn.Embedding(9,12)
        self.control = nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,4))

    def weights(self,obs):
        # Nine possible ordered pairs of observed labels (-1, missing, +1).
        code = (obs[:,:,None]+3*obs[:,self.other]+4).long()
        a = self.pair(code).mean(1)
        global_mean = a.mean(1,keepdim=True).expand_as(a)
        w = 1+1.5*self.control(torch.cat([a,global_mean],2)).tanh()
        if self.tied:
            w = w.mean(1,keepdim=True).expand_as(w)
        return w

    def all_inputs(self,x,y):
        obs = y.new_zeros(len(x),64).scatter(1,self.index(x),y)
        adj = (self.weights(obs).transpose(1,2)@self.edges).view(-1,4,64,64)
        h = self.embed(torch.stack([obs,obs.abs()],-1))
        for layer,m in zip(self.layers,adj.unbind(1)):
            h = h+torch.nn.functional.silu(layer(torch.cat([h,m@h],-1)))
        return self.out(h).squeeze(-1)


def axis_tests(bank):
    previous,extra = fresh(bank)
    exclude = fingerprints(bank)
    for k,y in {**previous,**extra}.items():
        exclude |= fingerprints(y if k in ('familiar','random5','noise') else orbit(y[0]))
    for y in proposed().values():
        exclude |= fingerprints(orbit(y))
    flag = X[:,0]^X[:,1]
    branch = np.where(flag, X[:,2]^X[:,3], X[:,4]|X[:,5])
    conjunction = X.reshape(64,3,2).all(2).sum(1)>=2
    two = X[:,:5].sum(1)==2
    rng = np.random.default_rng(55018)
    selected = {}
    for key,v in zip(('branch','conjunction','two'),(branch,conjunction,two)):
        group = orbit(v.astype(np.int8))
        if fingerprints(group)&exclude:
            continue
        exclude |= fingerprints(group)
        y = group[rng.permutation(len(group))[:128]]
        selected[key] = np.vstack([y,1-y])
    return selected


@torch.inference_mode()
def score(k,s,tests):
    folder = ROOT/f'{k}-{s}'
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/'result.json'
    if file.exists():
        return
    if k in KINDS:
        m = Axis(k)
        m.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
        m.to(next(iter(tests.values()))[0].device).eval().requires_grad_(False)
    else:
        m = load(k,s)
    before = [v.clone() for v in m.state_dict().values()]
    result = {name:probe(m,e,36001+i) for i,(name,e) in enumerate(tests.items())}
    assert all(torch.equal(a,b) for a,b in zip(before,m.state_dict().values()))
    file.write_text(json.dumps(result,separators=(',',':')))


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv or '--score' in sys.argv:
        bank = augmented()
    if '--train' in sys.argv:
        for s in SEEDS:
            for k in KINDS:
                train(k,s,bank,ROOT,Axis)
    arms = KINDS+('cube','expert','pooled','transformer')
    if '--score' in sys.argv:
        new = axis_tests(bank)
        print({k:len(v) for k,v in new.items()},flush=True)
        old,_ = fresh(bank)
        tasks = {**new,**{k:old[k] for k in ('familiar','parity5','mux','majority','noise')}}
        e = {k:episodes(v,37001+i) for i,(k,v) in enumerate(tasks.items())}
        for s in SEEDS:
            for k in arms:
                score(k,s,e)
    for k in arms:
        rows = [json.loads((ROOT/f'{k}-{s}'/'result.json').read_text()) for s in SEEDS]
        print(k)
        for name in rows[0]:
            print(name,np.round([np.mean([r[name][a] for r in rows])*100/32
                                 for a in ('true','shell','random')],2),
                  round(float(np.mean([np.array(r[name]['true'])==32 for r in rows]))*100,2))

