"""Paired ablation adding one irrelevant bit per training rule only."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
from meta_axis import Axis,augmented,train
from meta_replicate import SEEDS,DEVICE,evaluate,designs
from meta_reveal import pairs,trial

ROOT = Path('meta_seven')


class Seven(Axis):
    def __init__(self,kind):
        super().__init__(kind)
        self.powers = (1<<torch.arange(7)).float()
        self.other = torch.arange(128)[:,None]^(1<<torch.arange(7))
        self.edges = torch.nn.functional.one_hot(self.other.T,128).float().flatten(1)/7**.5

    def all_inputs(self,x,y):
        obs = y.new_zeros(len(x),128).scatter(1,self.index(x),y)
        adj = (self.weights(obs).transpose(1,2)@self.edges).view(-1,4,128,128)
        h = self.embed(torch.stack([obs,obs.abs()],-1))
        for layer,m in zip(self.layers,adj.unbind(1)):
            h = h+torch.nn.functional.silu(layer(torch.cat([h,m@h],-1)))
        return self.out(h).squeeze(-1)


def expanded():
    bits = ((np.arange(128)[:,None]>>np.arange(7))&1).astype(np.int8)
    y = augmented()
    rng = np.random.default_rng(41110)
    ignored = rng.integers(7,size=len(y))
    cols = np.stack([np.delete(np.arange(7),i) for i in range(7)])
    ids = (bits[:,cols]@(1<<np.arange(6))).T
    return bits,np.take_along_axis(y,ids[ignored],axis=1)


def transfer(seed):
    state = torch.load(ROOT/f'axis-{seed}'/'model.pt',map_location='cpu',weights_only=True)
    model = Axis('axis')
    with torch.no_grad():
        for name,p in model.named_parameters():
            p.copy_(state[name])
    return model.to(DEVICE).eval().requires_grad_(False)


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv:
        bits,bank = expanded()
        for s in SEEDS:
            train('axis',s,bank,ROOT,Seven,bits)
    if '--score' in sys.argv:
        d = designs()
        x,t = pairs()
        for s in SEEDS:
            folder = ROOT/f'axis-{s}'
            file = folder/'result.json'
            if file.exists():
                continue
            model = transfer(s)
            row = evaluate(model,d)
            result = {k:trial(model,x,t,k) for k in ('control','reveal')}
            result['standard'] = row['standard']
            file.write_text(json.dumps(result,separators=(',',':')))
    for s in SEEDS:
        row = json.loads((ROOT/f'axis-{s}'/'result.json').read_text())
        r = row['reveal']
        print(s,np.round([np.mean(row['standard'])/32,np.mean(np.array(row['standard'])==32),
              r['accuracy'],r['retained'],r['both'],r['strict'],*r['distance']],4))

