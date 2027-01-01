"""Paired end-to-end latent transitions, with a separate graph transfer audit."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from discover import CODE
from audit_symmetry import scrambled
from discover_graph import learn_graph
from discover_symmetry import predict
from discover_transfer import score_predictions

ROOT = Path('discovery_neural')


class Neural(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind=='expert':
            self.router = nn.Linear(9,12)
            self.bank = nn.Parameter(torch.randn(12,8,8)*.1)
        elif kind=='shared':
            self.net = nn.Sequential(nn.Linear(9,12),nn.Tanh(),nn.Linear(12,64))
        else:
            self.bank = nn.Parameter(torch.randn(12,8,8)*.1)

    def forward(self,cues):
        if self.kind=='shared':
            logits = self.net(cues).view(-1,8,8)
        elif self.kind=='expert':
            logits = (self.router(cues).softmax(1)@self.bank.flatten(1)).reshape(-1,8,8)
        else:
            logits = self.bank
        return logits.softmax(-1)


def fit(seed,world,kind,aux=False,discrete=False):
    folder = (Path('discovery_discrete') if discrete else Path('discovery_assoc') if aux else ROOT)/f'{world}-{kind}-{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/'result.json'
    if file.exists():
        return
    torch.manual_seed(seed)
    x,y,held = scrambled(seed,world)
    cues,idx = np.unique(x[:,1:,3:].reshape(-1,9),axis=0,return_inverse=True)
    first,second = idx.reshape(-1,2).T
    target = torch.empty(12,12,8,dtype=torch.long)
    target[first,second,x[:,0,:3]@CODE] = torch.tensor(y@CODE)
    c = torch.tensor(cues,dtype=torch.float32)
    model = Neural(kind)
    opt = torch.optim.AdamW(model.parameters(),lr=.04)
    if aux:
        suffix = F.one_hot(target,8).float().permute(2,0,1,3).reshape(8,-1)
    start = time.perf_counter()
    if discrete:
        from discover_constraints import constrain
        allowed = torch.tensor(constrain(target.numpy()))
    for _ in range(800):
        p = model(c)
        both = p[:,None]@p[None,:]
        loss = -both.gather(-1,target[...,None]).clamp_min(1e-12).log().mean()
        if aux:
            # Dimensions: first command, start, middle command, last command, output.
            left = (p.reshape(-1,8)@suffix).view(12,8,12,12,8)
            right = p[:,target].permute(1,3,2,0,4)
            loss = loss + 4*(left-right).square().sum(-1).mean()
        if discrete:
            loss = loss-(p*allowed).sum(-1).clamp_min(1e-12).log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    seconds = time.perf_counter()-start
    torch.save(model.state_dict(),folder/'model.pt')
    with torch.no_grad():
        p = model(c)
        maps = p.argmax(-1).numpy()
        ff = int(((p[:,None]@p[None,:]).argmax(-1)==target).sum())
        hard = int((maps[:,maps].transpose(1,0,2)==target.numpy()).sum())
        result = dict(seed=seed,params=sum(v.numel() for v in model.parameters()),
                      seconds=seconds,ff=ff,hard=hard)
        if discrete:
            result['unique'] = int((allowed.sum(-1)==1).sum())
        if kind!='lookup':
            direct = model(torch.tensor(np.array(list(held)),dtype=torch.float32)).argmax(-1).numpy()
            result['direct'] = score_predictions(held,dict(zip(held,direct)))
        rules = learn_graph(cues,maps,True)
        result['graph'] = score_predictions(held,{h:predict(rules,h) for h in held})
        # Independent audit only after all predictions.
        from discover_partial import complete
        observed,ref,_ = complete(x,y)
        assert np.array_equal(observed,cues) and len(ref)==1
        result['known'] = int((maps==ref[0]).sum())
        file.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    for world in ('original','mixed','generated'):
        for kind in ('lookup','shared','expert'):
            rows = []
            for s in range(21001,21006):
                if '--train' in sys.argv:
                    fit(s,world,kind)
                rows.append(json.loads((ROOT/f'{world}-{kind}-{s}'/'result.json').read_text()))
            print(world,kind,rows[0]['params'],round(np.mean([r['seconds'] for r in rows]),3),
                  [sum(r[key] for r in rows) for key in ('ff','hard','known')],
                  [sum(r.get(k,{}).get('pairs',0) for r in rows) for k in ('direct','graph')],
                  [r['known'] for r in rows],flush=True)



