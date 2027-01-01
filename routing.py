"""Two opaque commands with a held-out three-way composition."""
import itertools
from pathlib import Path
import json
import time
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path('routing_runs')
SEEDS = range(901,906)
ARMS = ('transformer','gru','shared','expert','nonlinear','oracle')
VOCAB = torch.tensor([[7,2,4],[1,8,3],[5,0,6]])


def commands(held):
    return torch.tensor([(a,b,k) for a,b,k in itertools.product(range(3),repeat=3)
                         if a!=b and ((a+b)%3==k)==held])


def encode(ops):
    return F.one_hot(VOCAB[torch.arange(3),ops],9).sum(-2).float()


def cases(pattern):
    init = torch.tensor(list(itertools.product(range(2),repeat=3)))
    choices = [commands(c=='H') for c in pattern]
    ids = torch.cartesian_prod(torch.arange(8),*[torch.arange(len(v)) for v in choices])
    ops = torch.stack([v[ids[:,i+1]] for i,v in enumerate(choices)],1)
    x = torch.zeros(len(ids),len(pattern)+1,12)
    y = init[ids[:,0]]
    x[:,0,:3] = y
    x[:,1:,3:] = encode(ops)
    rows = torch.arange(len(y))
    for op in ops.unbind(1):
        a,b,k = op.T
        src = y[rows,a]
        y[rows,b] = torch.where(k==0,src,src ^ y[rows,b] ^ (k==2).long())
    return x,y.float(),ops


class Ordinary(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind=='gru':
            self.net = nn.GRU(12,24,batch_first=True)
            self.out = nn.Linear(24,3)
        else:
            layer = nn.TransformerEncoderLayer(12,3,24,dropout=0.,activation='gelu',batch_first=True)
            self.net = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
            self.pos = nn.Parameter(torch.randn(1,3,12)*.2)
            self.proj = nn.Linear(12,12)
            self.out = nn.Linear(12,3)

    def forward(self,x,labels=None):
        h = self.net(x)[0] if self.kind=='gru' else self.net(self.proj(x)+self.pos[:,:x.size(1)])
        return self.out(h[:,-1]).sigmoid()


class Controller(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind=='nonlinear':
            self.route = nn.Sequential(nn.Linear(9,24),nn.Tanh(),nn.Linear(24,9))
        elif kind!='oracle':
            self.route = nn.Linear(9,9)
        if kind=='shared':
            self.cell = nn.Sequential(nn.Linear(5,384),nn.Tanh(),nn.Linear(384,1))
        else:
            width = 186 if kind=='nonlinear' else 216
            self.cell = nn.ModuleList([nn.Sequential(nn.Linear(2,width),nn.Tanh(),nn.Linear(width,1))
                                       for _ in range(3)])

    def gates(self,cues,labels):
        if self.kind=='oracle':
            return F.one_hot(labels,3).float()
        return self.route(cues).unflatten(-1,(3,3)).softmax(-1)

    def forward(self,x,labels=None,alter=None):
        h = x[:,0,:3]
        gates = self.gates(x[:,1:,3:],labels)
        for g in gates.unbind(1):
            src,dst,op = g.unbind(1)
            if alter=='uniform':
                op = torch.full_like(op,1/3)
            if alter=='swap':
                src,dst = dst,src
            if alter=='hard':
                src,dst,op = [F.one_hot(z.argmax(-1),3).float() for z in (src,dst,op)]
            pair = torch.stack([(h*src).sum(1),(h*dst).sum(1)],1)
            if self.kind=='shared':
                value = self.cell(torch.cat([pair,op],1)).sigmoid()
            else:
                value = (torch.cat([m(pair) for m in self.cell],1).sigmoid()*op).sum(1,keepdim=True)
            h = h+(value-h)*dst
        return h


def build(kind):
    return Ordinary(kind) if kind in ('gru','transformer') else Controller(kind)


def train(kind,seed,root=ROOT,builder=build,prefix=None,dataset=None):
    folder = root/f'{kind}-{seed}'
    if (folder/'model.pt').exists():
        return
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    model = builder(kind)
    x,y,ops = cases('FF') if dataset is None else dataset
    if prefix is not None:
        pseudo = prefix(x,y)
    indices = torch.randint(len(y),(1200,128),generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.006)
    curve = []
    start = time.perf_counter()
    for i,idx in enumerate(indices):
        if i==1000:
            optimizer.param_groups[0]['lr'] = .001
        if prefix is not None and i<400:
            p = model(x[idx,:2])
            label = pseudo[idx]
        else:
            p = model(x[idx],ops[idx] if kind=='oracle' else None)
            label = y[idx]
        loss = F.binary_cross_entropy(p.clamp(1e-7,1-1e-7),label)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        curve.append(loss.item())
    config = dict(seconds=time.perf_counter()-start,params=sum(p.numel() for p in model.parameters()),
                  loss=float(np.mean(curve[-50:])),torch=str(torch.__version__))
    np.savetxt(folder/'curve.csv',curve)
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    torch.save(model.state_dict(),folder/'model.pt')


if __name__=='__main__':
    torch.set_num_threads(1)
    for seed in SEEDS:
        for kind in ARMS:
            if '--train' in sys.argv:
                train(kind,seed)
                print(seed,kind,flush=True)



