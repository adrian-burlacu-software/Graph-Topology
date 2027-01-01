"""Audit route identifiability on shuffled alphabets, splits and sparse observations."""
import itertools
import json
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F
from routing_induce import infer,identify


def data(seed,perm):
    rng = torch.Generator().manual_seed(seed)
    vocab = torch.randperm(9,generator=rng).view(3,3)
    ops = torch.tensor([(a,b,k) for a,b,k in itertools.product(range(3),repeat=3) if a!=b])
    held = ops[:,2]==torch.tensor(perm)[(ops[:,0]+ops[:,1])%3]
    triples = torch.tensor(list(itertools.product(range(2),repeat=3)))
    def split(commands):
        cues = F.one_hot(vocab[torch.arange(3),commands],9).sum(1).float()
        ids = torch.cartesian_prod(torch.arange(8),torch.arange(len(cues)),torch.arange(len(cues)))
        x = torch.zeros(len(ids),3,12)
        x[:,0,:3] = triples[ids[:,0]].float()
        x[:,1:,3:] = cues[ids[:,1:]]
        y = x[:,0,:3].long()
        for event in commands[ids[:,1:]].unbind(1):
            row = torch.arange(len(y))
            a,b,k = event.T
            src,dst = y[row,a],y[row,b]
            y[row,b] = torch.stack([src,src^dst,1-(src^dst)],1)[row,k]
        return x,y.float()
    return split(ops[~held]),split(ops[held])


def robust(x,y):
    # Score every local binary rule against the observed final bits.
    cue,cmd = x[:,1,3:].unique(dim=0,return_inverse=True)
    records = torch.tensor([(a,b,*bits) for a,b in itertools.permutations(range(3),2)
                            for bits in itertools.product(range(2),repeat=4)])
    a,b = records[:,:2].T
    before = x[:,0,:3].long()
    key = 2*before[:,a]+before[:,b]
    pred = records[:,2:][torch.arange(len(records)),key]
    # Subtract unchanged-slot loss, which is common to all candidates.
    cost = (pred!=y[:,b]).float()-(before[:,b]!=y[:,b]).float()
    scores = torch.zeros(len(cue),len(records)).index_add_(0,cmd,cost)
    if not ((scores==scores.amin(1,keepdim=True)).sum(1)==1).all():
        raise ValueError('Tied local rule')
    return identify(cue,records[scores.argmin(1)])


def decode(x,w,functions):
    h = x[:,0,:3].long()
    rows = torch.arange(len(h))
    for cues in x[:,1:,3:].unbind(1):
        a,b,k = (cues@w.T).view(-1,3,3).argmax(-1).T
        h[rows,b] = functions[k,2*h[rows,a]+h[rows,b]]
    return h


def study():
    folder = Path('routing_stress')
    folder.mkdir(exist_ok=True)
    for i,perm in enumerate(itertools.permutations(range(3))):
        file = folder/f'split{i}.json'
        if '--score' in sys.argv and not file.exists():
            records = []
            for j in range(10):
                seed = 12001+i*10+j
                (x,y),(test,target) = data(seed,perm)
                idx = torch.randperm(len(x),generator=torch.Generator().manual_seed(seed+500))
                for n in (192,384,576,768,960,1152):
                    for fn in (infer,robust):
                        r = dict(seed=seed,n=n,method=fn.__name__,split=perm)
                        start = time.perf_counter()
                        try:
                            w,f = fn(x[idx[:n]],y[idx[:n]])
                        except ValueError as exc:
                            r.update(reason=str(exc),correct=None)
                        else:
                            r['ms'] = 1000*(time.perf_counter()-start)
                            r['correct'] = int((decode(test,w,f)==target).all(1).sum())
                        records.append(r)
            file.write_text(json.dumps(records,indent=2))
    rows = sum([json.loads(f.read_text()) for f in folder.glob('split*.json')],[])
    for n in (192,384,576,768,960,1152):
        for method in ('infer','robust'):
            a = [r for r in rows if r['method']==method and r['n']==n]
            ok = [r for r in a if r['correct']!=None]
            print(n,method,len(ok),sum(r['correct']==288 for r in ok),
                  round(sum(r['ms'] for r in ok)/max(1,len(ok)),2))


if __name__=='__main__':
    torch.set_num_threads(1)
    study()

