"""Compile under write-order and register permutation symmetries."""
import json
import sys
import torch
from linked import PERMS
from skip import ROOT, alphabet
from skip_cache import code
from skip_eval import compile_gate
from timing import Engine, DEVICE, SEEDS, streams


@torch.no_grad()
def ballots(e,device):
    values, ops = alphabet(device)
    v = values.repeat_interleave(18,0)
    op = ops.repeat(64,1)
    votes = []
    for rename in torch.tensor(PERMS,device=device):
        event = torch.stack((rename[op[:,0]],rename[op[:,1]],op[:,2]),1)
        orders = []
        for order in torch.tensor(PERMS,device=device):
            h = e.model.start.expand(len(v),-1)
            for reg in order:
                h = e.step(h,e.rules[0,rename[reg],v[:,reg]])
            pred = e.logits(e.update(h,event)).argmax(-1)[:,rename]
            orders.append(pred[:,0]*16+pred[:,1]*4+pred[:,2])
        votes.append(torch.stack(orders))
    return torch.stack(votes)


def plurality(rows):
    # First ballot breaks ties among joint modes.
    rows = rows.flatten(0,-2)
    counts = torch.zeros(rows.size(1),64,dtype=torch.long,device=rows.device)
    counts.scatter_add_(1,rows.T,torch.ones_like(rows.T))
    index = counts.gather(1,rows.T).argmax(1)
    return rows.T.gather(1,index[:,None]).flatten()


def tables(votes):
    return dict(canonical=votes[0,0],order=plurality(votes[0]),
                rename=plurality(votes[:,0]),both=plurality(votes))


def audit(device):
    # Ground truth is confined to scoring already compiled tables.
    values, ops = alphabet(device)
    v = values.repeat_interleave(18,0)
    src,dst,k = ops.repeat(64,1).T
    i = torch.arange(len(v),device=device)
    v[i,dst] ^= ((v[i,src] >> (k==5).long()) & 1) << (k!=4).long()
    return v[:,0]*16+v[:,1]*4+v[:,2]


def initial(x):
    v = torch.zeros_like(x[:,:3,2])
    v.scatter_(1,x[:,:3,1],x[:,:3,2])
    return v[:,0]*16+v[:,1]*4+v[:,2]


def iterate(state,ops,table):
    for op in ops.unbind():
        state = table.index_select(0,state*18+op)
    return state


@torch.no_grad()
def measure(seed,file):
    e = Engine(seed)
    votes = ballots(e,DEVICE)
    policies = tables(votes)
    target = audit(DEVICE)
    values = alphabet(DEVICE)[0]
    mapping = compile_gate([],DEVICE)[1]
    result = {k:dict(errors=(t!=target).nonzero().flatten().tolist(),
                     changes=int((t!=policies['canonical']).sum())) for k,t in policies.items()}
    result['original'] = {}
    for d in (64,128,1024):
        x,y = streams(2048,d,995000+d)
        x,y = x.to(DEVICE),y.to(DEVICE)
        ops = mapping[tuple(x[:,3:-1].permute(2,0,1))].T.contiguous()
        first = code(e,e.update(e.init(x),x[:,3]))
        base = iterate(first,ops[1:],policies['canonical'])
        result['original'][d] = int((values[base]==y).all(1).sum())
        for name,t in policies.items():
            state = iterate(initial(x),ops,t)
            result[name][d] = int((values[state]==y).all(1).sum())
    file.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    for s in SEEDS:
        file = ROOT/str(s)/'votes.json'
        if '--score' in sys.argv and not file.exists():
            measure(s,file)
        row = json.loads(file.read_text())
        print(s,[(p,len(v.get('errors',[])),v['128'],v['1024']) for p,v in row.items()],flush=True)

