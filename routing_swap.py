"""Interchange inferred and true controller or transition for causal diagnosis."""
import itertools
from pathlib import Path
import json
import sys
import torch
from torch.nn import functional as F
import routing_attention
import routing_marginal
from routing import cases, commands, encode


@torch.inference_mode()
def audit(model):
    train = commands(False)
    learned = model.gates(encode(train),None)[:,2]
    # Break ties in hard matches using soft score. Never fit the mapping on held cues.
    def score(p):
        return (int((torch.tensor(p)[learned.argmax(1)]==train[:,2]).sum()),
                float(learned[:,torch.argsort(torch.tensor(p))].gather(1,train[:,2:]).sum()))
    perm = max(itertools.permutations(range(3)),key=score)
    inv = torch.argsort(torch.tensor(perm))
    result = dict(permutation=perm)
    for pattern in ('F','H','HH','HHHH'):
        x,y,ops = cases(pattern)
        gates = model.gates(x[:,1:,3:],None)
        def run(mode):
            h = x[:,0,:3]
            for g,cmd in zip(gates.unbind(1),ops.unbind(1)):
                src,dst,op = g.unbind(1)
                a,b,k = F.one_hot(cmd,3).float().unbind(1)
                if mode in ('address','control','both'):
                    src,dst = a,b
                if mode in ('operation','control','both'):
                    op = k[:,torch.tensor(perm)]
                u,v = (src*h).sum(1),(dst*h).sum(1)
                pair = torch.stack([u,v],1)
                if mode in ('cell','both'):
                    xor = u+v-2*u*v
                    value = (torch.stack([u,xor,1-xor],1)*op[:,inv]).sum(1,keepdim=True)
                elif model.kind=='shared':
                    value = model.cell(torch.cat([pair,op],1)).sigmoid()
                else:
                    value = (torch.cat([m(pair) for m in model.cell],1).sigmoid()*op).sum(1,keepdim=True)
                h = h+dst*(value-h)
            return int(((h>.5)==y).all(1).sum())
        r = {key:run(key) for key in ('raw','address','operation','control','cell','both')}
        r['n'] = len(x)
        assert r['both']==len(x)
        assert r['raw']==int(((model(x)>.5)==y).all(1).sum())
        result[pattern] = r
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    for module in (routing_marginal,routing_attention):
        for kind in module.ARMS[:2]:
            rows = []
            for s in module.SEEDS:
                folder = module.ROOT/f'{kind}-{s}'
                file = folder/'swap.json'
                if '--score' in sys.argv and not file.exists():
                    model = module.builder(kind)
                    model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
                    file.write_text(json.dumps(audit(model.eval()),indent=2))
                rows.append(json.loads(file.read_text()))
            for pattern in ('F','H','HH','HHHH'):
                print(kind,pattern,[round(sum(20*r[pattern][p]/r[pattern]['n'] for r in rows),2)
                                   for p in ('raw','address','operation','control','cell','both')],flush=True)

