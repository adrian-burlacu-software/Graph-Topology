"""Separate accuracy on isolated operations from accuracy composing them."""
import json
from pathlib import Path
import sys
import torch
from linked import exhaustive, HIDDEN
from linked_eval import rate, matched
from memory_run import model_for


def probes(x,y):
    # All here are test-only programs. Training never sees oracle intermediates.
    rows = torch.arange(len(x))
    a,c = x[:,3,1],x[:,4,1]
    first = x[:,[0,1,2,3,5]].clone()
    first[:,-1,1] = a
    second = x[:,[0,1,2,4,5]].clone()
    second[:,-1,1] = c
    index = (x[:,:3,1]==a[:,None]).long().argmax(1)
    second[rows,index,2] = y[rows,a]
    full = x.clone()
    full[:,-1,1] = c
    # Change B and compensate A so that A after link one is identical.
    flip,_,_ = matched(x)
    compensated = full[flip].clone()
    compensated[rows,index,2] ^= torch.where(x[:,3,2]==4,1,2)
    return first,second,full,compensated


@torch.no_grad()
def score(path):
    model = model_for(path.name.split('-')[0])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    x,y = exhaustive(HIDDEN)
    rows = torch.arange(len(x))
    a,c = x[:,3,1],x[:,4,1]

    def predict(z):
        return torch.cat([model(b.to(device)).argmax(1).cpu() for b in z.split(256)])

    first,second,full,compensated = map(predict,probes(x,y))
    both = (first==y[rows,a]) & (second==y[rows,c])
    correct = full==y[rows,c]
    stats = dict(first=rate(first==y[rows,a]),second=rate(second==y[rows,c]),
                 both=rate(both),full_given_both=rate(correct[both]),
                 lost=rate(both & ~correct),compensated_agreement=rate(full==compensated))
    (path/'probe.json').write_text(json.dumps(stats,indent=2))


if __name__ == '__main__':
    root = Path('links')
    if '--score' in sys.argv:
        for path in sorted(root.glob('*/model.pt')):
            score(path.parent)
    for name in ['signed','gru','transformer']:
        data = [json.loads(p.read_text()) for p in sorted(root.glob(name+'-*/probe.json'))]
        print(name,{k:round(sum(d[k] for d in data)*100/len(data),2) for k in data[0]})

