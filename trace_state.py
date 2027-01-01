"""Trace distinguishability of two valid corrections through matched prefixes."""
from pathlib import Path
import sys
import torch
from evaluate import cases
from models import build


@torch.no_grad()
def trace(model, name):
    x, _, c, *_ = cases(4, True, 2048)
    both = torch.cat([x,c])
    if name == 'gru':
        states = model.cell(model.features(both))[0]
        distance = lambda a,b: (a-b).norm(dim=-1)
    else:
        if hasattr(model, 'trajectory'):
            states = model.trajectory(both)
        else:
            matrices = model.rules(model.features(both)).unflatten(-1,(12,12)).softmax(-1)
            h = model.start.softmax(-1).expand(len(both), -1)
            history = []
            for m in matrices.unbind(1):
                h = (h[:,None] @ m).squeeze(1)
                history.append(h)
            states = torch.stack(history,1)
        distance = lambda a,b: (a-b).abs().sum(-1)/2
    pos = (x[:,:,0]==x[:,:,1]).nonzero()[:,1].view(len(x),6)
    diffs = distance(*states.chunk(2)).gather(1,pos[:,1:])
    return diffs.mean(0).tolist()


if __name__ == '__main__':
    torch.set_num_threads(2)
    root = Path(sys.argv[1] if len(sys.argv)>1 else 'runs')
    for name in ['transition','gru']:
        for p in sorted(root.glob(name+'-*/model.pt')):
            model = build(name)
            model.load_state_dict(torch.load(p, map_location='cpu',weights_only=True))
            print(p.parent.name, *[round(v,5) for v in trace(model.eval(), name)])

