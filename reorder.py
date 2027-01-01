"""Preserve local histories but change the global event order or address names."""
from pathlib import Path
import json
import torch
import numpy as np
from delayed import streams
from memory_eval import queries
from memory_run import model_for


def alternatives(x):
    # Stable sort by address groups each local history without changing it.
    grouped = x.clone()
    order = x[:,:-1,1].argsort(dim=1,stable=True)
    grouped[:,:-1] = torch.gather(x[:,:-1],1,order[:,:,None].expand(-1,-1,3))
    renamed = x.clone()
    renamed[:,:,1] = (renamed[:,:,1]+1)%3
    return grouped,renamed


@torch.no_grad()
def score(path):
    model = model_for(path.name.split('-')[0])
    model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()

    def predict(x):
        return torch.cat([model(b.to(device)).argmax(1).cpu()
                          for b in queries(x).split(256)]).reshape(-1,3)

    x,y = streams(np.random.default_rng(143002),4096,4,'new',2)
    grouped,renamed = alternatives(x)
    original = predict(x)
    results = {}
    for key,p in [('grouped',predict(grouped)),('renamed',predict(renamed).roll(-1,1))]:
        results[key] = dict(complete=(p==y).all(1).float().mean().item(),
                            same=(p==original).all(1).float().mean().item())
    (path/'order.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    import sys
    root = Path('delayed_confirm')
    if '--score' in sys.argv:
        for path in sorted(root.glob('*/model.pt')):
            score(path.parent)
    for name in ['signed','gru','transformer']:
        data = [json.loads(p.read_text()) for p in sorted(root.glob(name+'-*/order.json'))]
        for k in data[0]:
            print(name,k,*(round(np.mean([d[k][m] for d in data])*100,2)
                           for m in ['complete','same']))

