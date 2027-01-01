"""Select on familiar validation histories only, then retrain fresh models."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from delayed import streams
from memory_eval import queries
from memory_run import train,model_for


@torch.no_grad()
def select():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = {}
    for name in ('signed','gru','transformer'):
        scores = {}
        for folder in ('tune_low','memory','tune_high'):
            path = Path(folder)/f'{name}-201'
            cfg = json.loads((path/'config.json').read_text())
            model = model_for(name)
            model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
            model.to(device).eval()
            hits = []
            for d in range(1,5):
                x,y = streams(np.random.default_rng(501000+d),2048,d)
                p = torch.cat([model(b.to(device)).argmax(1).cpu()
                               for b in queries(x).split(256)]).reshape(-1,3)
                hits.append((p==y).all(1).float().mean().item())
            scores[str(cfg['lr'])] = hits
        best = max(scores,key=lambda key: np.mean(scores[key]))
        results[name] = dict(scores=scores,lr=float(best))
    Path('selection.json').write_text(json.dumps(results,indent=2))
    print(results,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    args = parser.parse_args()
    select()
    if args.train:
        selection = json.loads(Path('selection.json').read_text())
        for seed in range(211,214):
            for name,cfg in selection.items():
                train(name,seed,'delayed_confirm',3000,cfg['lr'])

