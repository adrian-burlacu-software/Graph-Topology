"""Inspect the learned action of every possible unrelated event."""
from pathlib import Path
import torch
from models import build


@torch.no_grad()
def probe(path):
    model = build(path.parent.name.split('-')[0])
    model.load_state_dict(torch.load(path, map_location='cpu',weights_only=True))
    tokens = torch.cartesian_prod(torch.arange(3),torch.arange(3),torch.arange(8))
    z = model.rules(model.features(tokens))
    m = z[:,:144].reshape(-1,12,12).softmax(-1)
    if model.gated:
        g = z[:,144,None,None].sigmoid()
        m = g*m + (1-g)*torch.eye(12)
    noise = tokens[:,0]!=tokens[:,1]
    # Compare random products on all starting states. A shared permutation
    # preserves distinguishability even when the diagonal is zero.
    generator = torch.Generator().manual_seed(7)
    samples = torch.randint(16,(3,1024,12),generator=generator)
    matrices = m[noise].reshape(3,16,12,12)
    state = torch.eye(12)
    scores = []
    for i in range(12):
        state = state @ matrices[torch.arange(3)[:,None],samples[:,:,i]]
        if i in (3,11):
            a,b = torch.triu_indices(12,12,1)
            scores.append((state[:,:,a]-state[:,:,b]).abs().sum(-1).mean().item()/2)
    print(path.parent.name, *[round(v,5) for v in scores])


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name in ['transition','gated']:
        for p in sorted(Path('runs').glob(name+'-*/model.pt')):
            probe(p)

