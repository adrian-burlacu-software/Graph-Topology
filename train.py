import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from models import build
from task import batch


def train(name, seed, steps, size, device, root):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    path = Path(root) / f'{name}-{seed}'
    path.mkdir(parents=True, exist_ok=True)
    model = build(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    meta = dict(name=name, seed=seed, steps=steps, size=size, lr=.003,
                params=sum(p.numel() for p in model.parameters()),
                torch=str(torch.__version__), numpy=np.__version__, device=device)
    if device == 'cuda':
        meta['gpu'] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    curve = []
    for i in range(steps):
        depth = 1 + (i % min(4, 1 + i // max(1, steps//8)))
        x, y, _ = batch(rng, size, depth)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        curve.append(torch.stack([loss.detach(), (logits.argmax(1)==y).float().mean(), norm]))
        if (i+1) % 500 == 0 or i+1 == steps:
            print(name, seed, i+1, torch.stack(curve[-100:]).mean(0).tolist(), flush=True)
    values = torch.stack(curve).cpu().numpy()
    meta['seconds'] = time.perf_counter()-start
    if device == 'cuda':
        meta['peak_bytes'] = torch.cuda.max_memory_allocated()
    np.savetxt(path/'curve.csv', values, delimiter=',', header='loss,accuracy,grad_norm', comments='')
    (path/'config.json').write_text(json.dumps(meta, indent=2))
    torch.save(model.state_dict(), path/'model.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--seeds', type=int, nargs='+', default=[11,22,33])
    p.add_argument('--models', nargs='+', choices=['norm','signed','sharpen','gru','gated','transition','transformer','overwrite'],
                   default=['transition','transformer','overwrite'])
    p.add_argument('--root', default='runs')
    args = p.parse_args()
    for seed in args.seeds:
        for name in args.models:
            train(name, seed, args.steps, args.size,
                  'cuda' if torch.cuda.is_available() else 'cpu', args.root)



