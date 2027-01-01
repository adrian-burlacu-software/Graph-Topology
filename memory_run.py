"""Train delayed recall models with matched examples and final-answer loss."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from delayed import training_batch
from models import build


def model_for(name):
    if name in ('signed','gru','transformer','two'):
        return build(name)
    raise ValueError(name)


def train(name,seed,root,steps,lr,batch_fn=training_batch,objective=None,mode=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    path = Path(root)/f'{name}-{seed}'
    path.mkdir(parents=True,exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model_for(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    curve = []
    for i in range(steps):
        x,y = batch_fn(rng,256,i)
        x,y = x.to(device),y.to(device)
        optimizer.zero_grad(set_to_none=True)
        if objective is None:
            z = model(x)
            loss = torch.nn.functional.cross_entropy(z,y)
        else:
            z,y,loss = objective(model,x,y,mode)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        curve.append(torch.stack([loss.detach(),(z.argmax(1)==y).float().mean(),norm]))
        if (i+1)%500==0:
            print(name,seed,i+1,torch.stack(curve[-100:]).mean(0).tolist(),flush=True)
    curve = torch.stack(curve).cpu().numpy()
    assert np.isfinite(curve).all()
    cfg = dict(mode=mode,task=batch_fn.__module__,name=name,seed=seed,steps=steps,lr=lr,batch=256,device=device,
               params=sum(p.numel() for p in model.parameters()),seconds=time.perf_counter()-start,
               last100=float(curve[-100:,1].mean()),torch=str(torch.__version__),numpy=np.__version__)
    if device=='cuda':
        cfg.update(gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated())
    np.savetxt(path/'curve.csv',curve,delimiter=',',header='loss,accuracy,grad_norm',comments='')
    (path/'config.json').write_text(json.dumps(cfg,indent=2))
    torch.save(model.state_dict(),path/'model.pt')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',default=['signed','gru','transformer'])
    p.add_argument('--seeds',type=int,nargs='+',default=[201,202,203])
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--root',default='memory')
    args = p.parse_args()
    for seed in args.seeds:
        for name in args.models:
            train(name,seed,args.root,args.steps,args.lr)




