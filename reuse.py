"""Within-state consistency using the existing linked-program batches."""
import argparse
import torch
from linked import sample
from memory_run import train


def batch(rng,n,i):
    depth = i % (1+min(4,i//500))
    x,final = sample(rng,n,depth)
    initial = torch.zeros_like(final).scatter(1,x[:,:3,1],x[:,:3,2])
    ids = torch.cat([initial,final]) @ torch.tensor([16,4,1])
    target = final[torch.arange(n),x[:,-1,1]]
    # Group membership is training-only supervision. No IDs enter the model.
    return x,torch.stack([target,ids[:n],ids[n:]],1)


def trajectory(model,x):
    if hasattr(model,'trajectory'):
        return model.trajectory(x)
    return model.cell(model.features(x))[0]


def variance(h,ids):
    weights = (ids[:,None] == torch.arange(64,device=h.device)).to(h.dtype)
    means = (weights.T @ h)/weights.sum(0).clamp_min(1)[:,None]
    return (h-weights @ means).square().mean()


def objective(model,x,labels,mode):
    states = trajectory(model,x)
    z = model.out(states[:,-1])
    target = labels[:,0]
    h = states[:,2]
    ids = labels[:,1]
    if mode=='aligned':
        h = torch.cat([h,states[:,-2]])
        ids = torch.cat([ids,labels[:,2]])
    loss = torch.nn.functional.cross_entropy(z,target)
    if mode!='plain':
        loss = loss + variance(h,ids)
    return z,target,loss


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode',choices=['aligned','writes','plain'],default='aligned')
    p.add_argument('--models',nargs='+',choices=['signed','gru','two'],default=['signed','gru'])
    p.add_argument('--seeds',type=int,nargs='+',default=[301,302,303])
    args = p.parse_args()
    for seed in args.seeds:
        for name in args.models:
            train(name,seed,args.mode,4000,.006,batch,objective,args.mode)


