"""Use other observed answers as leave-one-out probes for candidate reliability."""
import json
import numpy as np
import torch
from context_order import SEEDS,load
from context_train import ROOT
from context_one import make


def raw(m,x,y,q,probes=8):
    # Evaluate query and probe candidates with one shared bank of pair values.
    b,n,_ = x.shape
    i,j = torch.triu_indices(n,n,1,device=x.device)
    queries = torch.cat([q[:,None],x[:,:probes]],1)
    ids = torch.arange(-1,probes,device=x.device)
    allow = (ids[:,None]!=i)&(ids[:,None]!=j)
    values = m.value(torch.stack([y[:,i],y[:,j]],-1))
    a,c,d = (-m.distance.exp()).unbind()
    z = a*0
    score = torch.stack([z,a,c,a,z,d,c,d,z]).view(3,3)
    key = ((x[:,i]+x[:,j])/2+1).long()
    cand = ((x[:,None]+queries[:,:,None])/2+1).long()
    weights = (score[cand].flatten(3).flatten(1,2)@m.basis[key].flatten(2).transpose(1,2))
    weights = weights.view(b,probes+1,n,-1).exp_().mul_(allow[None,:,None])
    summary = weights.flatten(1,2)@values
    gate,logit = m.mix(torch.cat([summary.view(b,probes+1,n,12),
                                 y[:,None,:,None].expand(-1,probes+1,-1,-1)],3)).unbind(-1)
    return gate[:,0],logit[:,0],(logit[:,1:]*y[:,:probes,None]/2).tanh()


def features(m,x,y,q,probes=8):
    gate,logit,agreement = raw(m,x,y,q,probes)
    b,n,_ = x.shape
    queries = torch.cat([q[:,None],x[:,:probes]],1)
    ids = torch.arange(-1,probes,device=x.device)
    # Product features are a supplied alignment bias. No partner indices are used.
    relation = queries[:,:,None]*x[:,None]
    sim = relation[:,0]@relation[:,1:].flatten(1,2).transpose(1,2)
    valid = ids[1:,None]!=torch.arange(n,device=x.device)
    att = (sim.view(b,n,probes,n)*4).masked_fill(~valid,-torch.inf).softmax(-1)

    reliability = (att*agreement[:,None]).sum(-1)
    return gate,logit,reliability


def predict(g,v,r,mode):
    if mode=='base':
        return (g.softmax(1)*v).sum(1)
    if mode=='roll':
        r = r.roll(1,1)
    return ((g+r.sum(2)).softmax(1)*v).sum(1)


@torch.inference_mode()
def evaluate(m,b,probes):
    x,q,t,ys = b
    scores = {}
    for y in ys:
        chunks = [features(m,*chunk,probes) for chunk in zip(x.split(16),y.split(16),q.split(16))]
        args = [torch.cat(a) for a in zip(*chunks)]
        for mode in ('base','aligned','roll'):
            scores.setdefault(mode,[]).append(predict(*args,mode)>=0)
    out = {}
    for mode,(base,twin,other) in scores.items():
        good = base==(t>0)
        out[mode] = [int(a.sum()) for a in (good,twin!=(t>0),good&(base!=twin),base!=twin,base!=other)]
    return dict(n=len(t),probes=probes,correct_exception_both_flip_placebo=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    b = make(117000,1024)
    for s in SEEDS:
        row = evaluate(load('ordered',s),b,8)
        (ROOT/f'ordered-{s}'/'cross.json').write_text(json.dumps(row,indent=2))
        print(s,row,flush=True)

