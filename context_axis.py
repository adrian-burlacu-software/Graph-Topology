"""Retain separate evidence for each input coordinate through a shared nonlinear layer."""
import torch
from torch import nn
from context_train import Learned,mixed,frozen,train
from context_eval import suite,evaluate
from context_selector import run

SEEDS = (2801,2802,2803)
ARMS = ('axis','pooled')


class Axis(Learned):
    def __init__(self,k):
        super().__init__()
        self.pool = k=='pooled'
        self.axis = nn.Sequential(nn.Linear(24,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.mix[0] = nn.Linear(25,64)

    def forward(self,x,y,q):
        i,j = self.pairs.unbind()
        values = self.value(torch.stack([y[:,i],y[:,j]],-1))
        att = self.attention(x,q)
        summary = att@values
        centers = (x[:,i]+x[:,j])/2
        weighted = (centers.unsqueeze(-1)*values.unsqueeze(2)).flatten(2)
        aligned = (att@weighted).unflatten(2,(6,12))*q[:,None,:,None]
        if self.pool:
            aligned = aligned.mean(2,keepdim=True).expand_as(aligned)
        features = self.axis(torch.cat([aligned,summary.unsqueeze(2).expand_as(aligned)],3)).mean(2)
        gate,logit = self.mix(torch.cat([summary,features,y[:,:,None]],-1)).unbind(-1)
        return (gate.softmax(1)*logit).sum(1)


def load(k,s):
    return frozen(k,s,Axis)


if __name__=='__main__':
    torch.set_num_threads(2)
    tables = mixed()
    for s in SEEDS:
        for k in ARMS:
            train(k,s,tables,builder=Axis)
    run(ARMS,SEEDS,load,93000)
    evaluate(ARMS,SEEDS,load,suite(94000))

