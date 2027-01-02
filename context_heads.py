"""Do independent learned comparisons resolve the cost of ignoring context?"""
import torch
from torch import nn
from context_train import Learned,mixed,frozen,train
from context_eval import suite,evaluate

ARMS = ('dual','tied')
SEEDS = (2701,2702,2703)


class Heads(Learned):
    def __init__(self,k):
        super().__init__()
        self.tied = k=='tied'
        self.distance = nn.Parameter(self.distance.repeat(2,1))
        self.mix[0] = nn.Linear(25,64)

    def attention(self,x,q):
        i,j = self.pairs.unbind()
        d = self.distance
        if self.tied:
            d = d.mean(0).expand_as(d)
        a,b,c = (-d.exp()).unbind(1)
        z = a*0
        score = torch.stack([z,a,b,a,z,c,b,c,z],1).view(2,3,3)
        key = ((x[:,i]+x[:,j])/2+1).long()
        query = ((x+q[:,None])/2+1).long()
        scores = score[:,query].flatten(3).transpose(0,1).flatten(1,2)
        return (scores@self.basis[key].flatten(2).transpose(1,2)).exp()

    def forward(self,x,y,q):
        i,j = self.pairs.unbind()
        values = self.value(torch.stack([y[:,i],y[:,j]],-1))
        summary = self.attention(x,q)@values
        summary = torch.cat(summary.chunk(2,1),2)
        gate,logit = self.mix(torch.cat([summary,y[:,:,None]],-1)).unbind(-1)
        return (gate.softmax(1)*logit).sum(1)


def load(k,s):
    return frozen(k,s,Heads)


if __name__=='__main__':
    torch.set_num_threads(2)
    tables = mixed()
    for s in SEEDS:
        for k in ARMS:
            train(k,s,tables,builder=Heads)
    evaluate(ARMS,SEEDS,load,suite(90000))

