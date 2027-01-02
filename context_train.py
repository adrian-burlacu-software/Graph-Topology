"""Learn scalar pair comparisons from query supervision alone."""
import numpy as np
import torch
from torch import nn
from relation_train import train,build,ROOT,DEVICE
from relation_kernel import Kernel
from relation_data import bank,unique

SEEDS = (2601,2602,2603)
ARMS = ('ctxlearn','ctxfixed','ctxtransformer')


def conditional(seed,n,kind):
    rng = np.random.default_rng(seed)
    ids = np.arange(64)
    a,b,c,d,e,f = (1<<rng.random((n,6)).argsort(1)).T[:,:,None]
    if kind=='local':
        change = np.where(ids&a,b,c)
    elif kind=='parity':
        change = np.where(((ids&a)>0)^((ids&d)>0),b,c)
    elif kind=='four':
        change = np.where(ids&a,np.where(ids&d,b,c),np.where(ids&d,e,f))
    else:
        raise ValueError(kind)
    p = ids^change
    sign = rng.integers(2,size=n,dtype=np.int8)
    raw = rng.integers(2,size=p.shape,dtype=np.int8)
    y = np.take_along_axis(raw,np.minimum(ids,p),1)^((ids>p)*sign[:,None])
    return y,p,sign


def mixed():
    out = unique(np.vstack([bank()[:16384],conditional(88001,16500,'local')[0]]),True)[:32768]
    assert len(out)==32768
    return out


class Learned(Kernel):
    def __init__(self):
        super().__init__('narrow')
        del self.proj,self.bias
        # A symmetric binary input pair has three unordered values.
        # No two categories are tied or initially preferred.
        self.distance = nn.Parameter(torch.full((3,),1.5))
        self.register_buffer('basis',torch.eye(3))

    def attention(self,x,q):
        i,j = self.pairs.unbind()
        a,b,c = (-self.distance.exp()).unbind()
        z = a*0
        score = torch.stack([z,a,b,a,z,c,b,c,z]).view(3,3)
        key = ((x[:,i]+x[:,j])/2+1).long()
        query = ((x+q[:,None])/2+1).long()
        return (score[query].flatten(2)@self.basis[key].flatten(2).transpose(1,2)).exp()


def create(k):
    if k=='ctxlearn':
        return Learned()
    if k=='ctxfixed':
        return Kernel('narrow')
    if k=='ctxtransformer':
        return build('transformer')
    raise ValueError(k)


def frozen(k,s,builder=create):
    m = builder(k)
    m.load_state_dict(torch.load(ROOT/f'{k}-{s}'/'model.pt',map_location='cpu',weights_only=True))
    return m.to(DEVICE).eval().requires_grad_(False)


if __name__=='__main__':
    torch.set_num_threads(2)
    tables = mixed()
    for s in SEEDS:
        for k in ARMS:
            train(k,s,tables,builder=create)

