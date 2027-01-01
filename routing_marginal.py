"""Compare averaging before and after the conditional update."""
from pathlib import Path
import sys
import torch
from routing import Controller, train
from routing_eval import evaluate, report

ROOT = Path('marginal_runs')
ARMS = ('expert','shared','late_expert','late_shared')
SEEDS = range(911,916)


class Marginal(Controller):
    def forward(self,x,labels=None,alter=None):
        h = x[:,0,:3]
        gates = self.gates(x[:,1:,3:],labels)
        bits = h.new_tensor([[0,0],[0,1],[1,0],[1,1]])
        if self.kind=='shared':
            features = torch.cat([bits.repeat(3,1),torch.eye(3).repeat_interleave(4,0)],1)
            truth = self.cell(features).view(3,4).sigmoid()
        else:
            truth = torch.stack([m(bits).flatten() for m in self.cell]).sigmoid()
        for g in gates.unbind(1):
            src,dst,op = g.unbind(1)
            if alter=='uniform':
                op = torch.full_like(op,1/3)
            if alter=='swap':
                src,dst = dst,src
            if alter=='hard':
                src,dst,op = [torch.nn.functional.one_hot(z.argmax(-1),3).float() for z in (src,dst,op)]
            # Marginal source bit, keeping destination alternatives separate.
            # Bilinear expectation over binary inputs with independent marginals.
            a = (src*h).sum(1,keepdim=True)
            probs = torch.stack([(1-a)*(1-h),(1-a)*h,a*(1-h),a*h],2)
            value = (probs*(op@truth)[:,None,:]).sum(2)
            h = h+dst*(value-h)
        return h


def builder(kind):
    if kind.startswith('late_'):
        return Marginal(kind[5:])
    return Controller(kind)


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--train' in sys.argv:
        for seed in SEEDS:
            for kind in ARMS:
                train(kind,seed,ROOT,builder)
                evaluate(kind,seed,ROOT,builder)
                print(seed,kind,flush=True)
    report(ARMS,SEEDS,ROOT)

